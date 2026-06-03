"""GRPO fine-tuning pipeline for MolmoE-1B-0924 (sparse-MoE VLM).

Run this from a *dedicated* conda env that pins the AllenAI / Molmo stack
(Python 3.10, torch 2.5.1+cu124, transformers==4.46.3, trl==0.15.2). See
`requirements-molmoe.txt`. Newer transformers BREAK Molmo's remote code.

Why this is a separate script (and not the stock TRL GRPOTrainer):
MolmoE ships a non-standard interface via `trust_remote_code`:
  * preprocessing uses `processor.process(text=..., images=[...])` for a SINGLE
    example and returns *unbatched* tensors with keys:
        input_ids, images, image_input_idx, image_masks
  * the processor builds its own "User: {q} Assistant:" prompt (no chat template)
  * generation uses `model.generate_from_batch(batch, GenerationConfig, tokenizer)`
  * `image_input_idx` stores ABSOLUTE token positions of image patches inside
    `input_ids`, so any left-padding of the prompt must shift those indices.

`MolmoGRPOTrainer` below overrides three GRPOTrainer methods to handle all of
this while keeping the rest of TRL's GRPO machinery (advantages, KL, logging).

Hardware target: 1x RTX 8000 (Turing sm_75) => fp16 only, attn_implementation
"eager" (no flash-attn2). MolmoE-1B is 1.5B active / 7.2B total and fits easily.
"""

# ---------------------------------------------------------------------------
# Windows import-order workarounds - must run BEFORE torch / trl are imported.
# ---------------------------------------------------------------------------
import os
import sys
from pathlib import Path

# No 4-bit/8-bit here. Block bitsandbytes import-time CUDA DLL probing on Windows.
sys.modules["bitsandbytes"] = None  # type: ignore[assignment]

# Keep native Windows on one GPU so Trainer does not spin up DataParallel.
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("GRPO_CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class WindowsCompat:
    """Workarounds for Windows-specific native crashes / decoding issues."""

    _original_read_text = Path.read_text

    @classmethod
    def preload_pyarrow(cls) -> None:
        """Import pyarrow.dataset before CUDA PyTorch to avoid a DLL crash."""
        try:
            import pyarrow.dataset  # noqa: F401  (import side-effect required)
        except Exception:
            pass

    @classmethod
    def patch_path_read_text_utf8(cls) -> None:
        """Default `Path.read_text` to UTF-8 so TRL templates load on Windows."""
        if os.name != "nt":
            return
        original = cls._original_read_text

        def _read_text_utf8(self, encoding=None, errors=None):
            if encoding is None:
                encoding = "utf-8"
            return original(self, encoding=encoding, errors=errors)

        Path.read_text = _read_text_utf8

    @classmethod
    def restore_path_read_text(cls) -> None:
        Path.read_text = cls._original_read_text


WindowsCompat.preload_pyarrow()

# ---------------------------------------------------------------------------
# Heavy imports.
# ---------------------------------------------------------------------------
import copy
import datetime
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Union

import torch

WindowsCompat.patch_path_read_text_utf8()
try:
    from trl import GRPOConfig, GRPOTrainer
finally:
    WindowsCompat.restore_path_read_text()

from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig, Trainer

# TRL internals reused inside the overridden methods.
from trl.data_utils import is_conversational
from trl.extras.profiling import profiling_decorator
from trl.trainer.utils import entropy_from_logits, pad, selective_log_softmax

from accelerate.utils import gather_object

try:
    from math_verify import LatexExtractionConfig, parse as mv_parse, verify as mv_verify
    from latex2sympy2_extended import NormalizationConfig

    _MATH_VERIFY_AVAILABLE = True
except ImportError:
    _MATH_VERIFY_AVAILABLE = False

# math_verify spawns noisy helper processes on native Windows. Off by default;
# use WSL/Linux for exact math verification or force with env var.
_USE_MATH_VERIFY = _MATH_VERIFY_AVAILABLE and (
    os.name != "nt" or os.environ.get("GRPO_USE_MATH_VERIFY", "0") == "1"
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Configuration dataclasses.
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    model_name: str = "allenai/MolmoE-1B-0924"
    trust_remote_code: bool = True
    device_map: str = "cuda:0"
    # Turing (sm_75) has no native bf16 and no flash-attn2.
    attn_implementation: str = "eager"

    # "lora" trains adapters only; "full" trains all loaded weights.
    finetune_mode: str = "lora"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    # Molmo/OLMoE block projection names. The loader auto-detects and falls
    # back to a regex if these exact names are absent.
    lora_target_modules: Sequence[str] = ("att_proj", "attn_out", "ff_proj", "ff_out")
    lora_bias: str = "none"

    # Stable baseline keeps the MoE routers frozen. Flip to True for the
    # collapse-induction / route-churn ablation (the RIFT signal).
    train_router: bool = False
    # Substrings used to find router/gate params on the MoE blocks.
    router_keywords: Sequence[str] = ("mlp.gate", "router", "gate")
    # Log per-step expert selection histograms from the routers.
    instrument_router: bool = True


@dataclass
class DatasetConfig:
    dataset_name: str = "lmms-lab/multimodal-open-r1-8k-verified"
    train_split: str = "train[:5%]"
    test_size: float = 0.2
    seed: int = 42
    image_column: str = "image"
    question_column: str = "problem"
    answer_column: str = "solution"

    system_prompt: str = (
        "You are a careful visual-reasoning assistant. First think through the "
        "problem, then give the final answer. Put your reasoning between <think> "
        "and </think>, and the final answer between <answer> and </answer>, i.e. "
        "<think> reasoning here </think><answer> answer here </answer>."
    )


@dataclass
class TrainingConfig:
    output_dir: str = "./trl_grpo_molmoe_outputs"
    learning_rate: float = 1e-6
    # TRL 0.15.x requires per_device_train_batch_size * world_size to be
    # divisible by num_generations. Group-wise Molmo generation is slow, so the
    # smoke default is intentionally tiny.
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    num_train_epochs: float = 1.0
    max_steps: int = 30  # smoke run; set -1 for full epochs
    max_prompt_length: Optional[int] = None  # Molmo expands image tokens; leave None
    max_completion_length: int = 256
    num_generations: int = 2
    temperature: float = 1.0
    top_p: float = 1.0
    beta: float = 0.0  # KL coeff; 0.0 => no reference model (memory-friendly)
    logging_steps: int = 1
    save_steps: int = 50
    max_grad_norm: float = 1.0
    report_to: str = "none"
    run_name_prefix: str = "molmoe-1b-open-r1-grpo"

    # Molmo does not run well under TRL's vLLM path on Turing/Windows. Keep HF
    # generation here; use a separate WSL/A100 vLLM server when scaling.
    use_vllm: bool = False

    dataloader_num_workers: int = 0
    dataloader_pin_memory: bool = False
    gradient_checkpointing: bool = True

    @property
    def world_size(self) -> int:
        return int(os.environ.get("WORLD_SIZE", "1"))

    @property
    def global_train_batch_size(self) -> int:
        return self.per_device_train_batch_size * self.world_size

    def validate(self) -> None:
        if self.global_train_batch_size % self.num_generations != 0:
            valid = [
                v
                for v in range(2, self.global_train_batch_size + 1)
                if self.global_train_batch_size % v == 0
            ]
            raise ValueError(
                "GRPO requires per_device_train_batch_size * world_size to be "
                f"divisible by num_generations. Got {self.global_train_batch_size} "
                f"and num_generations={self.num_generations}. Valid: {valid}."
            )

    def build_run_name(self) -> str:
        ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        return f"{self.run_name_prefix}-{ts}"


# ---------------------------------------------------------------------------
# Model + processor loading.
# ---------------------------------------------------------------------------
class MolmoLoader:
    def __init__(self, config: ModelConfig, use_cuda: bool) -> None:
        self.config = config
        self.use_cuda = use_cuda
        self.dtype = torch.float16 if use_cuda else torch.float32

    def load(self):
        logger.info(
            "Loading MolmoE %s (dtype=%s, attn=%s, device_map=%s)",
            self.config.model_name,
            self.dtype,
            self.config.attn_implementation,
            self.config.device_map,
        )
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            torch_dtype=self.dtype,
            device_map=self.config.device_map,
            trust_remote_code=self.config.trust_remote_code,
            attn_implementation=self.config.attn_implementation,
        )
        processor = AutoProcessor.from_pretrained(
            self.config.model_name,
            trust_remote_code=self.config.trust_remote_code,
        )
        self._mirror_token_attrs(processor)

        model = self._configure_finetuning(model)
        self._configure_router(model)
        return model, processor

    @staticmethod
    def _mirror_token_attrs(processor) -> None:
        """TRL reads pad/eos/bos ids straight off `processing_class`. Molmo's
        processor stores them on the nested tokenizer, so mirror them up."""
        tok = getattr(processor, "tokenizer", None)
        if tok is None:
            return
        if tok.pad_token is None and tok.eos_token is not None:
            tok.pad_token = tok.eos_token
        for attr in (
            "pad_token_id",
            "eos_token_id",
            "bos_token_id",
            "pad_token",
            "eos_token",
            "bos_token",
        ):
            if hasattr(tok, attr):
                setattr(processor, attr, getattr(tok, attr))
        # Molmo generation should stop on <|endoftext|>; expose it for masking.
        setattr(processor, "padding_side", "left")

    def _configure_finetuning(self, model):
        mode = self.config.finetune_mode.strip().lower()
        if mode == "lora":
            return self._apply_lora(model)
        if mode == "full":
            for p in model.parameters():
                p.requires_grad = True
            return model
        raise ValueError('finetune_mode must be "lora" or "full".')

    def _apply_lora(self, model):
        targets = self._resolve_lora_targets(model)
        logger.info("Applying LoRA to modules: %s", sorted(targets))
        lora_config = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            target_modules=targets,
            lora_dropout=self.config.lora_dropout,
            bias=self.config.lora_bias,
            task_type="CAUSAL_LM",
        )
        # Required so gradients flow to LoRA adapters when gradient
        # checkpointing is enabled on a frozen base model.
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        return model

    def _resolve_lora_targets(self, model) -> List[str]:
        """Prefer the configured names; fall back to any Linear whose name
        matches a projection regex so we don't hard-fail on naming drift."""
        present = set()
        linear_names = set()
        regex = re.compile(r"(att_proj|attn_out|ff_proj|ff_out|q_proj|k_proj|v_proj|o_proj)$")
        for name, module in model.named_modules():
            leaf = name.split(".")[-1]
            if leaf in self.config.lora_target_modules:
                present.add(leaf)
            if isinstance(module, torch.nn.Linear) and regex.search(leaf):
                linear_names.add(leaf)
        if present:
            return sorted(present)
        if linear_names:
            logger.warning(
                "Configured LoRA targets not found; using detected projections: %s",
                sorted(linear_names),
            )
            return sorted(linear_names)
        raise ValueError(
            "Could not resolve any LoRA target modules. Inspect model.named_modules()."
        )

    def _configure_router(self, model) -> None:
        keywords = tuple(self.config.router_keywords)
        frozen, trainable = 0, 0
        for name, param in model.named_parameters():
            is_router = any(k in name for k in keywords)
            if not is_router:
                continue
            if self.config.train_router:
                param.requires_grad = True
                trainable += 1
            else:
                param.requires_grad = False
                frozen += 1
        logger.info(
            "Router params -> frozen=%d trainable=%d (train_router=%s)",
            frozen,
            trainable,
            self.config.train_router,
        )


# ---------------------------------------------------------------------------
# Dataset.
# ---------------------------------------------------------------------------
class MultimodalDatasetBuilder:
    """Builds NON-conversational examples: Molmo formats the turn itself, so we
    pass a plain prompt string plus the raw PIL image and the gold answer."""

    def __init__(self, config: DatasetConfig) -> None:
        self.config = config

    def build(self) -> Dataset:
        raw = load_dataset(self.config.dataset_name, split=self.config.train_split)
        cfg = self.config

        def _to_example(row):
            question = str(row[cfg.question_column])
            prompt = f"{cfg.system_prompt}\n\n{question}"
            image = row[cfg.image_column]
            if image is not None and getattr(image, "mode", None) not in (None, "RGB"):
                image = image.convert("RGB")
            return {
                "prompt": prompt,
                "image": image,
                "solution": str(row[cfg.answer_column]),
            }

        keep = {cfg.question_column, cfg.answer_column, cfg.image_column}
        drop = [c for c in raw.column_names if c not in keep]
        dataset = raw.map(_to_example, remove_columns=raw.column_names if drop else None)
        return dataset


# ---------------------------------------------------------------------------
# Reward functions.
# ---------------------------------------------------------------------------
class RewardFunctions:
    _ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
    _FORMAT_RE = re.compile(
        r"^\s*<think>.*?</think>\s*<answer>.*?</answer>\s*$", re.DOTALL
    )

    @classmethod
    def format_reward(cls, completions, **kwargs) -> List[float]:
        texts = cls._as_text(completions)
        return [1.0 if cls._FORMAT_RE.match(t) else 0.0 for t in texts]

    @classmethod
    def accuracy_reward(cls, completions, solution=None, **kwargs) -> List[float]:
        texts = cls._as_text(completions)
        golds = solution if solution is not None else [None] * len(texts)
        rewards = []
        for text, gold in zip(texts, golds):
            pred = cls._extract_answer(text)
            rewards.append(1.0 if cls._is_correct(pred, gold) else 0.0)
        return rewards

    @classmethod
    def _as_text(cls, completions) -> List[str]:
        out = []
        for c in completions:
            if isinstance(c, str):
                out.append(c)
            elif isinstance(c, list) and c and isinstance(c[0], dict):
                out.append(c[-1].get("content", ""))
            else:
                out.append(str(c))
        return out

    @classmethod
    def _extract_answer(cls, text: str) -> str:
        m = cls._ANSWER_RE.search(text or "")
        return (m.group(1) if m else text or "").strip()

    @classmethod
    def _is_correct(cls, pred: str, gold) -> bool:
        if gold is None:
            return False
        gold = str(gold)
        if _USE_MATH_VERIFY:
            try:
                g = mv_parse(gold, extraction_config=[LatexExtractionConfig()])
                p = mv_parse(pred, extraction_config=[LatexExtractionConfig()])
                if g and p and mv_verify(g, p):
                    return True
            except Exception:
                pass
        return cls._normalize(pred) == cls._normalize(gold) and cls._normalize(gold) != ""

    @staticmethod
    def _normalize(text: str) -> str:
        text = str(text)
        m = re.search(r"\\boxed\{([^{}]+)\}", text)
        if m:
            text = m.group(1)
        text = text.strip().lower()
        text = text.replace("$", "").replace(",", "")
        text = re.sub(r"\s+", "", text)
        return text.strip(" .;:")


# ---------------------------------------------------------------------------
# Optional lightweight router instrumentation (RIFT signal).
# ---------------------------------------------------------------------------
class RouterInstrumentation:
    """Registers forward hooks on MoE gate modules and logs, per call, the
    fraction of tokens routed to each expert (a simple collapse/churn proxy)."""

    def __init__(self, model, csv_path: str = "./router_usage.csv") -> None:
        self.csv_path = csv_path
        self.handles = []
        self._step = 0
        self._wrote_header = os.path.exists(csv_path)
        for name, module in model.named_modules():
            if name.endswith("mlp.gate") or module.__class__.__name__ in ("OlmoeSparseMoeBlock",):
                self.handles.append(module.register_forward_hook(self._make_hook(name)))

    def _make_hook(self, name: str):
        def hook(_module, _inp, output):
            try:
                logits = output[0] if isinstance(output, (tuple, list)) else output
                if not isinstance(logits, torch.Tensor) or logits.dim() < 2:
                    return
                top = logits.argmax(dim=-1).reshape(-1)
                n_experts = logits.shape[-1]
                counts = torch.bincount(top, minlength=n_experts).float()
                frac = (counts / counts.sum().clamp_min(1)).tolist()
                with open(self.csv_path, "a", encoding="utf-8") as f:
                    if not self._wrote_header:
                        f.write("step,module,expert,frac\n")
                        self._wrote_header = True
                    for e, fr in enumerate(frac):
                        f.write(f"{self._step},{name},{e},{fr}\n")
            except Exception:
                pass

        return hook

    def step(self) -> None:
        self._step += 1

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


# ---------------------------------------------------------------------------
# Molmo-specific GRPO trainer.
# ---------------------------------------------------------------------------
class MolmoGRPOTrainer(GRPOTrainer):
    """GRPOTrainer specialised for MolmoE's custom processor / generate API.

    Overrides:
      * _generate_and_score_completions : group-wise generation via
        `model.generate_from_batch`, builds left-padded prompts + right-padded
        completions, and carries Molmo image tensors through the batch dict.
      * _get_per_token_logps_and_entropies : Molmo forward (no logits_to_keep),
        logs (logp, entropy) per token to ./logs.csv for ratio-spike analysis.
      * _compute_loss : forwards Molmo image kwargs into the logp computation.
    """

    def __init__(self, model, processing_class, reward_funcs, args, train_dataset=None, **kwargs):
        super().__init__(
            model=model,
            processing_class=processing_class,
            reward_funcs=reward_funcs,
            args=args,
            train_dataset=train_dataset,
            **kwargs,
        )
        self._tok = getattr(processing_class, "tokenizer", processing_class)
        if self.eos_token_id is None:
            self.eos_token_id = getattr(self._tok, "eos_token_id", None)
        if self.pad_token_id is None:
            self.pad_token_id = getattr(self._tok, "pad_token_id", self.eos_token_id)

    # -- processing helpers --------------------------------------------------
    def _process_one(self, prompt_text: str, image) -> dict:
        """Run Molmo's single-example processor and move tensors to device."""
        images = [image] if image is not None else None
        out = self.processing_class.process(text=prompt_text, images=images)
        # out tensors are unbatched (no leading batch dim).
        device = self.accelerator.device
        return {k: v.to(device) for k, v in out.items()}

    def _generate_for_prompt(self, processed: dict) -> torch.Tensor:
        """Generate a single sampled completion for one processed example.

        Returns the completion token ids (1-D) without the prompt prefix.
        """
        batch = {k: v.unsqueeze(0) for k, v in processed.items()}
        gen_cfg = GenerationConfig(
            max_new_tokens=self.args.max_completion_length,
            do_sample=self.temperature > 0,
            temperature=max(self.temperature, 1e-5),
            top_p=self.top_p,
            stop_strings="<|endoftext|>",
        )
        with torch.no_grad():
            output = self.model.generate_from_batch(batch, gen_cfg, tokenizer=self._tok)
        prompt_len = processed["input_ids"].size(0)
        return output[0, prompt_len:]

    @staticmethod
    def _left_pad_1d(seqs: List[torch.Tensor], pad_value: int):
        """Left-pad a list of 1-D id tensors to a common length.

        Returns (padded_ids[B,L], mask[B,L], pad_lens[B]).
        """
        max_len = max(s.size(0) for s in seqs)
        device = seqs[0].device
        ids = torch.full((len(seqs), max_len), pad_value, dtype=seqs[0].dtype, device=device)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
        pad_lens = []
        for i, s in enumerate(seqs):
            pad = max_len - s.size(0)
            ids[i, pad:] = s
            mask[i, pad:] = 1
            pad_lens.append(pad)
        return ids, mask, pad_lens

    @staticmethod
    def _stack_image_tensors(processed_list: List[dict], pad_lens: List[int]):
        """Stack per-example Molmo image tensors into a batch.

        `image_input_idx` holds absolute positions into `input_ids`; after the
        prompt is left-padded by `pad_lens[i]`, every non-negative index shifts
        by +pad_lens[i]. Crop dims are padded to the batch max.
        Returns dict with images, image_input_idx, image_masks (or None if no
        images are present in the batch).
        """
        if not any("images" in p for p in processed_list):
            return None
        max_crops = max(p["images"].size(0) for p in processed_list if "images" in p)
        images, idxs, masks = [], [], []
        for p, pad in zip(processed_list, pad_lens):
            if "images" not in p:
                # Should not happen in a vision-only dataset; skip gracefully.
                raise ValueError("Mixed text/image batch is not supported in v1.")
            img = p["images"]
            idx = p["image_input_idx"].clone()
            msk = p["image_masks"] if "image_masks" in p else torch.ones_like(img[..., 0])
            # Shift patch->token positions by the left-pad amount.
            idx = torch.where(idx >= 0, idx + pad, idx)
            # Pad crop dim to max_crops.
            c = img.size(0)
            if c < max_crops:
                pad_c = max_crops - c
                img = torch.cat([img, img.new_zeros((pad_c, *img.shape[1:]))], dim=0)
                idx = torch.cat([idx, idx.new_full((pad_c, *idx.shape[1:]), -1)], dim=0)
                msk = torch.cat([msk, msk.new_zeros((pad_c, *msk.shape[1:]))], dim=0)
            images.append(img)
            idxs.append(idx)
            masks.append(msk)
        return {
            "images": torch.stack(images, dim=0),
            "image_input_idx": torch.stack(idxs, dim=0),
            "image_masks": torch.stack(masks, dim=0),
        }

    # -- generation + scoring ------------------------------------------------
    def _generate_and_score_completions(self, inputs):
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"

        prompts = [x["prompt"] for x in inputs]
        original_prompts = copy.deepcopy(prompts)
        images = [x.get("image") for x in inputs]

        # 1) Process + generate one sampled completion per row (batch=1 keeps
        #    image_input_idx valid; rows for the same prompt differ by sampling).
        processed_list = []
        completion_seqs = []
        was_training = self.model.training
        self.model.eval()
        try:
            for prompt_text, image in zip(prompts, images):
                processed = self._process_one(prompt_text, image)
                processed_list.append(processed)
                completion_seqs.append(self._generate_for_prompt(processed))
        finally:
            if was_training:
                self.model.train()

        # 2) Build left-padded prompts + right-padded completions.
        prompt_seqs = [p["input_ids"] for p in processed_list]
        prompt_ids, prompt_mask, pad_lens = self._left_pad_1d(prompt_seqs, self.pad_token_id)
        completion_ids = pad(
            [c for c in completion_seqs], padding_value=self.pad_token_id, padding_side="right"
        )

        # 3) Stack Molmo image tensors with padding-aware index shift.
        image_batch = self._stack_image_tensors(processed_list, pad_lens)

        # 4) Mask everything after the first EOS in each completion.
        is_eos = completion_ids == self.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        has_eos = is_eos.any(dim=1)
        eos_idx[has_eos] = is_eos.int().argmax(dim=1)[has_eos]
        seq_idx = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (seq_idx <= eos_idx.unsqueeze(1)).int()

        completion_ids_list = [
            [tok.item() for tok, m in zip(row, mrow) if m]
            for row, mrow in zip(completion_ids, completion_mask)
        ]
        completion_lengths = completion_mask.sum(1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)
        prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)

        batch_size = (
            self.args.per_device_train_batch_size
            if mode == "train"
            else self.args.per_device_eval_batch_size
        )

        # 5) old / reference log-probs (mirrors TRL semantics).
        with torch.no_grad():
            generate_every = self.args.steps_per_generation * self.num_iterations
            if self.args.gradient_accumulation_steps % generate_every != 0:
                old_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                    self.model, prompt_completion_ids, attention_mask,
                    logits_to_keep, batch_size, image_batch=image_batch,
                )
            else:
                old_per_token_logps = None

            if self.beta != 0.0:
                if self.ref_model is not None:
                    ref_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                        self.ref_model, prompt_completion_ids, attention_mask,
                        logits_to_keep, batch_size, image_batch=image_batch,
                    )
                else:
                    with self.accelerator.unwrap_model(self.model).disable_adapter():
                        ref_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                            self.model, prompt_completion_ids, attention_mask,
                            logits_to_keep, batch_size, image_batch=image_batch,
                        )
            else:
                ref_per_token_logps = None

        # 6) Decode + rewards + advantages.
        completions_text = self._tok.batch_decode(completion_ids, skip_special_tokens=True)
        completions = completions_text  # non-conversational dataset

        rewards_per_func = self._calculate_rewards(
            inputs, original_prompts, completions, completion_ids_list
        )
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)

        mean_grouped = rewards.view(-1, self.num_generations).mean(dim=1)
        std_grouped = rewards.view(-1, self.num_generations).std(dim=1)
        mean_grouped = mean_grouped.repeat_interleave(self.num_generations, dim=0)
        std_grouped = std_grouped.repeat_interleave(self.num_generations, dim=0)
        advantages = rewards - mean_grouped
        if self.scale_rewards:
            advantages = advantages / (std_grouped + 1e-4)

        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        advantages = advantages[process_slice]

        # 7) Metrics + text logs (kept minimal vs. the Kimi version).
        agg_lengths = self.accelerator.gather(completion_lengths)
        self._metrics[mode]["completions/mean_length"].append(agg_lengths.float().mean().item())
        for i, name in enumerate(self.reward_func_names):
            self._metrics[mode][f"rewards/{name}/mean"].append(
                torch.nanmean(rewards_per_func[:, i]).item()
            )
        self._metrics[mode]["reward"].append(mean_grouped.mean().item())
        self._logs["prompt"].extend(gather_object(prompts))
        self._logs["completion"].extend(gather_object(completions_text))

        output = {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "advantages": advantages,
        }
        if old_per_token_logps is not None:
            output["old_per_token_logps"] = old_per_token_logps
        if ref_per_token_logps is not None:
            output["ref_per_token_logps"] = ref_per_token_logps
        if image_batch is not None:
            output.update(image_batch)  # images, image_input_idx, image_masks
        return output

    @profiling_decorator
    def _get_per_token_logps_and_entropies(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size=None,
        compute_entropy=False,
        image_batch=None,
        **_ignored,
    ):
        """Molmo forward log-probs/entropies. Molmo forward does not support
        `logits_to_keep`, so compute full logits and slice the last K."""
        batch_size = batch_size or input_ids.size(0)
        all_logps, all_entropies = [], []
        for start in range(0, input_ids.size(0), batch_size):
            end = start + batch_size
            model_inputs = {
                "input_ids": input_ids[start:end],
                "attention_mask": attention_mask[start:end],
            }
            if image_batch is not None:
                model_inputs["images"] = image_batch["images"][start:end]
                model_inputs["image_input_idx"] = image_batch["image_input_idx"][start:end]
                model_inputs["image_masks"] = image_batch["image_masks"][start:end]

            logits = model(**model_inputs).logits  # (b, L, V)
            logits = logits[:, :-1, :]
            logits = logits[:, -logits_to_keep:, :]
            logits = logits / self.temperature

            completion_ids = input_ids[start:end, -logits_to_keep:]
            logps = selective_log_softmax(logits, completion_ids)
            all_logps.append(logps)
            if compute_entropy:
                with torch.no_grad():
                    all_entropies.append(entropy_from_logits(logits))

        logps = torch.cat(all_logps, dim=0)
        entropies = torch.cat(all_entropies, dim=0) if compute_entropy else None

        # RIFT instrumentation: dump (logp, entropy) to analyse importance-ratio
        # spikes at high-entropy tokens.
        if compute_entropy and entropies is not None:
            file_exists = os.path.exists("./logs.csv")
            with open("./logs.csv", "a", encoding="utf-8") as f:
                if not file_exists:
                    f.write("logp,entropy\n")
                for lp, ent in zip(logps.reshape(-1).tolist(), entropies.reshape(-1).tolist()):
                    f.write(f"{lp},{ent}\n")

        return logps, entropies

    def _compute_loss(self, model, inputs):
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)

        image_batch = None
        if "images" in inputs:
            image_batch = {
                "images": inputs["images"],
                "image_input_idx": inputs["image_input_idx"],
                "image_masks": inputs["image_masks"],
            }

        per_token_logps, entropies = self._get_per_token_logps_and_entropies(
            model, input_ids, attention_mask, logits_to_keep,
            compute_entropy=True, image_batch=image_batch,
        )

        if self.beta != 0.0:
            ref = inputs["ref_per_token_logps"]
            per_token_kl = (
                torch.exp(ref - per_token_logps) - (ref - per_token_logps) - 1
            )

        advantages = inputs["advantages"]
        old_logps = inputs.get("old_per_token_logps")
        old_logps = per_token_logps.detach() if old_logps is None else old_logps
        coef_1 = torch.exp(per_token_logps - old_logps)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
        per_token_loss1 = coef_1 * advantages.unsqueeze(1)
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl

        loss = (per_token_loss * completion_mask).sum() / completion_mask.sum().clamp_min(1.0)
        return loss


# ---------------------------------------------------------------------------
# Pipeline.
# ---------------------------------------------------------------------------
class MolmoGRPOPipeline:
    def __init__(
        self,
        model_config: Optional[ModelConfig] = None,
        dataset_config: Optional[DatasetConfig] = None,
        training_config: Optional[TrainingConfig] = None,
    ) -> None:
        self.model_config = model_config or ModelConfig()
        self.dataset_config = dataset_config or DatasetConfig()
        self.training_config = training_config or TrainingConfig()
        self.training_config.validate()

    def run(self) -> None:
        use_cuda = torch.cuda.is_available()
        if not use_cuda:
            logger.warning("CUDA not available; MolmoE will be extremely slow on CPU.")

        loader = MolmoLoader(self.model_config, use_cuda)
        model, processor = loader.load()

        router_probe = None
        if self.model_config.instrument_router:
            router_probe = RouterInstrumentation(model)

        dataset = MultimodalDatasetBuilder(self.dataset_config).build()
        logger.info("Training examples: %d", len(dataset))

        tc = self.training_config
        grpo_config = GRPOConfig(
            output_dir=tc.output_dir,
            learning_rate=tc.learning_rate,
            per_device_train_batch_size=tc.per_device_train_batch_size,
            gradient_accumulation_steps=tc.gradient_accumulation_steps,
            num_train_epochs=tc.num_train_epochs,
            max_steps=tc.max_steps,
            max_completion_length=tc.max_completion_length,
            max_prompt_length=tc.max_prompt_length,
            num_generations=tc.num_generations,
            temperature=tc.temperature,
            top_p=tc.top_p,
            beta=tc.beta,
            logging_steps=tc.logging_steps,
            save_steps=tc.save_steps,
            max_grad_norm=tc.max_grad_norm,
            report_to=tc.report_to,
            run_name=tc.build_run_name(),
            use_vllm=tc.use_vllm,
            fp16=use_cuda,
            bf16=False,
            gradient_checkpointing=tc.gradient_checkpointing,
            dataloader_num_workers=tc.dataloader_num_workers,
            dataloader_pin_memory=tc.dataloader_pin_memory,
        )

        trainer = MolmoGRPOTrainer(
            model=model,
            processing_class=processor,
            reward_funcs=[RewardFunctions.format_reward, RewardFunctions.accuracy_reward],
            args=grpo_config,
            train_dataset=dataset,
        )

        if router_probe is not None:
            from transformers import TrainerCallback

            class _RouterStep(TrainerCallback):
                def on_step_end(self, *a, **k):
                    router_probe.step()

            trainer.add_callback(_RouterStep())

        try:
            trainer.train()
            trainer.save_model(tc.output_dir)
        finally:
            if router_probe is not None:
                router_probe.remove()


def main() -> None:
    MolmoGRPOPipeline().run()


if __name__ == "__main__":
    main()
