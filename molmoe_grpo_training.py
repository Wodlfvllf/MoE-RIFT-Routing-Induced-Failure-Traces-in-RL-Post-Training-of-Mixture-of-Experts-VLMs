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

# ---------------------------------------------------------------------------
# Heavy imports.
# ---------------------------------------------------------------------------
import copy
import datetime
import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Union
import torch
from trl import GRPOConfig, GRPOTrainer
from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig, Trainer

# TRL internals reused inside the overridden methods.
from trl.data_utils import is_conversational
from trl.trainer.utils import pad, selective_log_softmax

# `profiling_decorator` and `entropy_from_logits` are not present across all
# pinned TRL versions (e.g. 0.15.2 lacks both). Provide safe fallbacks so the
# script runs regardless of the exact TRL build.
try:
    from trl.extras.profiling import profiling_decorator
except ImportError:  # TRL without the profiling helper
    def profiling_decorator(func):
        return func

try:
    from trl.trainer.utils import entropy_from_logits
except ImportError:  # TRL without entropy_from_logits
    def entropy_from_logits(logits):
        logp = torch.nn.functional.log_softmax(logits, dim=-1)
        return -(torch.exp(logp) * logp).sum(dim=-1)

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
    # RIFT off-policy smoke default: accumulation MUST be 1 so theta updates
    # between every reused micro-step (see TrainingConfig.validate / the gate).
    gradient_accumulation_steps: int = 1
    num_train_epochs: float = 1.0
    max_steps: int = 10  # smoke run; set -1 for full epochs
    max_prompt_length: Optional[int] = None  # Molmo expands image tokens; leave None
    max_completion_length: int = 128
    num_generations: int = 2
    temperature: float = 1.0
    top_p: float = 1.0
    beta: float = 0.0  # KL coeff; 0.0 => no reference model (memory-friendly)

    # --- Off-policy / clipping knobs (newer-TRL semantics) ----------------
    # num_iterations (mu): number of gradient updates taken on the SAME
    # generated batch. mu == 1 => on-policy (importance ratio identically 1).
    # mu > 1 => theta drifts from theta_old across inner updates, so the ratio
    # r = pi_theta / pi_theta_old != 1. This is the primary RIFT lever.
    # Smoke default mu=2 to exercise the depth axis (off-policy replay).
    num_iterations: int = 2
    # steps_per_generation (G): number of optimizer steps that consume one
    # generation batch (the "breadth" axis). None => 1 (breadth off). G>1 needs
    # per_device_train_batch_size % num_generations == 0. Smoke default G=2 to
    # exercise the breadth axis (each generation split into 2 slices).
    steps_per_generation: Optional[int] = 2
    # PPO clip bounds. epsilon is the low bound; epsilon_high (if None) mirrors
    # epsilon for a symmetric clip. Asymmetric (DAPO-style) widens the high side.
    epsilon: float = 0.2
    epsilon_high: Optional[float] = None
    # "token" => per-token importance ratio (GRPO). "sequence" => geometric-mean
    # sequence ratio (GSPO).
    importance_sampling_level: str = "token"
    # Group-relative advantage scaling: divide centred rewards by the per-group
    # std. True keeps the original GRPO behaviour.
    scale_rewards: bool = True
    # Optional two-sided upper clamp on coef_1 (TRL "delta"). None disables it.
    delta: Optional[float] = None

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
    # MolmoForCausalLM does not implement HF gradient checkpointing, so leave
    # this off (enabling it raises "does not support gradient checkpointing").
    gradient_checkpointing: bool = False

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
        if self.num_iterations < 1:
            raise ValueError("num_iterations (mu) must be >= 1.")
        # Effective steps_per_generation (G): None falls back to 1 (the on-policy
        # / mu-only path). G is the "breadth" axis -- one generation batch is
        # split across G optimizer steps.
        g = self.steps_per_generation if self.steps_per_generation is not None else 1
        if g < 1:
            raise ValueError("steps_per_generation (G) must be >= 1.")
        if g > 1:
            # Each generation pulls per_device_batch * G prompt-rows and splits
            # them into G slices of per_device_batch rows. For every slice to
            # contain whole reward groups, per_device_batch must be a multiple
            # of num_generations.
            if self.per_device_train_batch_size % self.num_generations != 0:
                raise ValueError(
                    "With steps_per_generation > 1, per_device_train_batch_size "
                    f"({self.per_device_train_batch_size}) must be divisible by "
                    f"num_generations ({self.num_generations}) so each generation "
                    "slice holds whole groups."
                )
        # mu and G reuse only become genuinely off-policy across real optimizer
        # steps. With accumulation > 1 the reused micro-batches share a frozen
        # theta, weakening the importance-ratio signal.
        if (self.num_iterations > 1 or g > 1) and self.gradient_accumulation_steps != 1:
            logger.warning(
                "num_iterations=%d, steps_per_generation=%d with "
                "gradient_accumulation_steps=%d: for a clean off-policy (RIFT) "
                "signal set gradient_accumulation_steps=1 so each reused slice is "
                "a real parameter update.",
                self.num_iterations,
                g,
                self.gradient_accumulation_steps,
            )
        if self.importance_sampling_level not in ("token", "sequence"):
            raise ValueError(
                "importance_sampling_level must be 'token' or 'sequence', got "
                f"{self.importance_sampling_level!r}."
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
        # NOTE: deliberately do NOT call model.enable_input_require_grads() here.
        # That hook forces the (frozen) embedding output to require grad, turning
        # it into a leaf tensor. Molmo's forward then merges image features with
        # an in-place `x[...] += image_features`, which raises "a leaf Variable
        # that requires grad is being used in an in-place operation". The hook is
        # only needed for gradient checkpointing, which is disabled for Molmo.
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
        # Older TRL (0.15.2) doesn't set eos/pad token ids on the trainer; use
        # getattr so a missing attribute falls back to the tokenizer's value.
        if getattr(self, "eos_token_id", None) is None:
            self.eos_token_id = getattr(self._tok, "eos_token_id", None)
        if getattr(self, "pad_token_id", None) is None:
            self.pad_token_id = getattr(self._tok, "pad_token_id", self.eos_token_id)

        # --- TRL version-compat shim -------------------------------------
        # This trainer's overrides were written against a newer TRL whose
        # GRPOTrainer/GRPOConfig expose generation + clipping attributes that
        # older releases (e.g. 0.15.2) do not. Backfill them only when absent
        # so newer TRL versions keep their own values.
        if not hasattr(self, "temperature"):
            self.temperature = getattr(args, "temperature", 1.0)
        if not hasattr(self, "top_p"):
            self.top_p = getattr(args, "top_p", 1.0)
        if not hasattr(self, "top_k"):
            self.top_k = getattr(args, "top_k", None)
        if not hasattr(self, "min_p"):
            self.min_p = getattr(args, "min_p", None)
        if not hasattr(self, "repetition_penalty"):
            self.repetition_penalty = getattr(args, "repetition_penalty", 1.0)

        # --- Off-policy / clipping config (authoritative from args) --------
        # These mirror newer TRL's GRPOTrainer.__init__. We read them straight
        # from args (the pipeline attaches them) so the knobs actually take
        # effect on 0.15.2 instead of silently defaulting.
        self.num_iterations = getattr(args, "num_iterations", 1)  # mu
        self.scale_rewards = getattr(args, "scale_rewards", True)
        _eps = getattr(args, "epsilon", 0.2)
        self.epsilon_low = _eps
        _eps_high = getattr(args, "epsilon_high", None)
        self.epsilon_high = _eps_high if _eps_high is not None else _eps
        self.importance_sampling_level = getattr(
            args, "importance_sampling_level", "token"
        )
        self.delta = getattr(args, "delta", None)
        # steps_per_generation (G): None/absent => 1 (mu-only path). We default
        # to 1 rather than gradient_accumulation_steps so the breadth axis stays
        # OFF unless explicitly requested -- keeps the mu experiments clean.
        _g = getattr(args, "steps_per_generation", None)
        args.steps_per_generation = int(_g) if _g else 1

        # Off-policy buffer state. _step advances once per micro-step (see the
        # training_step override). The gate in _prepare_inputs uses _step to
        # decide whether to generate fresh rollouts or replay the buffer.
        self._step = 0
        self._buffered_inputs = None

        # Helpers the (newer-TRL-style) overrides expect but 0.15.2 lacks.
        if not hasattr(self, "reward_func_names"):
            self.reward_func_names = [
                getattr(f, "__name__", f.__class__.__name__) for f in self.reward_funcs
            ]
        if not hasattr(self, "_logs"):
            self._logs = defaultdict(list)

    # -- TRL 0.15.x entrypoint bridges ---------------------------------------
    # transformers' training_step calls self._prepare_inputs(inputs) then
    # self.compute_loss(model, inputs). In 0.15.2 the GRPO generation+scoring
    # lives in _prepare_inputs and the loss in compute_loss. This trainer's
    # overrides target a newer TRL that names them _generate_and_score_completions
    # and _compute_loss, so bridge the old entrypoints to the new methods.
    def training_step(self, model, inputs, num_items_in_batch=None):
        # 0.15.2's training_step does not maintain the generation-reuse counter,
        # so advance it here. transformers calls training_step once per
        # micro-step (i.e. once per gradient-accumulation sub-batch), which is
        # exactly the cadence the _prepare_inputs gate expects.
        try:
            out = super().training_step(model, inputs, num_items_in_batch)
        except TypeError:
            # Older transformers signatures omit num_items_in_batch.
            out = super().training_step(model, inputs)
        self._step += 1
        return out

    def get_train_dataloader(self):
        # Breadth axis (steps_per_generation = G): make each dataloader pull
        # yield per_device_batch * G prompt-rows. _prepare_inputs generates once
        # over the whole big batch, splits the scored result into G slices, and
        # returns one slice per optimizer step. transformers reads
        # self._train_batch_size here (set just before this call in the training
        # loop), so scaling it is the supported hook. Idempotent via the base
        # cache so repeated calls don't compound the factor.
        g = int(getattr(self.args, "steps_per_generation", 1) or 1)
        if g > 1:
            base = getattr(self, "_base_train_batch_size", None)
            if base is None:
                base = self._train_batch_size
                self._base_train_batch_size = base
            self._train_batch_size = base * g
        return super().get_train_dataloader()

    def _split_scored_batch(self, scored: dict, n: int) -> List[dict]:
        """Split a scored generation batch into n slices along the batch dim.

        Every tensor in `scored` -- ids, masks, advantages, old/ref logps, AND
        the Molmo image tensors (images, image_input_idx, image_masks) -- is
        sliced identically so each slice is a self-contained training batch.
        Non-tensor values are shared by reference.
        """
        if n == 1:
            return [scored]
        total = scored["prompt_ids"].size(0)
        if total % n != 0:
            raise ValueError(
                f"generation batch of {total} rows is not divisible by "
                f"steps_per_generation={n}."
            )
        chunk = total // n
        parts: List[dict] = []
        for i in range(n):
            sl = slice(i * chunk, (i + 1) * chunk)
            parts.append(
                {k: (v[sl] if torch.is_tensor(v) else v) for k, v in scored.items()}
            )
        return parts

    def _prepare_inputs(self, inputs):
        # Generate-vs-reuse gate with BOTH off-policy knobs (newer-TRL semantics).
        #
        #   G  = steps_per_generation (breadth): one generation batch is split
        #        into G slices, one optimizer step per slice. All G slices are
        #        scored under the SAME theta_old, so slices 1..G-1 are already
        #        off-policy (theta moved after slice 0's step).
        #   mu = num_iterations (depth): the whole generation batch is reused mu
        #        times, so each slice is trained mu times under a drifting theta.
        #
        #   generate_every = G * mu   (in micro-step units)
        #
        # On a generation step we score the big batch (G groups, delivered by the
        # G-scaled dataloader) and split it into G buffered slices. Every step
        # returns buffer[_step % G]; across G*mu steps each slice is served mu
        # times. With G == 1 and mu == 1 this reduces to pure on-policy
        # (regenerate every step, r == 1).
        #
        # IMPORTANT: theta only updates after optimizer.step(), once per
        # gradient_accumulation_steps. Run RIFT experiments with
        # gradient_accumulation_steps == 1 (see TrainingConfig.validate()).
        g = int(self.args.steps_per_generation)
        generate_every = g * self.num_iterations
        if self._step % generate_every == 0 or self._buffered_inputs is None:
            scored = self._generate_and_score_completions(inputs)
            self._buffered_inputs = self._split_scored_batch(scored, g)
        return self._buffered_inputs[self._step % g]

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("MolmoGRPOTrainer does not support returning outputs")
        return self._compute_loss(model, inputs)

    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        """Mirror TRL's per-function reward computation for plain-callable reward
        funcs (no reward-model nn.Modules here). Returns gathered rewards of
        shape (N_total, n_reward_funcs)."""
        device = self.accelerator.device
        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
        extra_keys = [k for k in inputs[0] if k not in ("prompt", "completion")]
        reward_kwargs = {k: [ex[k] for ex in inputs] for k in extra_keys}
        for i, reward_func in enumerate(self.reward_funcs):
            out = reward_func(prompts=prompts, completions=completions, **reward_kwargs)
            rewards_per_func[:, i] = torch.tensor(out, dtype=torch.float32, device=device)
        return self.accelerator.gather(rewards_per_func)

    # -- processing helpers --------------------------------------------------
    def _process_one(self, prompt_text: str, image) -> dict:
        """Run Molmo's single-example processor and move tensors to device."""
        images = [image] if image is not None else None
        out = self.processing_class.process(text=prompt_text, images=images)
        # out tensors are unbatched (no leading batch dim). The processor emits
        # float32 image tensors, but the model runs in fp16 on Turing, so cast
        # floating-point tensors to the model's dtype to avoid mat1/mat2 dtype
        # mismatches in the vision backbone. Integer tensors (ids/indices/masks)
        # keep their dtype.
        device = self.accelerator.device
        model_dtype = next(self.model.parameters()).dtype
        moved = {}
        for k, v in out.items():
            v = v.to(device)
            if torch.is_floating_point(v):
                v = v.to(model_dtype)
            moved[k] = v
        return moved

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
            # Snapshot pi_theta_old at generation time whenever this batch will be
            # reused, i.e. whenever G * mu > 1. Reuse happens for two reasons:
            #   - G > 1: slices 1..G-1 are consumed on later optimizer steps, by
            #     which point theta has moved (so they are off-policy even at mu=1);
            #   - mu > 1: the whole batch is replayed mu times.
            # On the replay/later-slice steps the freshly computed per_token_logps
            # differ from this snapshot, so r = exp(logp - old_logp) != 1. When
            # G == 1 and mu == 1 we regenerate every step (pure on-policy) and
            # old_logps is redundant (the loss falls back to a detached copy,
            # giving r == 1).
            reuse = self.args.steps_per_generation * self.num_iterations > 1
            if reuse:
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
        self._metrics["completions/mean_length"].append(agg_lengths.float().mean().item())
        for i, name in enumerate(self.reward_func_names):
            self._metrics[f"rewards/{name}/mean"].append(
                torch.nanmean(rewards_per_func[:, i]).item()
            )
        self._metrics["reward"].append(mean_grouped.mean().item())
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
            # Upcast to fp32 BEFORE temperature scaling and the log-softmax.
            # MolmoE runs in fp16 on Turing; a log-softmax/entropy over the large
            # vocab in fp16 overflows to inf/nan, which propagates into the loss
            # and shows up as grad_norm == nan (the AMP scaler then skips the
            # step, so nothing actually learns). The fp32 cast is cheap because
            # only the last `logits_to_keep` positions are kept.
            logits = logits.float()
            logits = logits / self.temperature

            completion_ids = input_ids[start:end, -logits_to_keep:]
            logps = selective_log_softmax(logits, completion_ids)
            all_logps.append(logps)
            if compute_entropy:
                with torch.no_grad():
                    all_entropies.append(entropy_from_logits(logits))

        logps = torch.cat(all_logps, dim=0)
        entropies = torch.cat(all_entropies, dim=0) if compute_entropy else None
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
        # old_logps is the frozen pi_theta_old snapshot taken at generation time
        # (present only when mu > 1). When absent we fall back to a detached copy
        # of the current logps, which makes log_ratio == 0 and r == 1 exactly
        # (pure on-policy). advantages is (B,); broadcast to (B, T).
        old_logps = inputs.get("old_per_token_logps")
        old_logps = per_token_logps.detach() if old_logps is None else old_logps
        adv = advantages.unsqueeze(1)

        # Importance weights. log_ratio is per-token; for "sequence" (GSPO) we
        # average it over the (masked) completion to get one geometric-mean ratio
        # per sequence, then broadcast back to token shape.
        log_ratio = per_token_logps - old_logps
        if self.importance_sampling_level == "token":
            log_iw = log_ratio
        else:  # "sequence"
            seq_lengths = completion_mask.sum(dim=1).clamp_min(1.0)
            log_iw = (log_ratio * completion_mask).sum(dim=1) / seq_lengths
            log_iw = log_iw.unsqueeze(1)  # (B, 1) -> broadcasts over tokens

        coef_1 = torch.exp(log_iw)
        if self.delta is not None:
            # Two-sided GRPO: cap the unclipped ratio from above so a single
            # exploding token cannot dominate the surrogate objective.
            coef_1 = torch.clamp(coef_1, max=self.delta)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
        per_token_loss1 = coef_1 * adv
        per_token_loss2 = coef_2 * adv
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl

        loss = (per_token_loss * completion_mask).sum() / completion_mask.sum().clamp_min(1.0)

        # --- clip + importance-ratio diagnostics (RIFT signal) --------------
        # coef_1 is the unclipped per-token (or per-sequence) ratio. A token is
        # "low clipped" when the ratio dipped below 1-eps_low while its advantage
        # is negative, "high clipped" when it rose above 1+eps_high with positive
        # advantage. These are the surrogate-objective saturation regions.
        with torch.no_grad():
            mask = completion_mask.bool()
            denom = completion_mask.sum().clamp_min(1.0)
            full_ratio = torch.exp(log_ratio)  # always per-token for logging
            is_low = (coef_1 < 1 - self.epsilon_low) & (adv < 0)
            is_high = (coef_1 > 1 + self.epsilon_high) & (adv > 0)
            self._metrics["clip_ratio/low_mean"].append(
                ((is_low & mask).sum() / denom).item()
            )
            self._metrics["clip_ratio/high_mean"].append(
                ((is_high & mask).sum() / denom).item()
            )
            self._metrics["clip_ratio/region_mean"].append(
                (((is_low | is_high) & mask).sum() / denom).item()
            )
            if mask.any():
                masked_ratio = full_ratio[mask]
                self._metrics["importance_ratio/mean"].append(masked_ratio.mean().item())
                self._metrics["importance_ratio/max"].append(masked_ratio.max().item())
                self._metrics["importance_ratio/abs_dev_mean"].append(
                    (masked_ratio - 1.0).abs().mean().item()
                )
            self._log_rift_tokens(full_ratio, entropies, advantages, completion_mask)

        return loss

    def _log_rift_tokens(self, ratio, entropies, advantages, completion_mask):
        """Append per-token (ratio, entropy, advantage) rows for completion
        tokens to ./logs.csv. This is the raw substrate for the RIFT figures
        (entropy vs |r-1|, clip-rate vs entropy decile). One file open per call
        keeps it cheap relative to the Molmo forward."""
        if entropies is None:
            return
        mask = completion_mask.bool()
        if not mask.any():
            return
        adv_tok = advantages.unsqueeze(1).expand_as(ratio)
        r = ratio[mask].reshape(-1).tolist()
        ent = entropies[mask].reshape(-1).tolist()
        a = adv_tok[mask].reshape(-1).tolist()
        file_exists = os.path.exists("./logs.csv")
        with open("./logs.csv", "a", encoding="utf-8") as f:
            if not file_exists:
                f.write("step,ratio,entropy,advantage\n")
            step = self._step
            for ri, ei, ai in zip(r, ent, a):
                f.write(f"{step},{ri},{ei},{ai}\n")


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

        # Attach newer-TRL knobs directly onto args. We do this post-construction
        # because GRPOConfig 0.15.2 rejects these as constructor kwargs. The
        # trainer reads them via getattr, so this works on old and new TRL alike.
        grpo_config.num_iterations = tc.num_iterations
        grpo_config.steps_per_generation = (
            tc.steps_per_generation if tc.steps_per_generation is not None else 1
        )
        grpo_config.epsilon = tc.epsilon
        grpo_config.epsilon_high = tc.epsilon_high
        grpo_config.importance_sampling_level = tc.importance_sampling_level
        grpo_config.scale_rewards = tc.scale_rewards
        grpo_config.delta = tc.delta
        grpo_config.top_p = tc.top_p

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
