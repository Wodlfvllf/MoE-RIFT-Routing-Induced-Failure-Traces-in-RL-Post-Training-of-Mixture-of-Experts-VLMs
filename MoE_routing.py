"""GRPO fine-tuning pipeline for HF-native VLM reasoning experiments.

Default target: Qwen2.5-VL-7B on `lmms-lab/multimodal-open-r1-8k-verified`.
DeepSeek-VL2 uses a custom processor / `prepare_inputs_embeds` path, so it is
handled by `deepseek_vl2_moe_rollout.py` instead of this stock TRL trainer.

Composable classes:
    * `WindowsCompat`           - native import-order / encoding workarounds.
    * `ModelConfig`             - VLM + LoRA configuration.
    * `DatasetConfig`           - dataset + reasoning-format configuration.
    * `TrainingConfig`          - GRPO hyperparameters.
    * `VLMLoader`               - loads the VLM + processor and wraps with LoRA.
    * `MultimodalDatasetBuilder`- downloads + templates the multimodal dataset.
    * `RewardFunctions`         - `format_reward` + `accuracy_reward` callables.
    * `GRPOTrainingPipeline`    - orchestrates everything.
"""

# ---------------------------------------------------------------------------
# Windows import-order workarounds — must run BEFORE torch / trl are imported.
# ---------------------------------------------------------------------------
import os
import sys
from pathlib import Path

# Block bitsandbytes before transformers/peft probe it. We don't use 8/4-bit
# quantization, and on Windows the bnb CUDA DLL probe prints a noisy traceback
# at import time. Stubbing it as None makes `import bitsandbytes` raise
# ModuleNotFoundError, which transformers/peft handle gracefully.
sys.modules["bitsandbytes"] = None  # type: ignore[assignment]

# Pin to a single GPU BEFORE torch is imported, so HF Trainer cannot detect
# n_gpu > 1 and wrap the model in nn.DataParallel. DataParallel is incompatible
# with Qwen2.5-VL + LoRA here (vision replicas can have no floating params ->
# StopIteration in `self.visual.dtype`). Use GRPO_CUDA_VISIBLE_DEVICES only if
# you intentionally want to override this from the shell.
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("GRPO_CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class WindowsCompat:
    """Workarounds for Windows-specific native crashes / decoding issues."""

    _original_read_text = Path.read_text

    @classmethod
    def preload_pyarrow(cls) -> None:
        """Import pyarrow.dataset before CUDA PyTorch to avoid a DLL crash."""
        import pyarrow.dataset  # noqa: F401  (import side-effect required)

    @classmethod
    def patch_path_read_text_utf8(cls) -> None:
        """Default `Path.read_text` to UTF-8 so TRL chat templates load on Windows."""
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
# Heavy imports (order matters on Windows: pyarrow already loaded above).
# ---------------------------------------------------------------------------
import datetime
import logging
import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import torch

WindowsCompat.patch_path_read_text_utf8()
try:
    from trl import GRPOConfig, GRPOTrainer
finally:
    WindowsCompat.restore_path_read_text()

from datasets import Dataset, load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)

# Optional: math-aware accuracy reward (falls back to text match if missing).
try:
    from math_verify import LatexExtractionConfig, parse as mv_parse, verify as mv_verify
    from latex2sympy2_extended import NormalizationConfig
    _MATH_VERIFY_AVAILABLE = True
except ImportError:
    _MATH_VERIFY_AVAILABLE = False

# math_verify is useful, but on native Windows it can spawn helper processes
# during parsing. In this environment those children print WinError 6 traces
# even when training continues. Keep it enabled by default on Linux/WSL, and
# make it explicitly opt-in on Windows.
_USE_MATH_VERIFY = _MATH_VERIFY_AVAILABLE and (
    os.name != "nt" or os.environ.get("GRPO_USE_MATH_VERIFY", "0") == "1"
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("gradio_client").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Backend registry: model class + sane LoRA targets per VLM family.
# ---------------------------------------------------------------------------
BACKENDS: dict = {
    "qwen2_5_vl": {
        "model_cls": Qwen2_5_VLForConditionalGeneration,
        "default_model": "Qwen/Qwen2.5-VL-7B-Instruct",
        "lora_targets": ("q_proj", "v_proj"),
        "prompt_style": "typed_content",
        "is_moe": False,
        "trl_grpo_supported": True,
        # Dense LLM, single-GPU friendly.
        "default_device_map": "cuda:0",
    },
    "qwen2_5_vl_3b": {
        "model_cls": Qwen2_5_VLForConditionalGeneration,
        "default_model": "Qwen/Qwen2.5-VL-3B-Instruct",
        "lora_targets": ("q_proj", "v_proj"),
        "prompt_style": "typed_content",
        "is_moe": False,
        "trl_grpo_supported": True,
        "default_device_map": "cuda:0",
    },
    "qwen2_5_vl_7b": {
        "model_cls": Qwen2_5_VLForConditionalGeneration,
        "default_model": "Qwen/Qwen2.5-VL-7B-Instruct",
        "lora_targets": ("q_proj", "v_proj"),
        "prompt_style": "typed_content",
        "is_moe": False,
        "trl_grpo_supported": True,
        "default_device_map": "cuda:0",
    },
    "qwen2_5_vl_32b": {
        "model_cls": Qwen2_5_VLForConditionalGeneration,
        "default_model": "Qwen/Qwen2.5-VL-32B-Instruct",
        "lora_targets": ("q_proj", "v_proj"),
        "prompt_style": "typed_content",
        "is_moe": False,
        "trl_grpo_supported": True,
        "default_device_map": "auto",
    },
    # DeepSeek-VL2 is a MoE VLM family. Use AutoModelForCausalLM with
    # trust_remote_code=True; the official repo registers the right class.
    # We exclude expert/gate/router matrices from LoRA so router behavior
    # stays intact (critical for RIFT-style routing analysis).
    "deepseek_vl2": {
        "model_cls": AutoModelForCausalLM,
        "default_model": "deepseek-ai/deepseek-vl2-tiny",
        "lora_targets": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "prompt_style": "image_placeholder",
        "is_moe": True,
        "trl_grpo_supported": False,
        "default_device_map": "cuda:0",
    },
}


# ---------------------------------------------------------------------------
# Configuration dataclasses.
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    # Switch this to flip backends. Choose from BACKENDS keys.
    backend: str = "qwen2_5_vl_7b"
    # When None, falls back to BACKENDS[backend]["default_model"].
    model_name: Optional[str] = None
    trust_remote_code: bool = True
    # When None, falls back to BACKENDS[backend]["default_device_map"].
    device_map: Optional[str] = None

    lora_r: int = 8
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    # When None, falls back to BACKENDS[backend]["lora_targets"].
    lora_target_modules: Optional[Sequence[str]] = None
    lora_bias: str = "none"

    # Keep routers/gates frozen by default. This is the stable MoE baseline.
    # Turn on only for the collapse-induction ablation.
    train_router: bool = False

    def resolved_model_name(self) -> str:
        return self.model_name or BACKENDS[self.backend]["default_model"]

    def resolved_device_map(self) -> str:
        return self.device_map or BACKENDS[self.backend]["default_device_map"]

    def resolved_lora_targets(self) -> Sequence[str]:
        return self.lora_target_modules or BACKENDS[self.backend]["lora_targets"]

    def prompt_style(self) -> str:
        return BACKENDS[self.backend]["prompt_style"]

    def is_moe(self) -> bool:
        return bool(BACKENDS[self.backend]["is_moe"])

    def trl_grpo_supported(self) -> bool:
        return bool(BACKENDS[self.backend]["trl_grpo_supported"])


@dataclass
class DatasetConfig:
    dataset_name: str = "lmms-lab/multimodal-open-r1-8k-verified"
    train_split: str = "train[:5%]"
    test_size: float = 0.2
    seed: int = 42
    columns_to_drop: Sequence[str] = ("problem", "original_question", "original_answer")

    system_prompt: str = (
        "A conversation between User and Assistant. The user asks a question, "
        "and the Assistant solves it. The assistant first thinks about the "
        "reasoning process in the mind and then provides the user with the "
        "answer. The reasoning process and answer are enclosed within <think> "
        "</think> and <answer> </answer> tags, respectively, i.e., "
        "<think> reasoning process here </think><answer> answer here </answer>"
    )


@dataclass
class TrainingConfig:
    output_dir: str = "./trl_grpo_vlm_outputs"
    learning_rate: float = 1e-5
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    num_train_epochs: float = 1.0
    max_steps: int = -1  # -1 means use num_train_epochs
    max_completion_length: int = 1024
    num_generations: int = 8
    logging_steps: int = 1
    save_steps: int = 50
    max_grad_norm: float = 1.0
    report_to: str = "trackio"
    project_name: str = "GRPO-VLM-Multimodal-Reasoning"
    run_name_prefix: str = "qwen2.5-vl-7b-open-r1-grpo"

    # Router diagnostics are enabled by default for MoE experiments. The first
    # implementation records trainable/frozen status and keeps output configs
    # ready; detailed per-layer router hooks can be added once the backend's
    # router module names are confirmed.
    enable_router_diagnostics: bool = True

    # --- vLLM rollout acceleration (Linux/WSL2 only). ---------------------
    # When True, TRL uses vLLM to generate completions instead of HF
    # `.generate()`. Typical speedup: 5-15x on GRPO rollouts.
    # NOTE: vLLM does NOT support native Windows; run under WSL2 or Linux.
    use_vllm: bool = False
    # "colocate" shares the training GPU(s); "server" talks to a separate
    # vLLM process started with `trl vllm-serve ...`. For VLMs, "server" is
    # far more stable.
    vllm_mode: str = "colocate"
    vllm_gpu_memory_utilization: float = 0.4
    vllm_max_model_length: int = 4096
    vllm_tensor_parallel_size: int = 1
    # Only used when vllm_mode="server".
    vllm_server_host: str = "0.0.0.0"
    vllm_server_port: int = 8000

    # Windows-safe defaults. Multiprocessing DataLoader workers and pinned
    # memory both add process/thread paths that have been unstable in this env.
    dataloader_num_workers: int = 0
    dataloader_pin_memory: bool = False

    @property
    def effective_batch_size(self) -> int:
        return self.per_device_train_batch_size * self.gradient_accumulation_steps

    def build_run_name(self) -> str:
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        return f"{self.run_name_prefix}-{timestamp}"


# ---------------------------------------------------------------------------
# Model + processor loading.
# ---------------------------------------------------------------------------
class VLMLoader:
    def __init__(self, config: ModelConfig, use_cuda: bool) -> None:
        self.config = config
        self.use_cuda = use_cuda
        self.dtype = self._pick_dtype(use_cuda)

    @staticmethod
    def _pick_dtype(use_cuda: bool) -> torch.dtype:
        if not use_cuda:
            return torch.float32
        # Prefer bf16 only on Ampere+ (compute capability >= 8.0). Some CUDA /
        # PyTorch combinations report bf16 availability too optimistically on
        # Turing, where bf16 is not native and can be unstable/slow.
        major, _minor = torch.cuda.get_device_capability(0)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16

    def load(self):
        backend = self.config.backend
        if backend not in BACKENDS:
            raise ValueError(
                f"Unknown backend '{backend}'. Choose from {list(BACKENDS)}."
            )
        spec = BACKENDS[backend]
        model_name = self.config.resolved_model_name()
        device_map = self.config.resolved_device_map()

        logger.info(
            "Loading VLM %s [backend=%s, dtype=%s, device_map=%s]",
            model_name, backend, self.dtype, device_map,
        )
        model_cls = spec["model_cls"]
        model = model_cls.from_pretrained(
            pretrained_model_name_or_path=model_name,
            torch_dtype=self.dtype,
            device_map=device_map,
            trust_remote_code=self.config.trust_remote_code,
        )
        self._configure_moe_router(model)

        processor = AutoProcessor.from_pretrained(
            model_name,
            use_fast=True,
            padding_side="left",
            trust_remote_code=self.config.trust_remote_code,
        )

        model = self._apply_lora(model)
        return model, processor

    def _apply_lora(self, model):
        targets = list(self.config.resolved_lora_targets())
        lora_config = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            target_modules=targets,
            lora_dropout=self.config.lora_dropout,
            bias=self.config.lora_bias,
            task_type=TaskType.CAUSAL_LM,
        )
        logger.info(
            "Applying LoRA (r=%d, alpha=%d, targets=%s)",
            self.config.lora_r, self.config.lora_alpha, targets,
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        return model

    def _configure_moe_router(self, model) -> None:
        if not self.config.is_moe():
            return

        # Ask remote-code MoE implementations to expose router outputs when
        # they support these config flags. Unsupported flags are harmless attrs.
        for attr in ("output_router_logits", "router_aux_loss_coef"):
            if hasattr(model.config, attr):
                logger.info("MoE config: %s=%s", attr, getattr(model.config, attr))
        if hasattr(model.config, "output_router_logits"):
            model.config.output_router_logits = True

        router_keywords = ("router", "gate", "gating")
        router_params = [
            (name, param)
            for name, param in model.named_parameters()
            if any(key in name.lower() for key in router_keywords)
        ]
        if not router_params:
            logger.warning(
                "MoE backend selected but no router/gate parameters were found by name. "
                "Training will proceed, but router-freeze diagnostics may be incomplete."
            )
            return

        for _name, param in router_params:
            param.requires_grad = self.config.train_router
        logger.info(
            "MoE router parameters: %d tensors, train_router=%s",
            len(router_params), self.config.train_router,
        )


# ---------------------------------------------------------------------------
# Dataset processing.
# ---------------------------------------------------------------------------
class MultimodalDatasetBuilder:
    """Loads the multimodal R1 dataset and templates it for GRPO."""

    def __init__(self, config: DatasetConfig, processor, prompt_style: str) -> None:
        self.config = config
        self.processor = processor
        self.prompt_style = prompt_style

    def build(self) -> tuple[Dataset, Dataset]:
        logger.info("Loading dataset %s [%s]", self.config.dataset_name, self.config.train_split)
        raw = load_dataset(self.config.dataset_name, split=self.config.train_split)
        split = raw.train_test_split(test_size=self.config.test_size, seed=self.config.seed)
        train_ds, test_ds = split["train"], split["test"]

        train_ds = train_ds.map(self._make_conversation)
        drop_cols = [c for c in self.config.columns_to_drop if c in train_ds.column_names]
        if drop_cols:
            train_ds = train_ds.remove_columns(drop_cols)

        logger.info(
            "Dataset ready: train=%d, test=%d, columns=%s",
            len(train_ds), len(test_ds), train_ds.column_names,
        )
        return train_ds, test_ds

    def _make_conversation(self, example: dict) -> dict:
        # TRL >= 1.4 requires *raw* conversational prompts (list of message
        # dicts) for multimodal training and applies the chat template
        # internally. Do NOT pre-render with `apply_chat_template` here.
        if self.prompt_style == "image_placeholder":
            conversation = [
                {"role": "system", "content": self.config.system_prompt},
                {"role": "user", "content": f"<image>\n{example['problem']}"},
            ]
            return {"prompt": conversation, "image": example["image"]}

        conversation = [
            {"role": "system", "content": self.config.system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": example["problem"]},
                ],
            },
        ]
        return {"prompt": conversation, "image": example["image"]}


# ---------------------------------------------------------------------------
# Reward functions.
# ---------------------------------------------------------------------------
class RewardFunctions:
    """Reward callables compatible with `GRPOTrainer.reward_funcs`."""

    # Non-anchored pattern. Whitespace between/around tags is allowed so the
    # model gets credit for the common variants (no leading newline, trailing
    # space, etc.). Both blocks must be non-empty.
    FORMAT_PATTERN = r"<think>\s*(.+?)\s*</think>\s*<answer>\s*(.+?)\s*</answer>"
    # Partial credit for emitting just an <answer>...</answer> block (gives
    # GRPO a non-zero signal in early steps so groups have reward variance).
    PARTIAL_ANSWER_PATTERN = r"<answer>\s*(.+?)\s*</answer>"

    def __init__(self) -> None:
        self._format_re = re.compile(self.FORMAT_PATTERN, flags=re.DOTALL)
        self._partial_re = re.compile(self.PARTIAL_ANSWER_PATTERN, flags=re.DOTALL)

    def as_list(self) -> List[Callable]:
        return [self.format_reward, self.accuracy_reward]

    # --- Helpers -----------------------------------------------------------
    @staticmethod
    def _completion_text(completion) -> str:
        """Normalize a TRL completion to a string.

        With conversational prompts, TRL hands back a list of message dicts
        (e.g. ``[{"role": "assistant", "content": "..."}]``). With plain-text
        prompts it hands back a raw string.
        """
        if isinstance(completion, str):
            return completion
        if isinstance(completion, list) and completion:
            last = completion[-1]
            if isinstance(last, dict):
                content = last.get("content", "")
                if isinstance(content, list):
                    # Multimodal content: join all text parts.
                    return "".join(
                        part.get("text", "")
                        for part in content
                        if isinstance(part, dict)
                    )
                return content if isinstance(content, str) else str(content)
        return str(completion)

    # --- Reward 1: format compliance ---------------------------------------
    def format_reward(self, completions, **_) -> List[float]:
        """1.0 for full <think>...</think><answer>...</answer>, 0.25 for just
        <answer>...</answer>, 0.0 otherwise. The partial credit guarantees
        early reward variance for GRPO advantage estimation."""
        scores: List[float] = []
        for c in completions:
            t = self._completion_text(c)
            if self._format_re.search(t):
                scores.append(1.0)
            elif self._partial_re.search(t):
                scores.append(0.25)
            else:
                scores.append(0.0)
        return scores

    # --- Reward 2: correctness --------------------------------------------
    def accuracy_reward(self, completions, solution, **_) -> List[Optional[float]]:
        rewards: List[Optional[float]] = []
        for completion, sol in zip(completions, solution):
            rewards.append(self._score_one(self._completion_text(completion), sol))
        return rewards

    def _score_one(self, completion: str, sol: str) -> Optional[float]:
        # Try the <answer>...</answer> block first; fall back to the full
        # completion. Untrained models rarely emit LaTeX/\boxed answers, so
        # passing the raw completion to math_verify usually yields []. The
        # <answer> block is much more likely to contain just the final value.
        answer_block = self._extract_answer_block(completion)
        candidates = [answer_block, completion] if answer_block != completion else [completion]

        if _USE_MATH_VERIFY:
            try:
                gold_parsed = mv_parse(sol, extraction_mode="first_match")
            except Exception:
                gold_parsed = []
            if gold_parsed:
                for cand in candidates:
                    try:
                        pred_parsed = mv_parse(
                            cand,
                            extraction_config=[
                                LatexExtractionConfig(
                                    normalization_config=NormalizationConfig(
                                        nits=False,
                                        malformed_operators=False,
                                        basic_latex=True,
                                        boxed="all",
                                        units=True,
                                    ),
                                    boxed_match_priority=0,
                                    try_extract_without_anchor=False,
                                )
                            ],
                            extraction_mode="first_match",
                        )
                    except Exception as exc:
                        logger.debug("math_verify parse failed: %s", exc)
                        continue
                    if not pred_parsed:
                        continue
                    try:
                        if bool(mv_verify(gold_parsed, pred_parsed)):
                            return 1.0
                    except Exception as exc:
                        logger.debug("math_verify verify failed: %s", exc)
                        continue
                # math_verify ran but never found a matching prediction.
                # Fall through to text equality so we still emit a 0/1 reward.

        # Fallback: normalized text equality on the <answer> block if present.
        pred_answer = self._extract_answer_block(completion)
        return float(self._answers_match(pred_answer, sol))

    @staticmethod
    def _extract_answer_block(text: str) -> str:
        match = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.DOTALL)
        return match.group(1) if match else text

    @classmethod
    def _answers_match(cls, pred: str, gold: str) -> bool:
        pred_norm = cls._normalize_answer(pred)
        gold_norm = cls._normalize_answer(gold)
        if pred_norm and pred_norm == gold_norm:
            return True

        pred_num = cls._last_number(pred_norm)
        gold_num = cls._last_number(gold_norm)
        if pred_num is None or gold_num is None:
            return False
        return abs(pred_num - gold_num) <= max(1e-6, abs(gold_num) * 1e-6)

    @classmethod
    def _normalize_answer(cls, text: str) -> str:
        text = cls._extract_answer_block(str(text))
        boxed = re.search(r"\\boxed\{([^{}]+)\}", text)
        if boxed:
            text = boxed.group(1)
        text = text.strip().lower()
        text = re.sub(r"\\(?:mathrm|text)\{([^{}]*)\}", r"\1", text)
        text = text.replace("$", "")
        text = text.replace("\\left", "").replace("\\right", "")
        text = text.replace("\\,", "").replace("\\!", "")
        text = text.replace(",", "")
        text = re.sub(r"\b(the answer is|answer is|therefore|thus)\b", "", text)
        text = re.sub(r"\s+", "", text)
        return text.strip(" .;:")

    @staticmethod
    def _last_number(text: str) -> Optional[float]:
        matches = re.findall(r"-?\d+(?:\.\d+)?(?:/-?\d+(?:\.\d+)?)?", text)
        if not matches:
            return None
        value = matches[-1]
        if "/" in value:
            numerator, denominator = value.split("/", 1)
            try:
                return float(numerator) / float(denominator)
            except ZeroDivisionError:
                return None
        return float(value)


# ---------------------------------------------------------------------------
# Pipeline orchestrator.
# ---------------------------------------------------------------------------
@dataclass
class GRPOTrainingPipeline:
    model_config: ModelConfig = field(default_factory=ModelConfig)
    dataset_config: DatasetConfig = field(default_factory=DatasetConfig)
    training_config: TrainingConfig = field(default_factory=TrainingConfig)

    def __post_init__(self) -> None:
        self.use_cuda = torch.cuda.is_available()
        if not self.use_cuda:
            logger.warning("CUDA not available; VLM training will be impractically slow on CPU.")
        if not _MATH_VERIFY_AVAILABLE:
            logger.warning(
                "math_verify / latex2sympy2_extended not installed; "
                "accuracy_reward will fall back to plain text equality."
            )
        elif not _USE_MATH_VERIFY:
            logger.warning(
                "math_verify is installed but disabled on native Windows to avoid "
                "multiprocessing WinError 6 traces. Set GRPO_USE_MATH_VERIFY=1 "
                "to force it, or run under WSL/Linux for exact math verification."
            )

    def run(self) -> None:
        if not self.model_config.trl_grpo_supported():
            raise ValueError(
                f"Backend '{self.model_config.backend}' is not compatible with this stock "
                "TRL GRPOTrainer path. DeepSeek-VL2 uses DeepseekVLV2Processor, "
                "prepare_inputs_embeds(), and language_model.generate(); run "
                "deepseek_vl2_moe_rollout.py for the MoE-VLM path."
            )

        loader = VLMLoader(self.model_config, self.use_cuda)
        model, processor = loader.load()

        train_ds, _test_ds = MultimodalDatasetBuilder(
            self.dataset_config,
            processor,
            prompt_style=self.model_config.prompt_style(),
        ).build()
        rewards = RewardFunctions()

        grpo_args = self._build_grpo_config(loader.dtype)
        trainer = GRPOTrainer(
            model=model,
            processing_class=processor,
            reward_funcs=rewards.as_list(),
            args=grpo_args,
            train_dataset=train_ds,
        )

        logger.info(
            "Starting GRPO-VLM training: backend=%s, model=%s, epochs=%s, "
            "max_steps=%s, effective batch=%d, generations/step=%d, train_router=%s",
            self.model_config.backend,
            self.model_config.resolved_model_name(),
            self.training_config.num_train_epochs,
            self.training_config.max_steps,
            self.training_config.effective_batch_size,
            grpo_args.num_generations,
            self.model_config.train_router,
        )
        trainer.train()

        logger.info("Training complete. Outputs in %s", self.training_config.output_dir)

    def _build_grpo_config(self, dtype: torch.dtype) -> GRPOConfig:
        tc = self.training_config
        vllm_kwargs: dict = {}
        if tc.use_vllm:
            vllm_kwargs = {
                "use_vllm": True,
                "vllm_mode": tc.vllm_mode,
                "vllm_gpu_memory_utilization": tc.vllm_gpu_memory_utilization,
                "vllm_max_model_length": tc.vllm_max_model_length,
                "vllm_tensor_parallel_size": tc.vllm_tensor_parallel_size,
            }
            if tc.vllm_mode == "server":
                vllm_kwargs["vllm_server_host"] = tc.vllm_server_host
                vllm_kwargs["vllm_server_port"] = tc.vllm_server_port
            logger.info("vLLM rollouts ENABLED (mode=%s)", tc.vllm_mode)
        else:
            logger.info("vLLM rollouts DISABLED (using HF .generate)")

        return GRPOConfig(
            output_dir=tc.output_dir,
            learning_rate=tc.learning_rate,
            per_device_train_batch_size=tc.per_device_train_batch_size,
            gradient_accumulation_steps=tc.gradient_accumulation_steps,
            num_train_epochs=tc.num_train_epochs,
            max_steps=tc.max_steps,
            # NOTE: TRL >= 1.4 removed `max_prompt_length`; prompts are now
            # truncated via the processor / generation_kwargs instead.
            max_completion_length=tc.max_completion_length,
            num_generations=tc.num_generations,
            logging_steps=tc.logging_steps,
            save_strategy="steps",
            save_steps=tc.save_steps,
            max_grad_norm=tc.max_grad_norm,
            # Precision: bf16 on Ampere+, fp16 on Turing, fp32 on CPU.
            bf16=(dtype == torch.bfloat16),
            fp16=(dtype == torch.float16),
            use_cpu=not self.use_cuda,
            # Critical for VLM rewards: keep the `solution` column accessible.
            remove_unused_columns=False,
            # Windows: keep data loading single-process and avoid pinned-memory
            # helper threads/processes that triggered WinError 6 in this env.
            dataloader_num_workers=tc.dataloader_num_workers,
            dataloader_pin_memory=tc.dataloader_pin_memory,
            report_to=tc.report_to,
            project=tc.project_name,
            run_name=tc.build_run_name(),
            push_to_hub=False,
            **vllm_kwargs,
        )

def _apply_env_overrides(
    model_config: ModelConfig,
    dataset_config: DatasetConfig,
    training_config: TrainingConfig,
) -> None:
    """Small env-var override layer for quick smoke tests / backend swaps."""
    if value := os.environ.get("GRPO_BACKEND"):
        model_config.backend = value
    if value := os.environ.get("GRPO_MODEL_NAME"):
        model_config.model_name = value
    if value := os.environ.get("GRPO_DEVICE_MAP"):
        model_config.device_map = value
    if value := os.environ.get("GRPO_TRAIN_ROUTER"):
        model_config.train_router = value.strip().lower() in {"1", "true", "yes", "on"}
    if value := os.environ.get("GRPO_TRAIN_SPLIT"):
        dataset_config.train_split = value
    if value := os.environ.get("GRPO_OUTPUT_DIR"):
        training_config.output_dir = value
    if value := os.environ.get("GRPO_REPORT_TO"):
        training_config.report_to = value
    if value := os.environ.get("GRPO_MAX_STEPS"):
        training_config.max_steps = int(value)
    if value := os.environ.get("GRPO_MAX_COMPLETION_LENGTH"):
        training_config.max_completion_length = int(value)
    if value := os.environ.get("GRPO_NUM_GENERATIONS"):
        training_config.num_generations = int(value)
    if value := os.environ.get("GRPO_USE_VLLM"):
        training_config.use_vllm = value.strip().lower() in {"1", "true", "yes", "on"}
    if value := os.environ.get("GRPO_RUN_NAME_PREFIX"):
        training_config.run_name_prefix = value


def main() -> None:
    model_config = ModelConfig()
    dataset_config = DatasetConfig()
    training_config = TrainingConfig()
    _apply_env_overrides(model_config, dataset_config, training_config)
    GRPOTrainingPipeline(
        model_config=model_config,
        dataset_config=dataset_config,
        training_config=training_config,
    ).run()


if __name__ == "__main__":
    # Required on Windows whenever any library may use multiprocessing.spawn
    # (HF Trainer, accelerate, datasets, etc.).
    import multiprocessing

    multiprocessing.freeze_support()
    main()
