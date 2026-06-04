"""GRPO fine-tuning pipeline for HF-native VLM reasoning experiments.

Default target: DeepSeek-VL2 Tiny on `lmms-lab/multimodal-open-r1-8k-verified`.
DeepSeek-VL2 uses its official `DeepseekVLV2Processor` +
`prepare_inputs_embeds` path, so this file routes that backend through a small
custom GRPO loop while keeping the stock TRL path available for Qwen backends.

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
import math
import random
import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import torch
import torch.nn.functional as F

WindowsCompat.patch_path_read_text_utf8()
try:
    try:
        from trl import GRPOConfig, GRPOTrainer
    except ImportError:
        GRPOConfig = None  # type: ignore[assignment]
        GRPOTrainer = None  # type: ignore[assignment]
finally:
    WindowsCompat.restore_path_read_text()

from datasets import Dataset, load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)

try:
    from deepseek_vl2.models import DeepseekVLV2ForCausalLM, DeepseekVLV2Processor  # type: ignore[reportMissingImports]  # noqa: F401
except ImportError:
    DeepseekVLV2Processor = None


if DeepseekVLV2Processor is not None:
    class TRLDeepseekVLV2Processor(DeepseekVLV2Processor):
        """Expose tokenizer-style fields on the processor object for TRL."""

        _ROLE_TAGS = {
            "system": "<|System|>",
            "user": "<|User|>",
            "assistant": "<|Assistant|>",
            "<|User|>": "<|User|>",
            "<|Assistant|>": "<|Assistant|>",
        }

        def _compat_get(self, name: str):
            tokenizer = getattr(self, "tokenizer", None)
            if tokenizer is not None and hasattr(tokenizer, name):
                return getattr(tokenizer, name)
            return self.__dict__.get(f"_compat_{name}")

        def _compat_set(self, name: str, value) -> None:
            tokenizer = getattr(self, "tokenizer", None)
            if tokenizer is not None and hasattr(tokenizer, name):
                setattr(tokenizer, name, value)
            else:
                self.__dict__[f"_compat_{name}"] = value

        @property
        def pad_token_id(self):
            return self._compat_get("pad_token_id")

        @pad_token_id.setter
        def pad_token_id(self, value) -> None:
            self._compat_set("pad_token_id", value)

        @property
        def eos_token_id(self):
            return self._compat_get("eos_token_id")

        @eos_token_id.setter
        def eos_token_id(self, value) -> None:
            self._compat_set("eos_token_id", value)

        @property
        def bos_token_id(self):
            return self._compat_get("bos_token_id")

        @bos_token_id.setter
        def bos_token_id(self, value) -> None:
            self._compat_set("bos_token_id", value)

        @property
        def pad_token(self):
            return self._compat_get("pad_token")

        @pad_token.setter
        def pad_token(self, value) -> None:
            self._compat_set("pad_token", value)

        @property
        def eos_token(self):
            return self._compat_get("eos_token")

        @eos_token.setter
        def eos_token(self, value) -> None:
            self._compat_set("eos_token", value)

        @property
        def bos_token(self):
            return self._compat_get("bos_token")

        @bos_token.setter
        def bos_token(self, value) -> None:
            self._compat_set("bos_token", value)

        @property
        def padding_side(self):
            return self._compat_get("padding_side")

        @padding_side.setter
        def padding_side(self, value) -> None:
            self._compat_set("padding_side", value)

        @staticmethod
        def _render_content(content) -> str:
            if isinstance(content, list):
                parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image":
                        parts.append("<image>")
                    elif isinstance(part, dict) and part.get("type") == "text":
                        parts.append(str(part.get("text", "")))
                    else:
                        parts.append(str(part))
                return "\n".join(part for part in parts if part)
            return str(content)

        def apply_chat_template(
            self,
            conversation,
            tools=None,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            continue_final_message: bool = False,
            **kwargs,
        ):
            del tools, kwargs
            if tokenize:
                raise NotImplementedError("TRLDeepseekVLV2Processor only supports tokenize=False for chat rendering.")

            rendered = []
            for message in conversation:
                role = self._ROLE_TAGS.get(message.get("role", ""), message.get("role", "user"))
                content = self._render_content(message.get("content", ""))
                rendered.append(f"{role}\n{content}".rstrip())

            if add_generation_prompt:
                rendered.append("<|Assistant|>")
            elif continue_final_message and rendered:
                rendered[-1] = rendered[-1].rstrip()

            return "\n".join(part for part in rendered if part)

        def __call__(self, *args, **kwargs):
            if args and isinstance(args[0], (list, tuple)) and args[0] and isinstance(args[0][0], str):
                return self.tokenizer(*args, **kwargs)
            if args and isinstance(args[0], str):
                return self.tokenizer(*args, **kwargs)
            return super().__call__(*args, **kwargs)

        def batch_decode(self, *args, **kwargs):
            return self.tokenizer.batch_decode(*args, **kwargs)
else:
    TRLDeepseekVLV2Processor = None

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
    # DeepSeek-VL2 is a MoE VLM family. Importing the official deepseek_vl2
    # package registers DeepseekVLV2ForCausalLM with AutoModelForCausalLM.
    # We keep LoRA on attention projections only so router/expert behavior is
    # not accidentally modified by adapter targets.
    "deepseek_vl2": {
        "model_cls": AutoModelForCausalLM,
        "default_model": "deepseek-ai/deepseek-vl2-tiny",
        "lora_targets": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "prompt_style": "image_placeholder",
        "is_moe": True,
        "custom_grpo_supported": True,
        "trl_grpo_supported": False,
        "default_device_map": "cuda:0",
    },
}


DEEPSEEK_VL2_INSTALL_HINT = (
    "DeepSeek-VL2 requires the official package because the HF model uses "
    "DeepseekVLV2Processor and registers DeepseekVLV2ForCausalLM from that "
    "package. Install it with: git clone https://github.com/deepseek-ai/"
    "DeepSeek-VL2.git && cd DeepSeek-VL2 && pip install -e ."
)


# ---------------------------------------------------------------------------
# Configuration dataclasses.
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    # Switch this to flip backends. Choose from BACKENDS keys.
    backend: str = "deepseek_vl2"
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

    def custom_grpo_supported(self) -> bool:
        return bool(BACKENDS[self.backend].get("custom_grpo_supported", False))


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
    output_dir: str = "./deepseek_vl2_tiny_grpo_outputs"
    learning_rate: float = 1e-5
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    num_train_epochs: float = 1.0
    # Default is a one-step smoke run for DeepSeek-VL2 Tiny. Set -1 for a full
    # epoch schedule, or override with GRPO_MAX_STEPS for longer experiments.
    max_steps: int = 1
    max_completion_length: int = 512
    num_generations: int = 2
    generation_temperature: float = 0.7
    generation_top_p: float = 0.9
    generation_repetition_penalty: float = 1.05
    clip_epsilon: float = 0.2
    kl_beta: float = 0.0
    logging_steps: int = 1
    save_steps: int = 50
    max_grad_norm: float = 1.0
    report_to: str = "none"
    project_name: str = "GRPO-VLM-Multimodal-Reasoning"
    run_name_prefix: str = "deepseek-vl2-tiny-open-r1-grpo"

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
        if not self.use_cuda and isinstance(device_map, str) and device_map.startswith("cuda"):
            device_map = "cpu"

        if backend == "deepseek_vl2":
            self._require_deepseek_vl2_package()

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
        self._set_moe_topk_method(model)

        if backend == "deepseek_vl2":
            processor = self._load_deepseek_vl2_processor(model_name)
        else:
            processor = AutoProcessor.from_pretrained(
                model_name,
                use_fast=True,
                padding_side="left",
                trust_remote_code=self.config.trust_remote_code,
            )

        model = self._apply_lora(model)
        self._configure_moe_router(model)
        return model, processor

    @staticmethod
    def _require_deepseek_vl2_package() -> None:
        try:
            from deepseek_vl2.models import DeepseekVLV2ForCausalLM  # type: ignore[reportMissingImports]  # noqa: F401
        except ImportError as exc:
            raise ImportError(DEEPSEEK_VL2_INSTALL_HINT) from exc

    @staticmethod
    def _load_deepseek_vl2_processor(model_name: str):
        try:
            from deepseek_vl2.models import DeepseekVLV2Processor  # type: ignore[reportMissingImports]
        except ImportError as exc:
            raise ImportError(DEEPSEEK_VL2_INSTALL_HINT) from exc
        processor_cls = TRLDeepseekVLV2Processor or DeepseekVLV2Processor
        return processor_cls.from_pretrained(model_name)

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

        router_params = []
        for module_name, module in model.named_modules():
            if module.__class__.__name__ != "MoEGate":
                continue
            for param_name, param in module.named_parameters(recurse=False):
                router_params.append((f"{module_name}.{param_name}", param))
        if not router_params:
            logger.warning(
                "MoE backend selected but no MoEGate direct parameters were found. "
                "Training will proceed, but router diagnostics may be incomplete."
            )
            return

        for _name, param in router_params:
            param.requires_grad = self.config.train_router
        logger.info(
            "MoE router parameters: %d tensors, train_router=%s",
            len(router_params), self.config.train_router,
        )

    def _set_moe_topk_method(self, model) -> None:
        if not self.config.is_moe():
            return

        language_config = getattr(model.config, "language_config", None)
        if language_config is not None and hasattr(language_config, "topk_method"):
            logger.info("DeepSeek MoE topk_method=%s", language_config.topk_method)

        changed = 0
        for module in model.modules():
            if module.__class__.__name__ == "MoEGate" and hasattr(module, "topk_method"):
                if module.topk_method != "greedy":
                    module.topk_method = "greedy"
                    changed += 1
        if changed:
            logger.info("Set %d MoEGate modules to topk_method='greedy'", changed)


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
# DeepSeek-VL2 custom rollout path.
# ---------------------------------------------------------------------------
class DeepSeekVL2GRPORolloutTrainer:
    """Minimal GRPO-style loop for DeepSeek-VL2's official VLM API.

    The stock TRL GRPOTrainer expects a standard HF multimodal processor. The
    official DeepSeek-VL2 path instead builds `BatchCollateOutput`, calls
    `prepare_inputs_embeds`, and then generates from the DeepseekVLV2 model.
    This trainer keeps that contract and applies group-normalized rewards to the
    generated assistant-token log probabilities.
    """

    def __init__(
        self,
        model,
        processor,
        reward_funcs: Sequence[Callable],
        train_dataset: Dataset,
        dataset_config: DatasetConfig,
        training_config: TrainingConfig,
        dtype: torch.dtype,
    ) -> None:
        if DeepseekVLV2Processor is None:
            raise ImportError(DEEPSEEK_VL2_INSTALL_HINT)
        if not isinstance(processor, DeepseekVLV2Processor):
            raise TypeError(
                "DeepSeek-VL2 backend requires DeepseekVLV2Processor; "
                f"got {processor.__class__.__name__}."
            )

        self.model = model
        self.vl_model = self._unwrap_deepseek_model(model)
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.reward_funcs = list(reward_funcs)
        self.train_dataset = train_dataset
        self.dataset_config = dataset_config
        self.training_config = training_config
        self.dtype = dtype
        self.device = self._model_device()

    @staticmethod
    def _unwrap_deepseek_model(model):
        if hasattr(model, "get_base_model"):
            return model.get_base_model()
        return model

    def _model_device(self) -> torch.device:
        for param in self.vl_model.parameters():
            if param.device.type != "meta":
                return param.device
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def train(self) -> None:
        tc = self.training_config
        if tc.use_vllm:
            logger.warning("vLLM is ignored for DeepSeek-VL2 custom rollouts on this path.")

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable_params:
            raise RuntimeError("No trainable parameters found. Check LoRA/router configuration.")

        optimizer = torch.optim.AdamW(trainable_params, lr=tc.learning_rate)
        optimizer.zero_grad(set_to_none=True)
        output_dir = Path(tc.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        total_optimizer_steps = self._total_optimizer_steps()
        optimizer_step = 0
        micro_step = 0
        epoch = 0

        logger.info(
            "Starting DeepSeek-VL2 custom GRPO loop: examples=%d, max_steps=%d, "
            "batch=%d, generations/prompt=%d, trainable_tensors=%d",
            len(self.train_dataset),
            total_optimizer_steps,
            tc.per_device_train_batch_size,
            tc.num_generations,
            len(trainable_params),
        )

        while optimizer_step < total_optimizer_steps:
            indices = list(range(len(self.train_dataset)))
            random.Random(self.dataset_config.seed + epoch).shuffle(indices)

            for start in range(0, len(indices), tc.per_device_train_batch_size):
                batch_indices = indices[start:start + tc.per_device_train_batch_size]
                examples = [self.train_dataset[int(i)] for i in batch_indices]

                records = self._generate_records(examples)
                rewards = self._compute_rewards(records)
                advantages = self._group_relative_advantages(records, rewards)
                loss, active_records = self._policy_loss(records, advantages)
                if loss is None:
                    optimizer_step += 1
                    logger.warning(
                        "step=%d/%d had zero reward variance; no parameter update was applied.",
                        optimizer_step,
                        total_optimizer_steps,
                    )
                    if optimizer_step >= total_optimizer_steps:
                        break
                    continue

                (loss / tc.gradient_accumulation_steps).backward()
                micro_step += 1

                if micro_step % tc.gradient_accumulation_steps != 0:
                    continue

                torch.nn.utils.clip_grad_norm_(trainable_params, tc.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_step += 1

                if optimizer_step % tc.logging_steps == 0:
                    logger.info(
                        "step=%d/%d loss=%.4f reward=%.4f active=%d/%d",
                        optimizer_step,
                        total_optimizer_steps,
                        float(loss.detach().cpu()),
                        float(rewards.mean().cpu()),
                        active_records,
                        len(records),
                    )
                if tc.save_steps > 0 and optimizer_step % tc.save_steps == 0:
                    self._save(output_dir / f"checkpoint-{optimizer_step}")
                if optimizer_step >= total_optimizer_steps:
                    break

            epoch += 1

        self._save(output_dir / "final")
        logger.info("DeepSeek-VL2 custom GRPO loop complete. Outputs in %s", output_dir)

    def _total_optimizer_steps(self) -> int:
        tc = self.training_config
        if tc.max_steps > 0:
            return tc.max_steps
        batches_per_epoch = math.ceil(len(self.train_dataset) / tc.per_device_train_batch_size)
        micro_steps = max(1, math.ceil(batches_per_epoch * tc.num_train_epochs))
        return max(1, math.ceil(micro_steps / tc.gradient_accumulation_steps))

    def _generate_records(self, examples: Sequence[dict]) -> list[dict]:
        records: list[dict] = []
        self.model.eval()
        for group_id, example in enumerate(examples):
            prompt = self._prompt_messages(example)
            image = self._rgb_image(example["image"])
            for _ in range(self.training_config.num_generations):
                completion = self._generate_completion(prompt, image)
                records.append(
                    {
                        "prompt": prompt,
                        "image": image,
                        "completion": completion,
                        "solution": example["solution"],
                        "group_id": group_id,
                    }
                )
        self.model.train()
        return records

    @staticmethod
    def _prompt_messages(example: dict) -> list[dict]:
        messages = []
        for message in example["prompt"]:
            if message.get("role") == "system":
                continue
            content = message.get("content", "")
            if isinstance(content, list):
                text_parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image":
                        text_parts.append("<image>")
                    elif isinstance(part, dict) and part.get("type") == "text":
                        text_parts.append(str(part.get("text", "")))
                content = "\n".join(text_parts)
            messages.append({"role": "<|User|>", "content": str(content)})
        if not messages:
            raise ValueError("DeepSeek-VL2 example did not contain a user prompt.")
        return messages

    @staticmethod
    def _rgb_image(image):
        return image.convert("RGB") if hasattr(image, "convert") else image

    def _with_assistant(self, prompt: Sequence[dict], completion: str) -> list[dict]:
        return list(prompt) + [{"role": "<|Assistant|>", "content": completion}]

    def _prepare_inputs(self, conversation: Sequence[dict], image, inference_mode: bool):
        return self.processor(
            conversations=list(conversation),
            images=[image],
            force_batchify=True,
            inference_mode=inference_mode,
            system_prompt=self.dataset_config.system_prompt,
        ).to(self.device, dtype=self.dtype)

    def _generate_completion(self, prompt: Sequence[dict], image) -> str:
        conversation = self._with_assistant(prompt, "")
        prepare_inputs = self._prepare_inputs(conversation, image, inference_mode=True)
        do_sample = self.training_config.num_generations > 1

        with torch.no_grad():
            inputs_embeds = self.vl_model.prepare_inputs_embeds(**prepare_inputs)
            generation_kwargs = {
                "do_sample": do_sample,
                "repetition_penalty": self.training_config.generation_repetition_penalty,
            }
            if do_sample:
                generation_kwargs.update(
                    {
                        "temperature": self.training_config.generation_temperature,
                        "top_p": self.training_config.generation_top_p,
                    }
                )
            output_ids = self.vl_model.generate(
                inputs_embeds=inputs_embeds,
                input_ids=prepare_inputs.input_ids,
                images=prepare_inputs.images,
                images_seq_mask=prepare_inputs.images_seq_mask,
                images_spatial_crop=prepare_inputs.images_spatial_crop,
                attention_mask=prepare_inputs.attention_mask,
                pad_token_id=self.tokenizer.eos_token_id,
                bos_token_id=self.tokenizer.bos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                max_new_tokens=self.training_config.max_completion_length,
                use_cache=True,
                **generation_kwargs,
            )

        prompt_len = int(prepare_inputs.input_ids.shape[1])
        generated_ids = output_ids[0][prompt_len:]
        return self.tokenizer.decode(
            generated_ids.detach().cpu().tolist(),
            skip_special_tokens=False,
        ).strip()

    def _compute_rewards(self, records: Sequence[dict]) -> torch.Tensor:
        completions = [record["completion"] for record in records]
        solutions = [record["solution"] for record in records]
        total = [0.0 for _ in records]
        for reward_func in self.reward_funcs:
            values = reward_func(completions, solution=solutions)
            for idx, value in enumerate(values):
                if value is not None:
                    total[idx] += float(value)
        return torch.tensor(total, dtype=torch.float32, device=self.device)

    @staticmethod
    def _group_relative_advantages(records: Sequence[dict], rewards: torch.Tensor) -> torch.Tensor:
        advantages = torch.zeros_like(rewards)
        group_ids = sorted({record["group_id"] for record in records})
        for group_id in group_ids:
            idxs = [idx for idx, record in enumerate(records) if record["group_id"] == group_id]
            group_rewards = rewards[idxs]
            std = group_rewards.std(unbiased=False)
            if float(std.detach().cpu()) <= 1e-8:
                continue
            advantages[idxs] = (group_rewards - group_rewards.mean()) / (std + 1e-8)
        return advantages

    def _policy_loss(self, records: Sequence[dict], advantages: torch.Tensor):
        loss_terms = []
        active_records = 0
        for idx, record in enumerate(records):
            advantage = advantages[idx].detach()
            if abs(float(advantage.cpu())) <= 1e-8:
                continue
            logprob = self._completion_logprob(record)
            loss_terms.append(-advantage * logprob)
            active_records += 1
        if not loss_terms:
            return None, active_records
        return torch.stack(loss_terms).mean(), active_records

    def _completion_logprob(self, record: dict) -> torch.Tensor:
        conversation = self._with_assistant(record["prompt"], record["completion"])
        prepare_inputs = self._prepare_inputs(conversation, record["image"], inference_mode=False)
        labels = prepare_inputs.labels
        outputs = self.vl_model(
            input_ids=prepare_inputs.input_ids,
            attention_mask=prepare_inputs.attention_mask,
            images=prepare_inputs.images,
            images_seq_mask=prepare_inputs.images_seq_mask,
            images_spatial_crop=prepare_inputs.images_spatial_crop,
            use_cache=False,
            return_dict=True,
        )
        return self._mean_label_logprob(outputs.logits, labels)

    @staticmethod
    def _mean_label_logprob(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        mask = shift_labels != -100
        safe_labels = shift_labels.masked_fill(~mask, 0)
        token_logprobs = F.log_softmax(shift_logits, dim=-1)
        selected = token_logprobs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
        selected = selected * mask.to(selected.dtype)
        return selected.sum(dim=-1).div(mask.sum(dim=-1).clamp_min(1)).mean()

    def _save(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(output_dir)
        if hasattr(self.processor, "save_pretrained"):
            self.processor.save_pretrained(output_dir)


_GRPO_BASE = GRPOTrainer if GRPOTrainer is not None else object


class DeepSeekVL2TRLGRPOTrainer(_GRPO_BASE):
    """TRL GRPOTrainer adapter for DeepSeek-VL2's official VLM API.

    TRL keeps the GRPO machinery: repeated-prompt sampler, reward grouping,
    old-policy ratio, clipping, optional KL, logging, and checkpoint lifecycle.
    This subclass only replaces the VLM-specific parts that assume a standard
    HF `AutoProcessor(text=..., images=...)` contract.
    """

    def __init__(self, *args, dataset_config: DatasetConfig, **kwargs) -> None:
        if GRPOTrainer is None:
            raise ImportError("DeepSeek-VL2 TRL GRPO requires TRL. Install it with: pip install trl")
        if DeepseekVLV2Processor is None:
            raise ImportError(DEEPSEEK_VL2_INSTALL_HINT)
        self.deepseek_dataset_config = dataset_config
        super().__init__(*args, **kwargs)
        if not isinstance(self.processing_class, DeepseekVLV2Processor):
            raise TypeError(
                "DeepSeek-VL2 TRL GRPO requires DeepseekVLV2Processor; "
                f"got {self.processing_class.__class__.__name__}."
            )
        self.deepseek_dtype = self._infer_model_dtype()

    def _infer_model_dtype(self) -> torch.dtype:
        for param in self.model.parameters():
            if param.is_floating_point():
                return param.dtype
        return torch.float32

    @staticmethod
    def _deepseek_base_model(model):
        if hasattr(model, "get_base_model"):
            return model.get_base_model()
        return model

    @staticmethod
    def _rgb_image(image):
        return image.convert("RGB") if hasattr(image, "convert") else image

    @staticmethod
    def _prompt_messages(example: dict) -> list[dict]:
        messages = []
        for message in example["prompt"]:
            if message.get("role") == "system":
                continue
            content = message.get("content", "")
            if isinstance(content, list):
                text_parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image":
                        text_parts.append("<image>")
                    elif isinstance(part, dict) and part.get("type") == "text":
                        text_parts.append(str(part.get("text", "")))
                content = "\n".join(text_parts)
            messages.append({"role": "<|User|>", "content": str(content)})
        if not messages:
            raise ValueError("DeepSeek-VL2 example did not contain a user prompt.")
        return messages

    @staticmethod
    def _with_assistant(prompt: Sequence[dict], completion: str) -> list[dict]:
        return list(prompt) + [{"role": "<|Assistant|>", "content": completion}]

    def _prepare_prompt_batch(self, inputs, device: torch.device):
        samples = []
        for example in inputs:
            prompt = self._prompt_messages(example)
            image = self._rgb_image(example["image"])
            sample = self.processing_class(
                conversations=self._with_assistant(prompt, ""),
                images=[image],
                force_batchify=False,
                inference_mode=True,
                system_prompt=self.deepseek_dataset_config.system_prompt,
            )
            samples.append(sample)
        return self.processing_class.batchify(samples).to(device, dtype=self.deepseek_dtype)

    def _generate_and_score_completions(self, inputs: list[dict]) -> dict[str, torch.Tensor]:
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"
        prompt_inputs = self._prepare_prompt_batch(inputs, device)

        generation_model = self.accelerator.unwrap_model(self.model)
        deepseek_base = self._deepseek_base_model(generation_model)
        with torch.no_grad():
            inputs_embeds = deepseek_base.prepare_inputs_embeds(**prompt_inputs)
            prompt_completion_ids = generation_model.generate(
                inputs_embeds=inputs_embeds,
                input_ids=prompt_inputs.input_ids,
                images=prompt_inputs.images,
                images_seq_mask=prompt_inputs.images_seq_mask,
                images_spatial_crop=prompt_inputs.images_spatial_crop,
                attention_mask=prompt_inputs.attention_mask,
                generation_config=self.generation_config,
            )

        prompt_length = int(prompt_inputs.input_ids.shape[1])
        prompt_ids = prompt_completion_ids[:, :prompt_length]
        completion_ids = prompt_completion_ids[:, prompt_length:]
        prompt_mask = prompt_inputs.attention_mask

        is_eos = completion_ids == self.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

        completion_ids_list = [
            [token_id.item() for token_id, mask in zip(row, mask_row) if mask]
            for row, mask_row in zip(completion_ids, completion_mask)
        ]
        completion_lengths = completion_mask.sum(1)
        if self.mask_truncated_completions:
            truncated_completions = ~is_eos.any(dim=1)
            completion_mask = completion_mask * (~truncated_completions).unsqueeze(1).int()

        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        completion_image_mask = torch.zeros(
            completion_mask.shape,
            dtype=prompt_inputs.images_seq_mask.dtype,
            device=prompt_inputs.images_seq_mask.device,
        )
        images_seq_mask = torch.cat([prompt_inputs.images_seq_mask, completion_image_mask], dim=1)
        logits_to_keep = completion_ids.size(1)
        batch_size = self.args.per_device_train_batch_size if mode == "train" else self.args.per_device_eval_batch_size

        with torch.no_grad():
            old_per_token_logps, _ = self._get_deepseek_per_token_logps_and_entropies(
                self.model,
                prompt_completion_ids,
                attention_mask,
                logits_to_keep,
                batch_size=batch_size,
                images=prompt_inputs.images,
                images_seq_mask=images_seq_mask,
                images_spatial_crop=prompt_inputs.images_spatial_crop,
            )

            if self.beta != 0.0:
                if self.ref_model is not None:
                    ref_per_token_logps, _ = self._get_deepseek_per_token_logps_and_entropies(
                        self.ref_model,
                        prompt_completion_ids,
                        attention_mask,
                        logits_to_keep,
                        batch_size=batch_size,
                        images=prompt_inputs.images,
                        images_seq_mask=images_seq_mask,
                        images_spatial_crop=prompt_inputs.images_spatial_crop,
                    )
                else:
                    unwrapped_model = self.accelerator.unwrap_model(self.model)
                    if not hasattr(unwrapped_model, "disable_adapter"):
                        raise RuntimeError("KL beta > 0 requires a ref_model or a PEFT model with disable_adapter().")
                    with unwrapped_model.disable_adapter():
                        ref_per_token_logps, _ = self._get_deepseek_per_token_logps_and_entropies(
                            self.model,
                            prompt_completion_ids,
                            attention_mask,
                            logits_to_keep,
                            batch_size=batch_size,
                            images=prompt_inputs.images,
                            images_seq_mask=images_seq_mask,
                            images_spatial_crop=prompt_inputs.images_spatial_crop,
                        )
            else:
                ref_per_token_logps = None

        completions_text = self.processing_class.tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
        rewards_per_func = self._calculate_rewards(inputs, [x["prompt"] for x in inputs], completions_text, completion_ids_list)
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)

        mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
        std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)
        is_std_zero = torch.isclose(std_grouped_rewards, torch.zeros_like(std_grouped_rewards))
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        advantages = rewards - mean_grouped_rewards
        if self.scale_rewards:
            advantages = advantages / (std_grouped_rewards + 1e-4)

        process_slice = slice(
            self.accelerator.process_index * len(inputs),
            (self.accelerator.process_index + 1) * len(inputs),
        )
        all_process_advantages = advantages.clone()
        advantages = advantages[process_slice]

        if mode == "train":
            self.state.num_input_tokens_seen += self.accelerator.gather(attention_mask.sum()).sum().item()
        self._metrics[mode]["num_tokens"] = [self.state.num_input_tokens_seen]
        agg_completion_lengths = self.accelerator.gather(completion_lengths)
        self._metrics[mode]["completions/mean_length"].append(agg_completion_lengths.float().mean().item())
        self._metrics[mode]["completions/min_length"].append(agg_completion_lengths.float().min().item())
        self._metrics[mode]["completions/max_length"].append(agg_completion_lengths.float().max().item())
        agg_terminated_with_eos = self.accelerator.gather(is_eos.any(dim=1))
        term_completion_lengths = agg_completion_lengths[agg_terminated_with_eos]
        clipped_completions_ratio = 1 - len(term_completion_lengths) / len(agg_completion_lengths)
        self._metrics[mode]["completions/clipped_ratio"].append(clipped_completions_ratio)
        if len(term_completion_lengths) == 0:
            term_completion_lengths = torch.zeros(1, device=device)
        self._metrics[mode]["completions/mean_terminated_length"].append(term_completion_lengths.float().mean().item())

        for idx, reward_func_name in enumerate(self.reward_func_names):
            self._metrics[mode][f"rewards/{reward_func_name}/mean"].append(torch.nanmean(rewards_per_func[:, idx]).item())
        self._metrics[mode]["reward"].append(mean_grouped_rewards.mean().item())
        self._metrics[mode]["reward_std"].append(std_grouped_rewards.mean().item())
        self._metrics[mode]["frac_reward_zero_std"].append(is_std_zero.float().mean().item())
        self._logs["prompt"].extend(prompt_inputs.sft_format)
        self._logs["completion"].extend(completions_text)
        for idx, name in enumerate(self.reward_func_names):
            self._logs["rewards"][name].extend(rewards_per_func[:, idx].tolist())
        self._logs["advantages"].extend(all_process_advantages.tolist())

        output = {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "advantages": advantages,
            "old_per_token_logps": old_per_token_logps,
            "images": prompt_inputs.images,
            "images_seq_mask": images_seq_mask,
            "images_spatial_crop": prompt_inputs.images_spatial_crop,
        }
        if ref_per_token_logps is not None:
            output["ref_per_token_logps"] = ref_per_token_logps
        return output

    def _get_deepseek_per_token_logps_and_entropies(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size=None,
        compute_entropy=False,
        images=None,
        images_seq_mask=None,
        images_spatial_crop=None,
    ):
        batch_size = batch_size or input_ids.size(0)
        all_logps = []
        all_entropies = []
        temperature = self.temperature or 1.0
        for start in range(0, input_ids.size(0), batch_size):
            end = start + batch_size
            outputs = model(
                input_ids=input_ids[start:end],
                attention_mask=attention_mask[start:end],
                images=images[start:end] if images is not None else None,
                images_seq_mask=images_seq_mask[start:end] if images_seq_mask is not None else None,
                images_spatial_crop=images_spatial_crop[start:end] if images_spatial_crop is not None else None,
                use_cache=False,
                return_dict=True,
            )
            logits = outputs.logits[:, :-1, :]
            logits = logits[:, -logits_to_keep:, :] / temperature
            completion_ids = input_ids[start:end, -logits_to_keep:]
            logps = F.log_softmax(logits, dim=-1).gather(-1, completion_ids.unsqueeze(-1)).squeeze(-1)
            all_logps.append(logps)
            if compute_entropy:
                log_probs = F.log_softmax(logits, dim=-1)
                probs = log_probs.exp()
                all_entropies.append(-(probs * log_probs).sum(dim=-1))
        logps = torch.cat(all_logps, dim=0)
        entropies = torch.cat(all_entropies, dim=0) if compute_entropy else None
        return logps, entropies

    def _compute_loss(self, model, inputs):
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)

        per_token_logps, entropies = self._get_deepseek_per_token_logps_and_entropies(
            model,
            input_ids,
            attention_mask,
            logits_to_keep,
            batch_size=self.args.per_device_train_batch_size,
            compute_entropy=True,
            images=inputs.get("images"),
            images_seq_mask=inputs.get("images_seq_mask"),
            images_spatial_crop=inputs.get("images_spatial_crop"),
        )

        entropy_mask = None
        if self.top_entropy_quantile < 1.0:
            valid_entropies = entropies[completion_mask.bool()]
            if valid_entropies.numel() > 0:
                threshold = torch.quantile(valid_entropies.float(), 1 - self.top_entropy_quantile)
                entropy_mask = entropies >= threshold

        if self.beta != 0.0:
            ref_per_token_logps = inputs["ref_per_token_logps"]
            per_token_kl = torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1

        advantages = inputs["advantages"]
        old_per_token_logps = inputs.get("old_per_token_logps")
        old_per_token_logps = per_token_logps.detach() if old_per_token_logps is None else old_per_token_logps
        log_ratio = per_token_logps - old_per_token_logps
        if self.importance_sampling_level == "token":
            log_importance_weights = log_ratio
        elif self.importance_sampling_level == "sequence":
            log_importance_weights = (log_ratio * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)
            log_importance_weights = log_importance_weights.unsqueeze(-1)
        else:
            raise ValueError(f"Unknown importance sampling level: {self.importance_sampling_level}")

        coef_1 = torch.exp(log_importance_weights)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
        if self.args.delta is not None:
            coef_1 = torch.clamp(coef_1, max=self.args.delta)
        per_token_loss1 = coef_1 * advantages.unsqueeze(1)
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
        if entropy_mask is not None:
            per_token_loss = per_token_loss * entropy_mask
        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl

        if self.loss_type == "grpo":
            loss = ((per_token_loss * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)).mean()
        elif self.loss_type == "bnpo":
            loss = (per_token_loss * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
        elif self.loss_type == "dr_grpo":
            loss = (per_token_loss * completion_mask).sum() / (per_token_loss.size(0) * self.max_completion_length)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        mode = "train" if self.model.training else "eval"
        completion_token_count = completion_mask.sum().clamp(min=1.0)

        def masked_batch_mean(tensor):
            if tensor.shape[1] == 1:
                return tensor.mean()
            return (tensor * completion_mask).sum() / completion_token_count

        if self.beta != 0.0:
            mean_kl = masked_batch_mean(per_token_kl)
            self._metrics[mode]["kl"].append(self.accelerator.gather(mean_kl).nanmean().item())
        mean_entropy = masked_batch_mean(entropies)
        self._metrics[mode]["entropy"].append(self.accelerator.gather(mean_entropy).nanmean().item())

        is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages.unsqueeze(1) < 0)
        is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (advantages.unsqueeze(1) > 0)
        is_region_clipped = is_low_clipped | is_high_clipped
        self._metrics[mode]["clip_ratio/low_mean"].append(self.accelerator.gather(masked_batch_mean(is_low_clipped.float())).nanmean().item())
        self._metrics[mode]["clip_ratio/high_mean"].append(self.accelerator.gather(masked_batch_mean(is_high_clipped.float())).nanmean().item())
        self._metrics[mode]["clip_ratio/region_mean"].append(self.accelerator.gather(masked_batch_mean(is_region_clipped.float())).nanmean().item())
        return loss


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
        loader = VLMLoader(self.model_config, self.use_cuda)
        model, processor = loader.load()

        train_ds, _test_ds = MultimodalDatasetBuilder(
            self.dataset_config,
            processor,
            prompt_style=self.model_config.prompt_style(),
        ).build()
        rewards = RewardFunctions()

        if self.model_config.custom_grpo_supported():
            if GRPOConfig is None or GRPOTrainer is None:
                raise ImportError("DeepSeek-VL2 GRPO now uses TRL. Install it with: pip install trl")
            grpo_args = self._build_grpo_config(loader.dtype)
            trainer = DeepSeekVL2TRLGRPOTrainer(
                model=model,
                processing_class=processor,
                reward_funcs=rewards.as_list(),
                args=grpo_args,
                train_dataset=train_ds,
                dataset_config=self.dataset_config,
            )
            trainer.train()
            return

        if not self.model_config.trl_grpo_supported():
            raise ValueError(
                f"Backend '{self.model_config.backend}' is not compatible with the stock "
                "TRL GRPOTrainer path and does not provide a custom path."
            )
        if GRPOConfig is None or GRPOTrainer is None:
            raise ImportError("Qwen/TRL GRPO backends require TRL. Install it with: pip install trl")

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

    def _build_grpo_config(self, dtype: torch.dtype):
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

        config_kwargs = {
            "output_dir": tc.output_dir,
            "learning_rate": tc.learning_rate,
            "per_device_train_batch_size": tc.per_device_train_batch_size,
            "gradient_accumulation_steps": tc.gradient_accumulation_steps,
            "num_train_epochs": tc.num_train_epochs,
            "max_steps": tc.max_steps,
            "max_completion_length": tc.max_completion_length,
            "num_generations": tc.num_generations,
            "steps_per_generation": tc.num_generations,
            "temperature": tc.generation_temperature,
            "top_p": tc.generation_top_p,
            "repetition_penalty": tc.generation_repetition_penalty,
            "epsilon": tc.clip_epsilon,
            "beta": tc.kl_beta,
            "logging_steps": tc.logging_steps,
            "save_strategy": "steps",
            "save_steps": tc.save_steps,
            "max_grad_norm": tc.max_grad_norm,
            # Precision: bf16 on Ampere+, fp16 on Turing, fp32 on CPU.
            "bf16": dtype == torch.bfloat16,
            "fp16": dtype == torch.float16,
            "use_cpu": not self.use_cuda,
            # Critical for VLM rewards: keep the `solution` column accessible.
            "remove_unused_columns": False,
            # Windows: keep data loading single-process and avoid pinned-memory
            # helper threads/processes that triggered WinError 6 in this env.
            "dataloader_num_workers": tc.dataloader_num_workers,
            "dataloader_pin_memory": tc.dataloader_pin_memory,
            "report_to": tc.report_to,
            "project": tc.project_name,
            "run_name": tc.build_run_name(),
            "push_to_hub": False,
            **vllm_kwargs,
        }
        import inspect

        supported_args = set(inspect.signature(GRPOConfig.__init__).parameters)
        filtered_kwargs = {key: value for key, value in config_kwargs.items() if key in supported_args}
        dropped_kwargs = sorted(set(config_kwargs) - set(filtered_kwargs))
        if dropped_kwargs:
            logger.debug("GRPOConfig does not support these kwargs in this TRL version: %s", dropped_kwargs)
        return GRPOConfig(**filtered_kwargs)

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
    if value := os.environ.get("GRPO_PER_DEVICE_TRAIN_BATCH_SIZE"):
        training_config.per_device_train_batch_size = int(value)
    if value := os.environ.get("GRPO_GRADIENT_ACCUMULATION_STEPS"):
        training_config.gradient_accumulation_steps = int(value)
    if value := os.environ.get("GRPO_MAX_STEPS"):
        training_config.max_steps = int(value)
    if value := os.environ.get("GRPO_MAX_COMPLETION_LENGTH"):
        training_config.max_completion_length = int(value)
    if value := os.environ.get("GRPO_NUM_GENERATIONS"):
        training_config.num_generations = int(value)
    if value := os.environ.get("GRPO_GENERATION_TEMPERATURE"):
        training_config.generation_temperature = float(value)
    if value := os.environ.get("GRPO_GENERATION_TOP_P"):
        training_config.generation_top_p = float(value)
    if value := os.environ.get("GRPO_GENERATION_REPETITION_PENALTY"):
        training_config.generation_repetition_penalty = float(value)
    if value := os.environ.get("GRPO_CLIP_EPSILON"):
        training_config.clip_epsilon = float(value)
    if value := os.environ.get("GRPO_KL_BETA"):
        training_config.kl_beta = float(value)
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
