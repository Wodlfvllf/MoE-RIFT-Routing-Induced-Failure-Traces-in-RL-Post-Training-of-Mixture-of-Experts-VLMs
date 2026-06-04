"""GRPO fine-tuning pipeline for Kimi-VL-A3B MoE VLM.

Use this script from the dedicated `kimi-vl` environment that follows the Kimi
model-card stack (Python 3.10, Transformers 4.48.2). The Qwen2.5-VL script is
kept separately in `grpo_training.py`.
"""

# ---------------------------------------------------------------------------
# Windows import-order workarounds - must run BEFORE torch / trl are imported.
# ---------------------------------------------------------------------------
import os
import sys
import math
from pathlib import Path
from xml.parsers.expat import model

# We do not use 4-bit/8-bit quantization here. If bitsandbytes is installed in a
# broken Windows state, block import-time CUDA DLL probing.
sys.modules["bitsandbytes"] = None  # type: ignore[assignment]

# Expose both local GPUs for single-process model parallelism. Do not use
# DataParallel for Kimi-VL: its packed image tensors need example-level routing.
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("GRPO_CUDA_VISIBLE_DEVICES", "0,1")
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
import datetime
import logging
import re
from dataclasses import dataclass
from types import MethodType
from typing import Callable, List, Optional, Sequence

import torch

WindowsCompat.patch_path_read_text_utf8()
try:
    from trl import GRPOConfig, GRPOTrainer
finally:
    WindowsCompat.restore_path_read_text()

from datasets import Dataset, load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

try:
    from math_verify import LatexExtractionConfig, parse as mv_parse, verify as mv_verify
    from latex2sympy2_extended import NormalizationConfig

    _MATH_VERIFY_AVAILABLE = True
except ImportError:
    _MATH_VERIFY_AVAILABLE = False

# math_verify can spawn noisy helper processes on native Windows. Keep it off by
# default here; use WSL/Linux for exact math verification or force with env var.
_USE_MATH_VERIFY = _MATH_VERIFY_AVAILABLE and (
    os.name != "nt" or os.environ.get("GRPO_USE_MATH_VERIFY", "0") == "1"
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("gradio_client").setLevel(logging.WARNING)


@dataclass
class ModelConfig:
    model_name: str = "moonshotai/Kimi-VL-A3B-Instruct"
    trust_remote_code: bool = True
    # Split whole model modules across visible GPUs. "balanced" is preferred
    # over "auto" here because the model fits on one 48GB GPU, so "auto" may
    # otherwise keep most modules on cuda:0 instead of model-parallelizing.
    device_map: str = "balanced"

    # Core experiment knobs. Keep these in code so each run is explicit:
    # "lora" trains adapters only; "full" trains the loaded model weights.
    finetune_mode: str = "lora"

    lora_r: int = 8
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj")
    lora_bias: str = "none"

    # Stable baseline: keep MoE routers/gates frozen. Set this to True for
    # collapse-induction ablations.
    train_router: bool = False
    moe_topk_method: str = "greedy"


@dataclass
class DatasetConfig:
    dataset_name: str = "lmms-lab/multimodal-open-r1-8k-verified"
    train_split: str = "train[:5%]"
    test_size: float = 0.2
    seed: int = 42
    columns_to_drop: Sequence[str] = ("problem", "original_question", "original_answer")
    max_image_side: int = 768
    max_image_pixels: int = 768 * 768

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
    output_dir: str = "./trl_grpo_kimi_vl_outputs"
    learning_rate: float = 1e-5
    # TRL requires the rollout generation batch to be divisible by
    # num_generations. Gradient accumulation lets one-GPU Kimi runs generate a
    # valid group while keeping per-step memory at batch 1.
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 1
    num_train_epochs: float = 1.0
    max_steps: int = -1
    max_completion_length: int = 512
    # Rollouts per prompt. Must divide the generation batch size.
    num_generations: int = 4
    logging_steps: int = 1
    save_steps: int = 50
    max_grad_norm: float = 1.0
    # Keep default off because the Kimi model-card env pins huggingface-hub
    # older than current trackio expects. Use tensorboard/trackio only after
    # checking dependency compatibility.
    report_to: str = "none"
    project_name: str = "GRPO-MoE-VLM-Router-Shift"
    run_name_prefix: str = "kimi-vl-a3b-open-r1-grpo"

    use_vllm: bool = False
    vllm_mode: str = "colocate"
    vllm_gpu_memory_utilization: float = 0.4
    vllm_max_model_length: int = 4096
    vllm_tensor_parallel_size: int = 1
    vllm_server_host: str = "0.0.0.0"
    vllm_server_port: int = 8000

    dataloader_num_workers: int = 0
    dataloader_pin_memory: bool = False

    @property
    def world_size(self) -> int:
        return int(os.environ.get("WORLD_SIZE", "1"))

    @property
    def global_train_batch_size(self) -> int:
        return self.per_device_train_batch_size * self.world_size

    @property
    def effective_batch_size(self) -> int:
        return self.global_train_batch_size * self.gradient_accumulation_steps

    def validate(self) -> None:
        if self.effective_batch_size % self.num_generations == 0:
            return
        valid = [
            value
            for value in range(2, self.effective_batch_size + 1)
            if self.effective_batch_size % value == 0
        ]
        raise ValueError(
            "TRL GRPO requires per_device_train_batch_size * world_size * gradient_accumulation_steps "
            "to be divisible by num_generations. Current values: "
            f"{self.per_device_train_batch_size} * {self.world_size} * {self.gradient_accumulation_steps} "
            f"= {self.effective_batch_size}, num_generations={self.num_generations}. "
            f"Valid num_generations values: {valid}."
        )

    def build_run_name(self) -> str:
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        return f"{self.run_name_prefix}-{timestamp}"


import copy
import inspect
import os
import re
import textwrap
import warnings
from collections import defaultdict, deque
from collections.abc import Sequence, Sized
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional, Union

import datasets
import torch
import torch.utils.data
import transformers
from accelerate.utils import broadcast_object_list, gather, gather_object, is_peft_model, set_seed
from datasets import Dataset, IterableDataset
from packaging import version
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.utils.data import DataLoader, Sampler
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoProcessor,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    Trainer,
    TrainerCallback,
    is_wandb_available,
)
from transformers.trainer_utils import seed_worker
from transformers.utils import is_datasets_available, is_flash_attn_2_available, is_peft_available, is_rich_available

from trl.data_utils import apply_chat_template, is_conversational, maybe_apply_chat_template
from trl.extras.profiling import profiling_context, profiling_decorator
from trl.extras.vllm_client import VLLMClient
from trl.import_utils import is_liger_kernel_available, is_vllm_available
from trl.models import prepare_deepspeed, prepare_fsdp, unwrap_model_for_generation
from trl.models.utils import _ForwardRedirection
from trl.trainer.callbacks import SyncRefModelCallback
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.utils import (
    disable_dropout_in_model,
    entropy_from_logits,
    generate_model_card,
    get_comet_experiment_url,
    pad,
    print_prompt_completions_sample,
    selective_log_softmax,
)


if is_peft_available():
    from peft import PeftConfig, get_peft_model

if is_liger_kernel_available():
    from liger_kernel.chunked_loss import LigerFusedLinearGRPOLoss

if is_vllm_available():
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import GuidedDecodingParams

if is_wandb_available():
    import wandb

# What we call a reward function is a callable that takes a list of prompts and completions and returns a list of
# rewards. When it's a string, it's a model ID, so it's loaded as a pretrained model.
RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]

# torch.nanstd doesn't exist, so we define it here
def nanstd(tensor: torch.Tensor) -> torch.Tensor:
    """
    Compute the standard deviation of a tensor, ignoring NaNs. This function only supports 1D tensors.

    Args:
        tensor (`torch.Tensor`):
            Input tensor of shape `(N,)`.

    Returns:
        `torch.Tensor`:
            Standard deviation of the tensor, ignoring NaNs.
    """
    variance = torch.nanmean((tensor - torch.nanmean(tensor, keepdim=True)) ** 2)  # Compute variance ignoring NaNs
    count = torch.sum(~torch.isnan(tensor))  # Count of non-NaN values
    variance *= count / (count - 1)  # Bessel's correction
    return torch.sqrt(variance)


def split_tensor_dict(
    tensor_dict: dict[str, Optional[torch.Tensor]], num_chunks: int
) -> list[dict[str, Optional[torch.Tensor]]]:
    """
    Splits a dictionary of tensors along the first dimension into `num_chunks` equal parts.

    Example:
    ```python
    >>> x = torch.arange(12).reshape(6, 2)
    >>> y = torch.arange(6).reshape(6, 1)
    >>> tensor_dict = {"x": x, "y": y}
    >>> split_tensor_dict(tensor_dict, 3)
    [
        {"x": tensor([[0, 1], [2, 3]]), "y": tensor([[0], [1]])},
        {"x": tensor([[4, 5], [6, 7]]), "y": tensor([[2], [3]])},
        {"x": tensor([[ 8,  9], [10, 11]]), "y": tensor([[4], [5]])}
    ]
    ```
    """
    first_tensor = next(tensor for tensor in tensor_dict.values() if tensor is not None)
    chunk_size = first_tensor.shape[0] // num_chunks
    return [
        {
            key: tensor[i * chunk_size : (i + 1) * chunk_size] if tensor is not None else None
            for key, tensor in tensor_dict.items()
        }
        for i in range(num_chunks)
    ]


def shuffle_sequence_dict(seq_dict: dict[str, Optional[Sequence]]) -> dict[str, Optional[Sequence]]:
    """
    Shuffles all sequence-like values in a dictionary along the first dimension in unison.

    Example:
    ```python
    >>> x = torch.arange(6).reshape(3, 2)
    >>> y = ["a", "b", "c"]
    >>> seq_dict = {"x": x, "y": y}
    >>> shuffle_sequence_dict(seq_dict)
    {'x': tensor([[2, 3],
                  [0, 1],
                  [4, 5]]),
     'y': ['b', 'a', 'c']}
    ```
    """
    # Determine batch size from the first non-None sequence
    batch_size = len(next(v for v in seq_dict.values() if v is not None))
    permutation = torch.randperm(batch_size)

    def permute(v: Optional[Sequence]) -> Optional[Sequence]:
        if v is None:
            return None
        if isinstance(v, torch.Tensor):
            return v[permutation]
        return [v[i] for i in permutation]

    return {key: permute(val) for key, val in seq_dict.items()}


def nanmin(tensor: torch.Tensor) -> torch.Tensor:
    """
    Compute the minimum value of a tensor, ignoring NaNs. This function only supports 1D tensors.

    Args:
        tensor (`torch.Tensor`): Input tensor of shape `(N,)`.

    Returns:
        `torch.Tensor`: Minimum value of the tensor, ignoring NaNs. Returns NaN if all values are NaN.
    """
    if torch.isnan(tensor).all():
        return torch.tensor(float("nan"), dtype=tensor.dtype, device=tensor.device)
    return torch.min(tensor[~torch.isnan(tensor)])


def nanmax(tensor: torch.Tensor) -> torch.Tensor:
    """
    Compute the maximum value of a tensor, ignoring NaNs. This function only supports 1D tensors.

    Args:
        tensor (`torch.Tensor`): Input tensor of shape `(N,)`.

    Returns:
        `torch.Tensor`: Maximum value of the tensor, ignoring NaNs. Returns NaN if all values are NaN.
    """
    if torch.isnan(tensor).all():
        return torch.tensor(float("nan"), dtype=tensor.dtype, device=tensor.device)
    return torch.max(tensor[~torch.isnan(tensor)])


def identity(x):
    """Do we really need docs for this?"""
    return x


def split_pixel_values_by_grid(batch: dict[str, torch.Tensor]) -> dict[str, Union[torch.Tensor, list[torch.Tensor]]]:
    """
    Splits `batch["pixel_values"]` into a list of tensors based on the product of each row in
    `batch["image_grid_thw"]`, while keeping other entries unchanged.
    """
    if "image_grid_thw" not in batch or "pixel_values" not in batch:
        return batch

    lengths = batch["image_grid_thw"].prod(dim=1).tolist()  # [batch_size]
    pixel_values = batch["pixel_values"]  # [total, feature_dim]

    if sum(lengths) != pixel_values.size(0):
        raise ValueError(f"Mismatch: sum(lengths) = {sum(lengths)} != pixel_values.size(0) = {pixel_values.size(0)}")

    split_values = list(torch.split(batch["pixel_values"], lengths, dim=0))
    return {**batch, "pixel_values": split_values}


def unsplit_pixel_values_by_grid(batch: dict[str, Union[torch.Tensor, list[torch.Tensor]]]) -> dict[str, torch.Tensor]:
    """
    Opposite of `split_pixel_values_by_grid`. Merges a list of tensors in `batch["pixel_values"]`
    back into a single tensor along the first dimension.
    """
    pixel_values = batch.get("pixel_values")

    if isinstance(pixel_values, list):
        merged = torch.cat(pixel_values, dim=0)
        return {**batch, "pixel_values": merged}
    else:
        return batch


def get_high_entropy_mask(entropies: torch.Tensor, mask: torch.Tensor, threshold: float) -> torch.Tensor:
    """
    Returns a binary mask identifying tokens whose entropy exceeds a given quantile threshold.

    Args:
        entropies (`torch.Tensor`):
            Tensor of shape (batch_size, seq_len) with per-token entropy values.
        mask (`torch.Tensor`):
            Binary mask of the same shape as `entropies`, where `1` indicates valid tokens and `0` padding.
        threshold (`float`):
            Quantile threshold between `0.0` and `1.0` to select high-entropy tokens.

    Returns:
        `torch.Tensor`:
            Boolean mask of shape (batch_size, seq_len), where `True` indicates tokens with entropy >= threshold and
            `False` otherwise.
    """
    non_pad_entropies = entropies[mask.bool()].float()
    if non_pad_entropies.numel() == 0:
        return torch.zeros_like(entropies, dtype=torch.bool)
    entropy_threshold = torch.quantile(non_pad_entropies, threshold)
    masked_entropies = entropies * mask.float()
    entropy_mask = masked_entropies >= entropy_threshold
    return entropy_mask & mask.bool()  # ensure padding tokens are always masked out


def truncate_with_protected_tokens(
    ids: torch.Tensor, mask: torch.Tensor, target_length: int, protected_tokens: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Truncate tensors to target length while preserving protected tokens.

    Args:
        ids (`torch.Tensor`):
            Input tensor of token IDs, shape (batch_size, sequence_length).
        mask (`torch.Tensor`):
            Input tensor of attention masks, shape (batch_size, sequence_length).
        target_length (`int`):
            Desired length of the output sequences.
        protected_tokens (`list[int]`):
            List of token IDs that should be preserved in the output.
    """
    protected_set = set(protected_tokens)

    def process_sequence(ids, mask):
        # Create boolean masks
        is_protected = torch.tensor([x.item() in protected_set for x in ids])
        is_non_protected = ~is_protected

        # Count tokens
        num_protected = is_protected.sum().item()
        num_non_protected_needed = target_length - num_protected

        if num_non_protected_needed < 0:
            raise ValueError(
                f"target_length ({target_length}) is too small for the protected tokens ({num_protected} tokens). "
                f"Please increase target length to at least {num_protected} or disable truncation."
            )

        # Select which non-protected tokens to keep (rightmost ones)
        non_protected_indices = torch.where(is_non_protected)[0]
        keep_non_protected = torch.zeros_like(is_non_protected)
        if num_non_protected_needed > 0:
            keep_indices = non_protected_indices[-num_non_protected_needed:]
            keep_non_protected[keep_indices] = True

        # Final mask: protected OR selected non-protected
        keep_mask = is_protected | keep_non_protected

        return ids[keep_mask], mask[keep_mask]

    # Process each sequence in the batch
    truncated_seq = []
    truncated_mask = []

    for i in range(ids.shape[0]):
        new_ids, new_mask = process_sequence(ids[i], mask[i])
        truncated_seq.append(new_ids)
        truncated_mask.append(new_mask)

    return torch.stack(truncated_seq), torch.stack(truncated_mask)

class RepeatSampler(Sampler):
    """
    Sampler that repeats the indices of a dataset in a structured manner.

    Args:
        data_source (`Sized`):
            Dataset to sample from.
        mini_repeat_count (`int`):
            Number of times to repeat each index per batch.
        batch_size (`int`, *optional*, defaults to `1`):
            Number of unique indices per batch.
        repeat_count (`int`, *optional*, defaults to `1`):
            Number of times to repeat the full sampling process.
        shuffle (`bool`, *optional*, defaults to `True`):
            Whether to shuffle the dataset.
        seed (`int` or `None`, *optional*, defaults to `None`):
            Random seed for reproducibility (only affects this sampler).

    Example:
    ```python
    >>> sampler = RepeatSampler(
    ...     ["a", "b", "c", "d", "e", "f", "g"], mini_repeat_count=2, batch_size=3, repeat_count=4
    ... )
    >>> list(sampler)
    [4, 4, 3, 3, 0, 0,
     4, 4, 3, 3, 0, 0,
     4, 4, 3, 3, 0, 0,
     4, 4, 3, 3, 0, 0,
     1, 1, 2, 2, 6, 6,
     1, 1, 2, 2, 6, 6,
     1, 1, 2, 2, 6, 6,
     1, 1, 2, 2, 6, 6]
    ```

    ```txt
    mini_repeat_count = 3
          -   -   -
         [0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,      |
          4,  4,  4,  5,  5,  5,  6,  6,  6,  7,  7,  7,      |
          8,  8,  8,  9,  9,  9, 10, 10, 10, 11, 11, 11,      |
                                                                repeat_count = 2
          0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,      |
          4,  4,  4,  5,  5,  5,  6,  6,  6,  7,  7,  7,      |
          8,  8,  8,  9,  9,  9, 10, 10, 10, 11, 11, 11, ...] |
          ---------   ---------   ---------   ---------
           ---------   ---------   ---------   ---------
            ---------   ---------   ---------   ---------
                         batch_size = 12
    ```
    """

    def __init__(
        self,
        data_source: Sized,
        mini_repeat_count: int,
        batch_size: int = 1,
        repeat_count: int = 1,
        shuffle: bool = True,
        seed: Optional[int] = None,
    ):
        self.data_source = data_source
        self.mini_repeat_count = mini_repeat_count
        self.batch_size = batch_size
        self.repeat_count = repeat_count
        self.num_samples = len(data_source)
        self.shuffle = shuffle
        self.seed = seed

        if shuffle:
            self.generator = torch.Generator()  # Create a local random generator
            if seed is not None:
                self.generator.manual_seed(seed)

    def __iter__(self):
        if self.shuffle:
            # E.g., [2, 4, 3, 1, 0, 6, 5] (num_samples = 7)
            indexes = torch.randperm(self.num_samples, generator=self.generator).tolist()
        else:
            indexes = list(range(self.num_samples))

        #    [2, 4, 3, 1, 0, 6, 5]
        # -> [[2, 4, 3], [1, 0, 6], [5]]  (batch_size = 3)
        indexes = [indexes[i : i + self.batch_size] for i in range(0, len(indexes), self.batch_size)]

        #    [[2, 4, 3], [1, 0, 6], [5]]
        # -> [[2, 4, 3], [1, 0, 6]]
        indexes = [chunk for chunk in indexes if len(chunk) == self.batch_size]

        for chunk in indexes:
            for _ in range(self.repeat_count):
                for index in chunk:
                    for _ in range(self.mini_repeat_count):
                        yield index

    def __len__(self) -> int:
        return (self.num_samples // self.batch_size) * self.batch_size * self.mini_repeat_count * self.repeat_count


class KimiVLLoader:
    def __init__(self, config: ModelConfig, use_cuda: bool) -> None:
        self.config = config
        self.use_cuda = use_cuda
        self.dtype = self._pick_dtype(use_cuda)

    @staticmethod
    def _pick_dtype(use_cuda: bool) -> torch.dtype:
        if not use_cuda:
            return torch.float32
        major, _minor = torch.cuda.get_device_capability(0)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16

    def load(self):
        device_map = self.config.device_map
        logger.info(
            "Loading Kimi VLM %s (dtype=%s, device_map=%s)",
            self.config.model_name,
            self.dtype,
            device_map,
        )
        model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            torch_dtype=self.dtype,
            device_map=device_map,
            trust_remote_code=self.config.trust_remote_code,
        )
        self._log_device_map(model)
        self._set_moe_topk_method(model)

        processor = AutoProcessor.from_pretrained(
            self.config.model_name,
            trust_remote_code=self.config.trust_remote_code,
        )
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is not None:
            tokenizer.padding_side = "left"
            if tokenizer.pad_token is None and tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
            # TRL 0.15 treats `processing_class` like a tokenizer and reads
            # these ids directly from it. KimiVLProcessor stores them on the
            # nested tokenizer instead, so mirror them here.
            for attr in (
                "pad_token_id",
                "eos_token_id",
                "bos_token_id",
                "pad_token",
                "eos_token",
                "bos_token",
                "padding_side",
            ):
                if hasattr(tokenizer, attr):
                    setattr(processor, attr, getattr(tokenizer, attr))

        model = self._configure_finetuning(model)
        self._mark_model_parallel(model)
        self._configure_moe_router(model)
        return model, processor

    def _log_device_map(self, model) -> None:
        device_map = getattr(model, "hf_device_map", None)
        if not device_map:
            return
        counts = {}
        for device in device_map.values():
            key = str(device)
            counts[key] = counts.get(key, 0) + 1
        logger.info("Model-parallel device map module counts: %s", counts)

    def _mark_model_parallel(self, model) -> None:
        device_map = getattr(model, "hf_device_map", None)
        if device_map is None and hasattr(model, "base_model"):
            device_map = getattr(model.base_model, "hf_device_map", None)
        if device_map is None:
            return

        setattr(model, "hf_device_map", device_map)
        cuda_devices = set()
        for device in device_map.values():
            if isinstance(device, int):
                cuda_devices.add(device)
            elif isinstance(device, str):
                if device.startswith("cuda:"):
                    cuda_devices.add(int(device.split(":", 1)[1]))
                elif device.isdigit():
                    cuda_devices.add(int(device))
        if len(cuda_devices) > 1:
            model.is_parallelizable = True
            model.model_parallel = True
            logger.info("Marked model as model-parallel across CUDA devices: %s", sorted(cuda_devices))

    def _configure_finetuning(self, model):
        mode = self.config.finetune_mode.strip().lower()
        if mode == "lora":
            return self._apply_lora(model)
        if mode == "full":
            self._enable_full_finetuning(model)
            return model
        raise ValueError('ModelConfig.finetune_mode must be "lora" or "full".')

    def _set_moe_topk_method(self, model) -> None:
        moe_gate_count = 0
        for _name, module in model.named_modules():
            if module.__class__.__name__ != "MoEGate":
                continue
            module.topk_method = self.config.moe_topk_method
            module.config.topk_method = self.config.moe_topk_method
            moe_gate_count += 1
        if moe_gate_count == 0:
            logger.warning("No MoEGate modules found while setting MoE top-k method.")
            return
        logger.info(
            "Set %d MoEGate modules to topk_method=%s",
            moe_gate_count,
            self.config.moe_topk_method,
        )

    def _apply_lora(self, model):
        lora_config = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            target_modules=list(self.config.lora_target_modules),
            lora_dropout=self.config.lora_dropout,
            bias=self.config.lora_bias,
            task_type=TaskType.CAUSAL_LM,
        )
        logger.info(
            "Applying LoRA (r=%d, alpha=%d, targets=%s)",
            self.config.lora_r,
            self.config.lora_alpha,
            list(self.config.lora_target_modules),
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        return model

    def _enable_full_finetuning(self, model) -> None:
        for param in model.parameters():
            param.requires_grad = True
        trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
        total_params = sum(param.numel() for param in model.parameters())
        logger.info(
            "Full fine-tuning enabled before router override: %d/%d parameters trainable",
            trainable_params,
            total_params,
        )

    def _configure_moe_router(self, model) -> None:
        if hasattr(model.config, "output_router_logits"):
            model.config.output_router_logits = True

        router_params = []
        for module_name, module in model.named_modules():
            if module.__class__.__name__ != "MoEGate":
                continue
            for param_name, param in module.named_parameters(recurse=False):
                router_params.append((f"{module_name}.{param_name}", param))
        if not router_params:
            logger.warning("No MoEGate router parameters found in Kimi model.")
            return

        for _name, param in router_params:
            param.requires_grad = self.config.train_router
        logger.info(
            "MoEGate router parameters: %d tensors, train_router=%s",
            len(router_params),
            self.config.train_router,
        )


class MultimodalDatasetBuilder:
    def __init__(self, config: DatasetConfig) -> None:
        self.config = config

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
            len(train_ds),
            len(test_ds),
            train_ds.column_names,
        )
        return train_ds, test_ds

    def _make_conversation(self, example: dict) -> dict:
        problem_text = str(example.get("problem", ""))
        conversation = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.config.system_prompt}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": problem_text},
                ],
            },
        ]
        return {"prompt": conversation, "image": self._prepare_image(example["image"])}

    def _prepare_image(self, image):
        if image is None:
            return image
        if hasattr(image, "convert"):
            image = image.convert("RGB")
        if not hasattr(image, "size"):
            return image

        width, height = image.size
        scale = 1.0
        if self.config.max_image_side > 0:
            scale = min(scale, self.config.max_image_side / max(width, height))
        if self.config.max_image_pixels > 0 and width * height > self.config.max_image_pixels:
            scale = min(scale, math.sqrt(self.config.max_image_pixels / (width * height)))
        if scale >= 1.0:
            return image

        target_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        resized = image.copy()
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        resized.thumbnail(target_size, resampling)
        return resized


class RewardFunctions:
    FORMAT_PATTERN = r"<think>\s*(.+?)\s*</think>\s*<answer>\s*(.+?)\s*</answer>"
    PARTIAL_ANSWER_PATTERN = r"<answer>\s*(.+?)\s*</answer>"

    def __init__(self) -> None:
        self._format_re = re.compile(self.FORMAT_PATTERN, flags=re.DOTALL)
        self._partial_re = re.compile(self.PARTIAL_ANSWER_PATTERN, flags=re.DOTALL)

    def as_list(self) -> List[Callable]:
        return [self.format_reward, self.accuracy_reward]

    @staticmethod
    def _completion_text(completion) -> str:
        if isinstance(completion, str):
            return completion
        if isinstance(completion, list) and completion:
            last = completion[-1]
            if isinstance(last, dict):
                content = last.get("content", "")
                if isinstance(content, list):
                    return "".join(
                        part.get("text", "")
                        for part in content
                        if isinstance(part, dict)
                    )
                return content if isinstance(content, str) else str(content)
        return str(completion)

    def format_reward(self, completions, **_) -> List[float]:
        scores: List[float] = []
        for completion in completions:
            text = self._completion_text(completion)
            if self._format_re.search(text):
                scores.append(1.0)
            elif self._partial_re.search(text):
                scores.append(0.25)
            else:
                scores.append(0.0)
        return scores

    def accuracy_reward(self, completions, solution, **_) -> List[Optional[float]]:
        return [
            self._score_one(self._completion_text(completion), sol)
            for completion, sol in zip(completions, solution)
        ]

    def _score_one(self, completion: str, sol: str) -> Optional[float]:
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
                    if pred_parsed and bool(mv_verify(gold_parsed, pred_parsed)):
                        return 1.0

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

class KimiGRPOTrainer(GRPOTrainer):
    def __init__(
        self,
        model,
        processing_class,
        reward_funcs,
        args: GRPOConfig,
        train_dataset: Optional[Dataset] = None,
        **kwargs
    ):
        super().__init__(
            model=model,
            processing_class=processing_class,
            reward_funcs=reward_funcs,
            args=args,
            train_dataset=train_dataset,
            **kwargs
        )

    @profiling_decorator
    def _get_per_token_logps_and_entropies(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size=None,
        compute_entropy=False,
        pixel_values=None,
        image_grid_thw=None,
        pixel_attention_mask=None,
        image_sizes=None,
    ) -> dict[str, Optional[torch.Tensor]]:
        """Compute log-probs and (optionally) entropies for each token."""
        batch_size = batch_size or input_ids.size(0)  # Chunk inputs into smaller batches to reduce memory peak
        all_logps = []
        all_entropies = []
        for start in range(0, input_ids.size(0), batch_size):
            input_ids_batch = input_ids[start : start + batch_size]
            attention_mask_batch = attention_mask[start : start + batch_size]

            # Build model inputs - check if the model supports logits_to_keep (some models and VLMs don't)
            model_inputs = {"input_ids": input_ids_batch, "attention_mask": attention_mask_batch}

            if image_grid_thw is not None and pixel_values is not None:
                # Kimi's processor returns image_grid_hws. Keep the inherited
                # parameter name (`image_grid_thw`) so the surrounding copied
                # GRPO code remains stable, but pass Kimi's expected key to the
                # model.
                model_inputs["image_grid_hws"] = image_grid_thw[start : start + batch_size]
                start_pixel_idx = image_grid_thw[:start].prod(-1).sum().item()
                end_pixel_idx = image_grid_thw[: start + batch_size].prod(-1).sum().item()
                model_inputs["pixel_values"] = pixel_values[start_pixel_idx:end_pixel_idx]
            elif pixel_values is not None:
                model_inputs["pixel_values"] = pixel_values[start : start + batch_size]
            if pixel_attention_mask is not None:
                model_inputs["pixel_attention_mask"] = pixel_attention_mask[start : start + batch_size]
            if image_sizes is not None:
                model_inputs["image_sizes"] = image_sizes[start : start + batch_size]

            # Only add logits_to_keep if the model supports it
            if "logits_to_keep" in self.model_kwarg_keys:
                # We add 1 to `logits_to_keep` because the last logits of the sequence is later excluded
                model_inputs["logits_to_keep"] = logits_to_keep + 1

            logits = model(**model_inputs).logits
            # Exclude the last value: it corresponds to the next token pred
            logits = logits[:, :-1, :]  # (B, L-1, H)
            # Only keep the last logits_to_keep. For model that support logits_to_keep, this is a no-op.
            logits = logits[:, -logits_to_keep:, :]  # (B, logits_to_keep, H)
            # Divide logits by sampling temperature.
            # See https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo#policy-training-implementation-details
            logits = logits / self.temperature

            completion_ids = input_ids_batch[:, -logits_to_keep:]
            logps = selective_log_softmax(logits, completion_ids)  # compute logprobs
            all_logps.append(logps)

            if compute_entropy:
                with torch.no_grad():
                    entropies = entropy_from_logits(logits)
                all_entropies.append(entropies)

        logps = torch.cat(all_logps, dim=0)
        entropies = torch.cat(all_entropies, dim=0) if compute_entropy else None

        # save the logps and entropies to analyse how does importance ratios spike for high-entropy tokens
        import os

        file_exists = os.path.exists("./logs.csv")

        with open("./logs.csv", "a") as f:
            if not file_exists:
                f.write("logp,entropy\n")  # write header only once

            for logp, ent in zip(logps.reshape(-1).tolist(), entropies.reshape(-1).tolist()):
                f.write(f"{logp},{ent}\n")

        return logps, entropies
    
    def _generate_and_score_completions(
        self, inputs: list[dict[str, Union[torch.Tensor, Any]]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"

        prompts = [x["prompt"] for x in inputs]

        # We don't yet support visual reward models/function, so we keep a copy of the original text-only prompts for
        # later use in the reward computation. If images are present, we insert {"type": "image"} as required by the
        # VLM chat template.
        original_prompts = copy.deepcopy(prompts)

        # If the prompts are conversational and the inputs contain images, we need to convert the prompts from
        # [{"role": "user", "content": "What color is the sky?"}] to
        # [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What color is the sky?"}]}]
        kwargs = {}
        has_images = "image" in inputs[0]
        if has_images:
            images = [example.get("image") for example in inputs]
            kwargs = {"images": images}
            for prompt in prompts:
                if isinstance(prompt, list):
                    for message in prompt:
                        if not isinstance(message, dict):
                            continue
                        content = message.get("content")
                        role = message.get("role")
                        if isinstance(content, str):
                            if role == "user":
                                message["content"] = [{"type": "image"}, {"type": "text", "text": content}]
                            elif role == "system":
                                message["content"] = [{"type": "text", "text": content}]

        prompts_text = [maybe_apply_chat_template(example, self.processing_class)["prompt"] for example in inputs]

        prompt_inputs = self.processing_class(
            text=prompts_text,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            add_special_tokens=False,
            **kwargs,
        )
        # Call Transformers' base Trainer preprocessor to move tensors to device
        # without re-entering GRPOTrainer._prepare_inputs (which would recurse here).
        prompt_inputs = Trainer._prepare_inputs(self, prompt_inputs)
        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]

        if self.max_prompt_length is not None and not has_images:
            # If max_prompt_length is set, we trim the prompt to keep only the last `max_prompt_length` tokens.
            # Then we decode those tokens back into text. We manually remove leading pad tokens from the decoded text,
            # because we can't use `skip_special_tokens=True` (some special tokens are still needed for generation).
            protected = [self.image_token_id, self.vision_start_token_id, self.vision_end_token_id]
            protected = [token for token in protected if token is not None]
            prompt_ids, prompt_mask = truncate_with_protected_tokens(
                prompt_ids, prompt_mask, self.max_prompt_length, protected
            )

            prompts_text = self.processing_class.batch_decode(
                prompt_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            prompts_text = [re.sub(rf"^({re.escape(self.pad_token)})+", "", text) for text in prompts_text]

            # The chat template inserts a single image token into the prompt text. However, when this text is later
            # tokenized, the single image token string is expanded into multiple image token IDs, depending on the
            # image size. Since we're detokenizing here, we may see repeated image tokens in the decoded text. We
            # collapse them back into a single token string to match the original template.
            if self.image_token is not None:
                prompts_text = [
                    re.sub(rf"({re.escape(self.image_token)})+", self.image_token, text) for text in prompts_text
                ]

        # Generate completions using either vLLM or regular generation
        if self.use_vllm:
            # First, update the vLLM weights if needed
            if self.state.global_step != self._last_loaded_step:
                self._move_model_to_vllm()
                self._last_loaded_step = self.state.global_step

            # Generate completions using vLLM: gather all prompts and use them in a single call in the main process
            if self.vllm_mode == "server":
                all_prompts_text = gather_object(prompts_text)
                if has_images:
                    all_images = gather_object(images)

                if self.accelerator.is_main_process:
                    # Since 'prompts' contains 'num_generations' duplicates, we first take unique prompts, and generate
                    # num_generations outputs for each one. This is faster than generating outputs for each duplicate
                    # prompt individually.
                    ordered_set_of_prompts = all_prompts_text[:: self.num_generations]

                    if has_images:
                        ordered_set_of_images = all_images[:: self.num_generations]
                    else:
                        ordered_set_of_images = None

                    with profiling_context(self, "vLLM.generate"):
                        completion_ids = self.vllm_client.generate(
                            prompts=ordered_set_of_prompts,
                            images=ordered_set_of_images,
                            n=self.num_generations,
                            repetition_penalty=self.repetition_penalty,
                            temperature=self.temperature,
                            top_p=self.top_p,
                            top_k=-1 if self.top_k is None else self.top_k,
                            min_p=0.0 if self.min_p is None else self.min_p,
                            max_tokens=self.max_completion_length,
                            guided_decoding_regex=self.guided_decoding_regex,
                            generation_kwargs=self.args.generation_kwargs,
                        )
                else:
                    completion_ids = [None] * len(all_prompts_text)
                # Broadcast the completions from the main process to all processes, ensuring each process receives its
                # corresponding slice.
                completion_ids = broadcast_object_list(completion_ids, from_process=0)
                process_slice = slice(
                    self.accelerator.process_index * len(prompts),
                    (self.accelerator.process_index + 1) * len(prompts),
                )
                completion_ids = completion_ids[process_slice]

            # Generate completions using colocated vLLM instances: each device holds vLLM copy and work on their own batch of prompts
            elif self.vllm_mode == "colocate":
                if self.guided_decoding_regex:
                    guided_decoding = GuidedDecodingParams(regex=self.guided_decoding_regex)
                else:
                    guided_decoding = None

                generation_kwargs = {
                    "n": 1,  # vLLM on each GPU generates only 1 in colocate mode
                    "repetition_penalty": self.repetition_penalty,
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "top_k": -1 if self.top_k is None else self.top_k,
                    "min_p": 0.0 if self.min_p is None else self.min_p,
                    "max_tokens": self.max_completion_length,
                    "guided_decoding": guided_decoding,
                }
                if self.args.generation_kwargs is not None:
                    generation_kwargs.update(self.args.generation_kwargs)
                sampling_params = SamplingParams(**generation_kwargs)

                if self.vllm_tensor_parallel_size > 1:
                    # Gather prompts from all ranks in the TP group and flatten.
                    # Each rank starts with its own prompts; after gathering, all ranks see the full group set.
                    orig_size = len(prompts_text)
                    gathered_prompts = [None for _ in range(self.vllm_tensor_parallel_size)]
                    torch.distributed.all_gather_object(gathered_prompts, prompts_text, group=self.tp_group)
                    all_prompts_text = [p for sublist in gathered_prompts for p in sublist]

                    if has_images:
                        gathered_images = [None for _ in range(self.vllm_tensor_parallel_size)]
                        torch.distributed.all_gather_object(gathered_images, images, group=self.tp_group)
                        all_images = [img for sublist in gathered_images for img in sublist]
                    else:
                        all_images = None
                else:
                    all_prompts_text = prompts_text
                    all_images = images if has_images else None

                if has_images and all_images:
                    vllm_inputs = []
                    for prompt, image in zip(all_prompts_text, all_images):
                        if image is not None:
                            vllm_inputs.append({"prompt": prompt, "multi_modal_data": {"image": image}})
                        else:
                            vllm_inputs.append(prompt)
                else:
                    vllm_inputs = all_prompts_text

                with profiling_context(self, "vLLM.generate"):
                    all_outputs = self.llm.generate(vllm_inputs, sampling_params=sampling_params, use_tqdm=False)

                completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]

                if self.vllm_tensor_parallel_size > 1:
                    # Slice completions for this rank within its TP group.
                    # Each rank generates all outputs — we keep only our share.
                    local_rank_in_group = torch.distributed.get_rank(group=self.tp_group)
                    tp_slice = slice(local_rank_in_group * orig_size, (local_rank_in_group + 1) * orig_size)
                    completion_ids = completion_ids[tp_slice]

            # Pad the completions, and concatenate them with the prompts
            completion_ids = [torch.tensor(ids, device=device) for ids in completion_ids]
            completion_ids = pad(completion_ids, padding_value=self.pad_token_id)
            prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)

        elif self.use_transformers_paged:
            # Re-process inputs for paged generation if needed
            # Note: images are already validated and preprocessed above
            paged_prompt_inputs = self.processing_class(text=prompts_text, **kwargs)
            previous_attn = self.model_wrapped.config._attn_implementation

            if is_flash_attn_2_available():
                self.model_wrapped.config._attn_implementation = "paged_attention"
            else:
                self.model_wrapped.config._attn_implementation = "sdpa_paged"
            with (
                profiling_context(self, "transformers.generate_batch"),
                unwrap_model_for_generation(
                    self.model_wrapped, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
                ) as unwrapped_model,
                torch.no_grad(),
                FSDP.summon_full_params(self.model_wrapped, recurse=False) if self.is_fsdp_enabled else nullcontext(),
            ):
                # Cast to the appropriate dtype based on training configuration
                if self.args.bf16:
                    unwrapped_model.to(torch.bfloat16)
                elif self.args.fp16:
                    unwrapped_model.to(torch.float16)
                was_training = unwrapped_model.training
                unwrapped_model.eval()
                try:
                    with torch.inference_mode():
                        all_outputs = unwrapped_model.generate_batch(
                            paged_prompt_inputs.input_ids, generation_config=self.generation_config, progress_bar=False
                        )
                finally:
                    if was_training:
                        unwrapped_model.train()
            completion_ids = [output.generated_tokens for output in all_outputs.values()]
            completion_ids = [torch.tensor(ids, device=device) for ids in completion_ids]
            completion_ids = pad(completion_ids, padding_value=self.pad_token_id, padding_side="right")
            prompt_ids = [torch.tensor(ids, device=device) for ids in paged_prompt_inputs.input_ids]
            prompt_ids = pad(prompt_ids, padding_value=self.pad_token_id, padding_side="left")
            prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)
            # Restore the original attention implementation, training mode
            self.model_wrapped.config._attn_implementation = previous_attn
        else:
            # Regular generation path
            with (
                profiling_context(self, "transformers.generate"),
                unwrap_model_for_generation(
                    self.model_wrapped, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
                ) as unwrapped_model,
                torch.no_grad(),
                FSDP.summon_full_params(self.model_wrapped, recurse=False) if self.is_fsdp_enabled else nullcontext(),
            ):
                prompt_inputs["input_ids"], prompt_inputs["attention_mask"] = prompt_ids, prompt_mask
                was_training = unwrapped_model.training
                unwrapped_model.eval()
                try:
                    prompt_completion_ids = unwrapped_model.generate(
                        **prompt_inputs, generation_config=self.generation_config
                    )
                finally:
                    if was_training:
                        unwrapped_model.train()
            # Compute prompt length and extract completion ids
            prompt_length = prompt_ids.size(1)
            prompt_ids = prompt_completion_ids[:, :prompt_length]
            completion_ids = prompt_completion_ids[:, prompt_length:]

        # Mask everything after the first EOS token
        is_eos = completion_ids == self.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

        # Convert tensor to a list of lists of token IDs. This will be passed to the reward function, avoiding the need
        # to re-tokenize completions if the reward is computed from tokens.
        completion_ids_list = [
            [id.item() for id, m in zip(row, mask_row) if m] for row, mask_row in zip(completion_ids, completion_mask)
        ]

        # Sum along sequence dimension (dim=1) to get completion length per sequence, used for logging
        completion_lengths = completion_mask.sum(1)

        # If mask_truncated_completions is enabled, zero out truncated completions in completion_mask
        if self.mask_truncated_completions:
            truncated_completions = ~is_eos.any(dim=1)
            completion_mask = completion_mask * (~truncated_completions).unsqueeze(1).int()

        # Concatenate prompt_mask with completion_mask for logit computation
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)  # (B, P+C)

        logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens
        batch_size = self.args.per_device_train_batch_size if mode == "train" else self.args.per_device_eval_batch_size

        with torch.no_grad():
            # If the generation and optimization steps are misaligned—i.e., if generation does not occur at the end of
            # a full optimizer step (when gradient_accumulation_steps is not a multiple of generate_every)—then the
            # samples may come from an earlier version of the model. In that case, we need to track old_per_token_logps
            # for importance sampling. If the steps are aligned, importance sampling isn't necessary and we set
            # old_per_token_logps to None.
            generate_every = self.args.steps_per_generation * self.num_iterations  # generation frequency
            if self.args.gradient_accumulation_steps % generate_every != 0:
                old_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                    self.model,
                    prompt_completion_ids,
                    attention_mask,
                    logits_to_keep,
                    batch_size,
                    pixel_values=prompt_inputs.get("pixel_values"),
                    image_grid_thw=prompt_inputs.get("image_grid_hws"),
                    pixel_attention_mask=prompt_inputs.get("pixel_attention_mask"),
                    image_sizes=prompt_inputs.get("image_sizes"),
                )
            else:
                old_per_token_logps = None

            # Compute the per-token log probabilities for the reference model
            if self.beta != 0.0:
                if self.ref_model is not None:
                    ref_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                        self.ref_model,
                        prompt_completion_ids,
                        attention_mask,
                        logits_to_keep,
                        batch_size=batch_size,
                        pixel_values=prompt_inputs.get("pixel_values"),
                        image_grid_thw=prompt_inputs.get("image_grid_hws"),
                        pixel_attention_mask=prompt_inputs.get("pixel_attention_mask"),
                        image_sizes=prompt_inputs.get("image_sizes"),
                    )
                else:
                    with self.accelerator.unwrap_model(self.model).disable_adapter():
                        ref_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                            self.model,
                            prompt_completion_ids,
                            attention_mask,
                            logits_to_keep,
                            batch_size=batch_size,
                            pixel_values=prompt_inputs.get("pixel_values"),
                            image_grid_thw=prompt_inputs.get("image_grid_hws"),
                            pixel_attention_mask=prompt_inputs.get("pixel_attention_mask"),
                            image_sizes=prompt_inputs.get("image_sizes"),
                        )
            else:
                ref_per_token_logps = None

        # Decode the generated completions
        completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        if is_conversational(inputs[0]):
            completions = []
            for prompt, completion in zip(prompts, completions_text):
                bootstrap = prompt.pop()["content"] if prompt[-1]["role"] == "assistant" else ""
                completions.append([{"role": "assistant", "content": bootstrap + completion}])
        else:
            completions = completions_text

        # Calculate rewards for each reward function. rewards_per_func aggregates rewards across all processes. This is
        # important because rewards will be normalized per group, and completions are distributed. We will later slice
        # rewards_per_func to extract each process's subset.
        rewards_per_func = self._calculate_rewards(inputs, original_prompts, completions, completion_ids_list)

        # Apply weights to each reward function's output and sum
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)

        # Compute grouped-wise rewards
        mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
        std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)
        is_std_zero = torch.isclose(std_grouped_rewards, torch.zeros_like(std_grouped_rewards))

        # Normalize the rewards to compute the advantages
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        advantages = rewards - mean_grouped_rewards
        if self.scale_rewards:
            advantages = advantages / (std_grouped_rewards + 1e-4)

        # Slice to keep only the local part of the data
        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        all_process_advantages = advantages.clone()  # keep the aggregated advantages for logging
        advantages = advantages[process_slice]

        # Log the metrics
        if mode == "train":
            self.state.num_input_tokens_seen += self.accelerator.gather(attention_mask.sum()).sum().item()
        self._metrics[mode]["num_tokens"] = [self.state.num_input_tokens_seen]

        # Log completion lengths, mean, min, max
        agg_completion_lengths = self.accelerator.gather(completion_lengths)
        self._metrics[mode]["completions/mean_length"].append(agg_completion_lengths.float().mean().item())
        self._metrics[mode]["completions/min_length"].append(agg_completion_lengths.float().min().item())
        self._metrics[mode]["completions/max_length"].append(agg_completion_lengths.float().max().item())

        # Identify sequences that terminated with EOS and log their lengths
        agg_terminated_with_eos = self.accelerator.gather(is_eos.any(dim=1))
        term_completion_lengths = agg_completion_lengths[agg_terminated_with_eos]
        clipped_completions_ratio = 1 - len(term_completion_lengths) / len(agg_completion_lengths)
        self._metrics[mode]["completions/clipped_ratio"].append(clipped_completions_ratio)
        if len(term_completion_lengths) == 0:  # edge case where no terminated sequences are found
            term_completion_lengths = torch.zeros(1, device=device)
        self._metrics[mode]["completions/mean_terminated_length"].append(term_completion_lengths.float().mean().item())
        self._metrics[mode]["completions/min_terminated_length"].append(term_completion_lengths.float().min().item())
        self._metrics[mode]["completions/max_terminated_length"].append(term_completion_lengths.float().max().item())

        # Calculate mean reward per function, but only for samples where the function was applied (non-NaN values)
        for i, reward_func_name in enumerate(self.reward_func_names):
            mean_rewards = torch.nanmean(rewards_per_func[:, i]).item()
            self._metrics[mode][f"rewards/{reward_func_name}/mean"].append(mean_rewards)
            std_rewards = nanstd(rewards_per_func[:, i]).item()
            self._metrics[mode][f"rewards/{reward_func_name}/std"].append(std_rewards)
        self._metrics[mode]["reward"].append(mean_grouped_rewards.mean().item())
        self._metrics[mode]["reward_std"].append(std_grouped_rewards.mean().item())
        self._metrics[mode]["frac_reward_zero_std"].append(is_std_zero.float().mean().item())

        # Log prompt and completion texts
        self._logs["prompt"].extend(gather_object(prompts_text))
        self._logs["completion"].extend(gather_object(completions_text))
        for i, name in enumerate(self.reward_func_names):
            self._logs["rewards"][name].extend(rewards_per_func[:, i].tolist())
        self._logs["advantages"].extend(all_process_advantages.tolist())

        if has_images:
            self._logs["image"].extend(gather_object(images))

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
        if "pixel_values" in prompt_inputs:
            output["pixel_values"] = prompt_inputs["pixel_values"]
        if "image_grid_hws" in prompt_inputs:
            output["image_grid_thw"] = prompt_inputs["image_grid_hws"]
        if "pixel_attention_mask" in prompt_inputs:
            output["pixel_attention_mask"] = prompt_inputs["pixel_attention_mask"]
        if "image_sizes" in prompt_inputs:
            output["image_sizes"] = prompt_inputs["image_sizes"]
        return output
    
    def _compute_loss(self, model, inputs):
        # Compute the per-token log probabilities for the model
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens

        # Compute the per_token_logps and the entropy at each position in the completion
        per_token_logps, entropies = self._get_per_token_logps_and_entropies(
            model,
            input_ids,
            attention_mask,
            logits_to_keep,
            compute_entropy=True,
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            pixel_attention_mask=inputs.get("pixel_attention_mask"),
            image_sizes=inputs.get("image_sizes"),
        )

        if self.top_entropy_quantile < 1.0:
            entropy_mask = get_high_entropy_mask(entropies, completion_mask, 1 - self.top_entropy_quantile)
        else:
            entropy_mask = None

        # Compute the KL divergence between the model and the reference model
        if self.beta != 0.0:
            ref_per_token_logps = inputs["ref_per_token_logps"]
            per_token_kl = (
                torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
            )

        # Compute the loss
        advantages = inputs["advantages"]
        # When using num_iterations == 1 and steps_per_generation <= gradient_accumulation_steps
        # old_per_token_logps == per_token_logps, so we can skip it's computation
        # (see _generate_and_score_completions) and use per_token_logps.detach() instead.
        old_per_token_logps = inputs.get("old_per_token_logps")
        old_per_token_logps = per_token_logps.detach() if old_per_token_logps is None else old_per_token_logps

        log_ratio = per_token_logps - old_per_token_logps
        if self.importance_sampling_level == "token":
            log_importance_weights = log_ratio
        elif self.importance_sampling_level == "sequence":
            log_importance_weights = (log_ratio * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)
            log_importance_weights = log_importance_weights.unsqueeze(-1)
        else:
            raise ValueError(
                f"Unknown importance sampling level: {self.importance_sampling_level}. Possible values are 'token' "
                "and 'sequence'."
            )
        # From here, log_importance_weights (and all subsequent tensors, coef_1, coef_2, etc.) shape depends on
        # importance_sampling_level: "token" level: (B, T); "sequence" level: (B, 1)

        coef_1 = torch.exp(log_importance_weights)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)

        # Two-sided clipping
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

        # Log the metrics
        mode = "train" if self.model.training else "eval"

        completion_token_count = completion_mask.sum().clamp(min=1.0)

        def masked_batch_mean(x):
            if x.shape[1] == 1:  # when importance_sampling_level == "sequence"
                return x.mean()
            else:
                return (x * completion_mask).sum() / completion_token_count

        if self.beta != 0.0:
            mean_kl = masked_batch_mean(per_token_kl)
            self._metrics[mode]["kl"].append(self.accelerator.gather(mean_kl).nanmean().item())

        mean_entropy = masked_batch_mean(entropies)
        self._metrics[mode]["entropy"].append(self.accelerator.gather(mean_entropy).nanmean().item())

        # Compute the clipped probability ratios
        is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages.unsqueeze(1) < 0)
        is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (advantages.unsqueeze(1) > 0)
        is_region_clipped = is_low_clipped | is_high_clipped

        low_clip = masked_batch_mean(is_low_clipped.float())
        high_clip = masked_batch_mean(is_high_clipped.float())
        clip_ratio = masked_batch_mean(is_region_clipped.float())

        gathered_low_clip = self.accelerator.gather(low_clip)
        self._metrics[mode]["clip_ratio/low_mean"].append(gathered_low_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/low_min"].append(nanmin(gathered_low_clip).item())
        gathered_high_clip = self.accelerator.gather(high_clip)
        self._metrics[mode]["clip_ratio/high_mean"].append(gathered_high_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/high_max"].append(nanmax(gathered_high_clip).item())
        gathered_clip_ratio = self.accelerator.gather(clip_ratio)
        self._metrics[mode]["clip_ratio/region_mean"].append(gathered_clip_ratio.nanmean().item())
        return loss
        

@dataclass
class KimiGRPOTrainingPipeline:
    model_config: ModelConfig = ModelConfig()
    dataset_config: DatasetConfig = DatasetConfig()
    training_config: TrainingConfig = TrainingConfig()

    def __post_init__(self) -> None:
        self.use_cuda = torch.cuda.is_available()
        if not self.use_cuda:
            logger.warning("CUDA not available; Kimi-VL training will be impractically slow on CPU.")
        if not _MATH_VERIFY_AVAILABLE:
            logger.warning("math_verify / latex2sympy2_extended not installed; using text/numeric fallback.")
        elif not _USE_MATH_VERIFY:
            logger.warning("math_verify is installed but disabled on native Windows; using text/numeric fallback.")

    def run(self) -> None:
        loader = KimiVLLoader(self.model_config, self.use_cuda)
        model, processor = loader.load()
        train_ds, _test_ds = MultimodalDatasetBuilder(self.dataset_config).build()
        rewards = RewardFunctions()

        grpo_args = self._build_grpo_config(loader.dtype)
        trainer = KimiGRPOTrainer(
            model=model,
            processing_class=processor,
            reward_funcs=rewards.as_list(),
            args=grpo_args,
            train_dataset=train_ds,
        )

        logger.info(
            "Starting Kimi-VL GRPO: model=%s, finetune_mode=%s, epochs=%s, max_steps=%s, effective batch=%d, generations/step=%d, moe_topk_method=%s, train_router=%s",
            self.model_config.model_name,
            self.model_config.finetune_mode,
            self.training_config.num_train_epochs,
            self.training_config.max_steps,
            self.training_config.effective_batch_size,
            grpo_args.num_generations,
            self.model_config.moe_topk_method,
            self.model_config.train_router,
        )
        trainer.train()
        logger.info("Training complete. Outputs in %s", self.training_config.output_dir)

    def _build_grpo_config(self, dtype: torch.dtype) -> GRPOConfig:
        tc = self.training_config
        vllm_kwargs = {}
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

        kwargs = {
            "output_dir": tc.output_dir,
            "learning_rate": tc.learning_rate,
            "per_device_train_batch_size": tc.per_device_train_batch_size,
            "gradient_accumulation_steps": tc.gradient_accumulation_steps,
            "num_train_epochs": tc.num_train_epochs,
            "max_steps": tc.max_steps,
            "max_completion_length": tc.max_completion_length,
            "num_generations": tc.num_generations,
            "logging_steps": tc.logging_steps,
            "save_strategy": "steps",
            "save_steps": tc.save_steps,
            "max_grad_norm": tc.max_grad_norm,
            "bf16": (dtype == torch.bfloat16),
            "fp16": (dtype == torch.float16),
            "use_cpu": not self.use_cuda,
            "remove_unused_columns": False,
            "dataloader_num_workers": tc.dataloader_num_workers,
            "dataloader_pin_memory": tc.dataloader_pin_memory,
            "report_to": tc.report_to,
            "run_name": tc.build_run_name(),
            "push_to_hub": False,
            **vllm_kwargs,
        }
        supported = {field.name for field in GRPOConfig.__dataclass_fields__.values()}
        if "project" in supported:
            kwargs["project"] = tc.project_name
        kwargs = {key: value for key, value in kwargs.items() if key in supported}
        return GRPOConfig(**kwargs)


def _apply_env_overrides(model_config: ModelConfig, dataset_config: DatasetConfig, training_config: TrainingConfig) -> None:
    if value := os.environ.get("KIMI_MODEL_NAME"):
        model_config.model_name = value
    if value := os.environ.get("GRPO_DEVICE_MAP"):
        model_config.device_map = value
    if value := os.environ.get("GRPO_TRAIN_SPLIT"):
        dataset_config.train_split = value
    if value := os.environ.get("GRPO_MAX_IMAGE_SIDE"):
        dataset_config.max_image_side = int(value)
    if value := os.environ.get("GRPO_MAX_IMAGE_PIXELS"):
        dataset_config.max_image_pixels = int(value)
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
    if value := os.environ.get("GRPO_USE_VLLM"):
        training_config.use_vllm = value.strip().lower() in {"1", "true", "yes", "on"}
    if value := os.environ.get("GRPO_RUN_NAME_PREFIX"):
        training_config.run_name_prefix = value


def main() -> None:
    model_config = ModelConfig()
    dataset_config = DatasetConfig()
    training_config = TrainingConfig()
    _apply_env_overrides(model_config, dataset_config, training_config)
    training_config.validate()
    KimiGRPOTrainingPipeline(
        model_config=model_config,
        dataset_config=dataset_config,
        training_config=training_config,
    ).run()


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    main()
