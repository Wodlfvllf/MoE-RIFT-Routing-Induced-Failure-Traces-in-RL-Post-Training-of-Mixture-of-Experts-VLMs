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

# No 4-bit/8-bit here. Block bitsandbytes import-time CUDA DLL probing on
# Windows only. On Linux (e.g. Modal/A100) stubbing it to None breaks peft/trl
# availability checks, so leave the real package import path intact there.
if os.name == "nt":
    sys.modules["bitsandbytes"] = None  # type: ignore[assignment]
    # Keep native Windows on one GPU so Trainer does not spin up DataParallel.
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("GRPO_CUDA_VISIBLE_DEVICES", "0")
elif "GRPO_CUDA_VISIBLE_DEVICES" in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["GRPO_CUDA_VISIBLE_DEVICES"]
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ---------------------------------------------------------------------------
# Heavy imports.
# ---------------------------------------------------------------------------
import contextlib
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
    """Everything about *which* model to load and *how* to fine-tune it.

    Covers the checkpoint id, the numeric precision / attention kernel (which
    depend on the GPU generation), the fine-tuning mode (LoRA vs full), and the
    three RIFT instrumentation switches (`train_router`, `instrument_router`,
    `track_route_churn`). Defaults are tuned for MolmoE-1B on a single GPU.
    """

    model_name: str = "allenai/MolmoE-1B-0924"
    trust_remote_code: bool = True
    device_map: str = "cuda:0"
    # Turing (sm_75): no native bf16, no flash-attn2 => keep "eager".
    # Ampere+ (A100 sm_80): "sdpa" / "flash_attention_2" are faster. The loader
    # falls back to "eager" automatically if Molmo's remote code rejects the
    # requested implementation.
    attn_implementation: str = "eager"
    # Prefer bf16 on hardware that supports it (A100). Turing falls back to
    # fp16. bf16 also avoids the fp16 log-softmax overflow worked around in
    # _get_per_token_logps_and_entropies.
    prefer_bf16: bool = True

    # "lora" trains adapters only; "full" trains all loaded weights.
    finetune_mode: str = "lora"
    lora_r: int = 16
    lora_alpha: int = 32
    # Keep policy log-prob ratios deterministic; dropout would look like drift.
    lora_dropout: float = 0.0
    # Molmo/OLMoE block projection names. The loader auto-detects and falls
    # back to a regex if these exact names are absent.
    lora_target_modules: Sequence[str] = ("att_proj", "attn_out", "ff_proj", "ff_out")
    lora_bias: str = "none"
    # Also LoRA the MoE expert SwiGLU projections (gate_proj/up_proj/down_proj).
    # Off by default (the variant experiments adapt attention only); the
    # collapse run turns it on so the model has the capacity to climb then
    # collapse. The delta_t decomposition still isolates the routing slice.
    lora_include_experts: bool = False

    # Stable baseline keeps the MoE routers frozen. Flip to True for the
    # collapse-induction / route-churn ablation (the RIFT signal). When True the
    # gate is trained as a FULL parameter (no LoRA) so routing can actually drift.
    train_router: bool = False
    # Substring(s) that identify the router/gate weight on a MoE block. Must NOT
    # match the expert projections (gate_proj/up_proj/down_proj): MolmoE's router
    # is `...mlp.gate.weight`, the experts are `...mlp.experts.N.gate_proj...`, so
    # "mlp.gate" hits the router only (a bare "gate" would wrongly catch gate_proj).
    router_keywords: Sequence[str] = ("mlp.gate",)
    # Log per-step expert selection histograms from the routers.
    instrument_router: bool = True
    # Track per-token top-k route CHURN between theta_old (generation) and theta
    # (update). This is the core RIFT measurement; adds one extra forward per
    # update step when a batch is reused (mu>1 or G>1). Set False to disable.
    track_route_churn: bool = True

    # Router/MoE architecture variant (see moe_variants.VARIANTS). "none" keeps
    # MolmoE's stock top-8 weighted-average block; any other key rebinds every
    # MoE block's forward to that experiment-matrix variant (A1..G2).
    moe_variant: str = "none"
    # Extra kwargs forwarded to the variant builder (e.g. kernel_size, tau, p,
    # beta, n_components, bottleneck). See each build_* in moe_variants.
    moe_variant_kwargs: dict = field(default_factory=dict)
    # Route-effect (delta_t) measurement probe: one forced-old-route forward per
    # loss to log the routing-drift slice of the IS ratio (-> route_effect.csv).
    # Requires track_route_churn (uses the theta_old route snapshot). When no
    # moe_variant is set it patches the behaviorally-identical 'baseline' forward
    # so the stock router becomes force-route-capable. Off by default (adds a fwd).
    measure_route_effect: bool = False


@dataclass
class DatasetConfig:
    """Which HF dataset to train on and which columns hold the image, the
    question and the gold answer. `system_prompt` is prepended to every
    question to force the <think>/<answer> output format the reward checks.
    """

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
    """All GRPO/RL hyper-parameters.

    The two axes that make this an *off-policy* (RIFT) experiment are
    `num_iterations` (mu = how many gradient updates reuse one batch -- the
    DEPTH axis) and `steps_per_generation` (G = how many optimizer steps a
    single generation is split across -- the BREADTH axis). The PPO clip bounds
    (`epsilon`, `epsilon_high`, `delta`) and `importance_sampling_level`
    (token=GRPO vs sequence=GSPO) control how the importance ratio is clipped.
    `validate()` enforces the divisibility / accumulation rules these knobs
    require.
    """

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

    # --- Router architecture + Pillar-E / C4 / D1 auxiliary losses -----------
    # These coefficients ride on top of whatever moe_variant is selected.
    router_entropy_coef: float = 0.0     # E2: maximise router entropy
    router_stability_coef: float = 0.0   # E1: penalise |p_t - p_{t-1}|^2
    router_margin_coef: float = 0.0      # E3: enforce a top1-top2 logit margin
    router_margin_target: float = 0.1
    compute_penalty_coef: float = 0.0    # C4: penalise active-expert count
    ae_recon_coef: float = 0.0           # D1: per-expert autoencoder recon loss
    # Standard MoE load-balancing aux loss (Switch/Mixtral/OLMoE). Coef 0.01 is
    # the OLMoE value; this is what practitioners add to keep routing balanced
    # while training the gate. 0.0 = off (stock MolmoE has no aux loss).
    router_aux_coef: float = 0.0

    # Micro-batch for the per-token log-prob forwards. Molmo materializes full
    # (rows, L, V) logits (V~152k) then upcasts to fp32, so a whole-batch forward
    # OOMs once experts are trainable. 0 => whole batch (unchanged). >0 chunks the
    # forward; log-probs are per-row independent so the result is bit-identical.
    logps_micro_batch_size: int = 0

    # --- Pillar H.5: one-sided route trust region (the RL-objective fix) ------
    # When True, the ROUTE slice of the importance ratio (delta_t) is clamped
    # before the PPO surrogate: generously (rtr_c_plus) when advantage>=0, tightly
    # (rtr_c_minus) on delta_t>0 when advantage<0 -- the {A<0, delta>0} quadrant
    # that drives collapse. The weight slice (param_effect) is left untouched.
    # Reuses the forced-old-route counterfactual forward, so it implies the
    # route-effect forcer. False => ordinary GRPO ratio (no behaviour change).
    route_trust_region: bool = False
    rtr_c_plus: float = 0.2     # generous cap on |delta_t| (and on delta_t>0, A>=0)
    rtr_c_minus: float = 0.02   # tight cap on delta_t>0 when A<0 (the danger)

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
    """Loads the MolmoE model + processor and prepares them for GRPO.

    Responsibilities: pick the right dtype for the GPU, load with the requested
    attention kernel (falling back to "eager" if Molmo's remote code rejects it),
    mirror tokenizer attributes onto the processor (TRL expects them there),
    wrap the model in LoRA (or unfreeze everything for full fine-tuning), and
    freeze/unfreeze the MoE routers per `train_router`.
    """

    def __init__(self, config: ModelConfig, use_cuda: bool) -> None:
        self.config = config
        self.use_cuda = use_cuda
        self.dtype = self._pick_dtype(use_cuda, config.prefer_bf16)

    @staticmethod
    def _pick_dtype(use_cuda: bool, prefer_bf16: bool) -> torch.dtype:
        """Choose the compute dtype: fp32 on CPU, bf16 on Ampere+ (sm_80) when
        requested, else fp16. bf16 is preferred because it avoids the fp16
        log-softmax overflow handled in _get_per_token_logps_and_entropies."""
        if not use_cuda:
            return torch.float32
        major, _minor = torch.cuda.get_device_capability(0)
        # Ampere (sm_80) and newer have native bf16; Turing (sm_75) does not.
        if prefer_bf16 and major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16

    def load(self):
        """Load the model + processor and return them ready for training.

        Tries the configured attention implementation first; if Molmo's remote
        code rejects it (e.g. flash-attn2 on Turing) it retries once with
        "eager". Then mirrors tokenizer ids onto the processor, applies LoRA/full
        fine-tuning, and configures the routers. Returns (model, processor).
        """
        logger.info(
            "Loading MolmoE %s (dtype=%s, attn=%s, device_map=%s)",
            self.config.model_name,
            self.dtype,
            self.config.attn_implementation,
            self.config.device_map,
        )
        try:
            model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                torch_dtype=self.dtype,
                device_map=self.config.device_map,
                trust_remote_code=self.config.trust_remote_code,
                attn_implementation=self.config.attn_implementation,
            )
        except (ValueError, ImportError, RuntimeError) as exc:
            if self.config.attn_implementation == "eager":
                raise
            logger.warning(
                "attn_implementation=%s failed (%s); retrying with 'eager'.",
                self.config.attn_implementation,
                exc,
            )
            model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                torch_dtype=self.dtype,
                device_map=self.config.device_map,
                trust_remote_code=self.config.trust_remote_code,
                attn_implementation="eager",
            )
        processor = AutoProcessor.from_pretrained(
            self.config.model_name,
            trust_remote_code=self.config.trust_remote_code,
        )
        self._mirror_token_attrs(processor)

        model = self._configure_finetuning(model)
        self._configure_router(model)
        self._configure_moe_variant(model)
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
        """Dispatch on `finetune_mode`: wrap in LoRA adapters ("lora") or unfreeze
        every parameter ("full")."""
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
        if self.config.lora_include_experts:
            present |= {"gate_proj", "up_proj", "down_proj"}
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
        """Freeze or unfreeze the MoE gate/router parameters based on
        `train_router`. The stable RIFT baseline keeps routers frozen; the
        collapse-induction ablation trains them so routing can drift."""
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

    def _configure_moe_variant(self, model) -> None:
        """Rebind every MoE block's forward to the configured experiment-matrix
        variant (moe_variants.VARIANTS). No-op for moe_variant='none' (stock
        MolmoE routing). Imported lazily so torch stays loaded after pyarrow."""
        variant = getattr(self.config, "moe_variant", "none")
        # The route-effect probe forces old routes inside the block forward,
        # which only the patched (moe_variants) forwards honor. When the probe is
        # on but no variant is selected, patch the behaviorally-identical
        # 'baseline' forward so the stock router becomes force-route-capable.
        if variant in (None, "none", "") and getattr(self.config, "measure_route_effect", False):
            variant = "baseline"
        if variant in (None, "none", ""):
            return
        from moe_variants import patch_moe_blocks

        n = patch_moe_blocks(model, variant, **dict(self.config.moe_variant_kwargs))
        logger.info(
            "MoE variant '%s' patched onto %d blocks (kwargs=%s)",
            variant, n, dict(self.config.moe_variant_kwargs),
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
        """Load the raw HF dataset and remap each row to {prompt, image,
        solution}. Images are forced to RGB so Molmo's vision tower accepts
        them; unused columns are dropped."""
        raw = load_dataset(self.config.dataset_name, split=self.config.train_split)
        cfg = self.config

        def _to_example(row):
            question = str(row[cfg.question_column])
            prompt = f"{cfg.system_prompt}\n\n{question}"
            image = row[cfg.image_column]
            if image is not None and getattr(image, "mode", None) not in (None, "RGB"):
                image = image.convert("RGB")
            answer = row[cfg.answer_column]
            if isinstance(answer, list):
                answer = answer[0]
            return {
                "prompt": prompt,
                "image": image,
                "solution": str(answer),
            }

        keep = {cfg.question_column, cfg.answer_column, cfg.image_column}
        drop = [c for c in raw.column_names if c not in keep]
        dataset = raw.map(_to_example, remove_columns=raw.column_names if drop else None)
        return dataset


# ---------------------------------------------------------------------------
# Reward functions.
# ---------------------------------------------------------------------------
class RewardFunctions:
    """Verifiable, rule-based rewards (no learned reward model).

    `format_reward` checks the completion matches the
    <think>...</think><answer>...</answer> template; `accuracy_reward` pulls the
    text inside <answer> and compares it to the gold solution (math_verify when
    available, otherwise a normalised string match). Each returns a list of
    0/1 floats, one per completion -- exactly the signature TRL's GRPOTrainer
    expects from a reward function.
    """

    _ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
    _FORMAT_RE = re.compile(
        r"^\s*<think>.*?</think>\s*<answer>.*?</answer>\s*$", re.DOTALL
    )

    @classmethod
    def format_reward(cls, completions, **kwargs) -> List[float]:
        """1.0 if the completion follows the think/answer template, else 0.0."""
        texts = cls._as_text(completions)
        return [1.0 if cls._FORMAT_RE.match(t) else 0.0 for t in texts]

    @classmethod
    def accuracy_reward(cls, completions, solution=None, **kwargs) -> List[float]:
        """1.0 when the extracted <answer> matches the gold `solution`, else 0.0."""
        texts = cls._as_text(completions)
        golds = solution if solution is not None else [None] * len(texts)
        rewards = []
        for text, gold in zip(texts, golds):
            pred = cls._extract_answer(text)
            rewards.append(1.0 if cls._is_correct(pred, gold) else 0.0)
        return rewards

    @classmethod
    def _as_text(cls, completions) -> List[str]:
        """Coerce completions into plain strings. Handles both raw strings and
        the conversational [{role, content}] list format TRL sometimes uses."""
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
        """Return the text inside the last <answer>...</answer>, or the whole
        string if no answer tag is present."""
        m = cls._ANSWER_RE.search(text or "")
        return (m.group(1) if m else text or "").strip()

    @classmethod
    def _is_correct(cls, pred: str, gold) -> bool:
        """True if `pred` matches `gold`. Tries symbolic math_verify first (when
        enabled), then ChartQA relaxed accuracy (numeric answers within 5%),
        then a normalised string comparison."""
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
        p_num, g_num = cls._as_float(pred), cls._as_float(gold)
        if p_num is not None and g_num is not None:
            return abs(p_num - g_num) <= 0.05 * abs(g_num)
        return cls._normalize(pred) == cls._normalize(gold) and cls._normalize(gold) != ""

    @staticmethod
    def _as_float(text) -> Optional[float]:
        """Parse a number from an answer string (drop %, $, commas), else None."""
        try:
            return float(re.sub(r"[,$%\s]", "", str(text)))
        except ValueError:
            return None

    @staticmethod
    def _normalize(text: str) -> str:
        """Canonicalise an answer string for comparison: unwrap \\boxed{...},
        lowercase, strip $ , and whitespace, and trim trailing punctuation."""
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
            if hasattr(module, "experts") and hasattr(module, "gate") and hasattr(module, "ff_norm"):
                self.handles.append(module.register_forward_hook(self._make_hook(name)))

    def _make_hook(self, name: str):
        """Build a forward hook for one gate module. On each call it takes the
        argmax expert per token, histograms the selections, and appends the
        per-expert usage fraction (one row per expert) to the CSV."""
        def hook(_module, _inp, output):
            try:
                logits = output[1] if isinstance(output, (tuple, list)) and len(output) > 1 else output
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
        """Advance the logged step counter (called once per optimizer step)."""
        self._step += 1

    def remove(self) -> None:
        """Detach all forward hooks. Always call this when training ends."""
        for h in self.handles:
            h.remove()
        self.handles.clear()


def _detect_moe_meta(model, default_experts: int = 64, default_topk: int = 8):
    """Best-effort read of (num_experts, num_experts_per_tok) from the (possibly
    nested) model config. MolmoE-1B == OLMoE-1B-7B => 64 experts, top-8."""
    seen, stack = set(), [getattr(model, "config", None)]
    experts = topk = None
    while stack:
        cfg = stack.pop()
        if cfg is None or id(cfg) in seen:
            continue
        seen.add(id(cfg))
        for ek in ("num_experts", "n_routed_experts", "moe_num_experts", "num_local_experts"):
            v = getattr(cfg, ek, None)
            if isinstance(v, int) and v > 1 and experts is None:
                experts = v
        for tk in ("num_experts_per_tok", "moe_top_k", "n_activated_experts", "num_selected_experts"):
            v = getattr(cfg, tk, None)
            if isinstance(v, int) and v >= 1 and topk is None:
                topk = v
        for sub in ("text_config", "llm_config", "language_model_config", "vision_config"):
            stack.append(getattr(cfg, sub, None))
    return experts or default_experts, topk or default_topk


class RouteChurnTracker:
    """Captures per-token top-k expert selections from MoE gate Linears so route
    CHURN can be measured between theta_old (generation) and theta (update).

    A gate is detected as any nn.Linear whose out_features == num_experts (robust
    to Molmo/OLMoE submodule naming). Capture is OFF by default and only active
    inside `capture(batch_size, seq_len)`, so ordinary generation / log-prob
    forwards are untouched and pay no cost.

    The gate receives hidden states reshaped to (B*L, hidden) row-major, so its
    (B*L, E) output reshapes cleanly back to (B, L, E); token (b, l) lives at
    flat index b*L + l.
    """

    def __init__(self, model, num_experts: int, top_k: int) -> None:
        self.num_experts = num_experts
        self.top_k = top_k
        self.enabled = False
        self._B = None
        self._L = None
        self._buffer: List[torch.Tensor] = []
        self.handles = []
        self.gate_names: List[str] = []
        # Hook the MoE BLOCKS (not the gate Linears) and read their returned
        # router_logits (output[1]). Correct for the stock block AND for every
        # moe_variants router, whose final routing logits may differ from the
        # raw gate output (conv/MLP/threshold/autoencoder/...).
        for name, module in model.named_modules():
            if (
                hasattr(module, "experts")
                and hasattr(module, "gate")
                and hasattr(module, "ff_norm")
            ):
                self.gate_names.append(name)
                self.handles.append(module.register_forward_hook(self._hook))

    def _hook(self, _module, _inp, output):
        """Forward hook on a gate Linear. Only records while `enabled` (inside
        `capture`). Reshapes the (B*L, E) gate logits back to (B, L, E), takes
        the top-k expert ids per token, and appends them to the buffer. Skips
        single-token autoregressive gen calls where B*L doesn't match."""
        if not self.enabled:
            return
        logits = output[1] if isinstance(output, (tuple, list)) and len(output) > 1 else output
        if not isinstance(logits, torch.Tensor):
            return
        e = logits.shape[-1]
        flat = logits.reshape(-1, e)
        if self._B is None or self._L is None or flat.size(0) != self._B * self._L:
            return  # e.g. autoregressive single-token gen call -> skip
        resh = flat.reshape(self._B, self._L, e)
        topk = resh.topk(self.top_k, dim=-1).indices  # (B, L, k)
        self._buffer.append(topk.detach())

    @contextlib.contextmanager
    def capture(self, batch_size: int, seq_len: int):
        """Context manager that turns the gate hooks on for one forward pass.
        Records the expected (batch_size, seq_len) so the hook can reshape the
        flattened gate output, resets the buffer on entry, and disables capture
        on exit."""
        self._B, self._L, self._buffer, self.enabled = batch_size, seq_len, [], True
        try:
            yield
        finally:
            self.enabled = False

    def last_topk(self) -> Optional[torch.Tensor]:
        """Stack the per-layer buffers from the last `capture` into a single
        (num_layers, B, L, k) tensor, or None if nothing was recorded."""
        if not self._buffer:
            return None
        return torch.stack(self._buffer, dim=0)  # (num_layers, B, L, k)

    def remove(self) -> None:
        """Detach all gate hooks. Always call this when training ends."""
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
        """Construct the trainer and backfill everything older TRL (0.15.2) does
        not provide.

        After the base GRPOTrainer init this:
          * mirrors eos/pad ids off the tokenizer when missing;
          * shims newer-TRL generation attrs (temperature, top_p, ...);
          * reads the off-policy / clip knobs (mu, G, epsilon, delta, ISL)
            straight off `args` so they actually take effect on 0.15.2;
          * initialises the generation-reuse counter (`_step`) and buffer; and
          * builds the RouteChurnTracker when `track_route_churn` is set.
        """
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

        # --- Route-churn tracker (the core RIFT instrument) ----------------
        # Hooks every MoE gate so we can snapshot per-token top-k expert ids at
        # theta_old (generation) and theta (update) and diff them. Detected by
        # out_features == num_experts so it is robust to Molmo's module naming.
        self._churn = None
        if getattr(args, "track_route_churn", False):
            n_exp, topk = _detect_moe_meta(self.model)
            tracker = RouteChurnTracker(self.model, n_exp, topk)
            if tracker.handles:
                self._churn = tracker
                logger.info(
                    "Route-churn tracking ON: %d MoE blocks, num_experts=%d, top_k=%d",
                    len(tracker.handles), n_exp, topk,
                )
            else:
                tracker.remove()
                logger.warning(
                    "track_route_churn requested but no MoE block was found; "
                    "disabling churn tracking.",
                )

        # --- Router-level auxiliary losses (Pillar E / C4 / D1) ------------
        # A single forward-hook probe collects each block's final router logits
        # (and any stashed compute/recon penalty) during the grad forward so we
        # can add entropy/stability/margin/compute/recon terms to the GRPO loss.
        self.router_entropy_coef = getattr(args, "router_entropy_coef", 0.0)
        self.router_stability_coef = getattr(args, "router_stability_coef", 0.0)
        self.router_margin_coef = getattr(args, "router_margin_coef", 0.0)
        self.router_margin_target = getattr(args, "router_margin_target", 0.1)
        self.compute_penalty_coef = getattr(args, "compute_penalty_coef", 0.0)
        self.ae_recon_coef = getattr(args, "ae_recon_coef", 0.0)
        self.router_aux_coef = getattr(args, "router_aux_coef", 0.0)
        self._logps_micro_bs = getattr(args, "logps_micro_batch_size", 0)
        self._moe_variant = getattr(args, "moe_variant", "none")
        self._reg = None
        if any((
            self.router_entropy_coef, self.router_stability_coef, self.router_margin_coef,
            self.compute_penalty_coef, self.ae_recon_coef, self.router_aux_coef,
        )):
            from moe_variants import RouterLogitProbe

            self._reg = RouterLogitProbe(self.model)
            logger.info(
                "Router reg ON (entropy=%.3g stability=%.3g margin=%.3g compute=%.3g "
                "recon=%.3g load_balance=%.3g)",
                self.router_entropy_coef, self.router_stability_coef, self.router_margin_coef,
                self.compute_penalty_coef, self.ae_recon_coef, self.router_aux_coef,
            )

        # Route-effect (delta_t) probe: one forced-old-route counterfactual
        # forward per loss measures the slice of the IS ratio caused purely by
        # routing drift. The SAME forced forward feeds the Pillar-H.5 trust
        # region, so enable the forcer when either the probe (logging) or the
        # trust region (the fix) is on. Off by default (adds a forward).
        self._route_effect = getattr(args, "measure_route_effect", False)
        self._route_trust_region = getattr(args, "route_trust_region", False)
        self._rtr_c_plus = getattr(args, "rtr_c_plus", 0.2)
        self._rtr_c_minus = getattr(args, "rtr_c_minus", 0.02)
        self._forcer = None
        if self._route_effect or self._route_trust_region:
            from moe_variants import RouteForcer

            self._forcer = RouteForcer(self.model)
            logger.info(
                "Route-effect forcer ON: %d MoE blocks (probe=%s, trust_region=%s).",
                len(self._forcer.blocks), self._route_effect, self._route_trust_region,
            )

    # -- TRL 0.15.x entrypoint bridges ---------------------------------------
    # transformers' training_step calls self._prepare_inputs(inputs) then
    # self.compute_loss(model, inputs). In 0.15.2 the GRPO generation+scoring
    # lives in _prepare_inputs and the loss in compute_loss. This trainer's
    # overrides target a newer TRL that names them _generate_and_score_completions
    # and _compute_loss, so bridge the old entrypoints to the new methods.
    def training_step(self, model, inputs, num_items_in_batch=None):
        """Run one micro-step and advance the generation-reuse counter.

        transformers calls this once per gradient-accumulation sub-batch, which
        is exactly the cadence the _prepare_inputs generate-vs-reuse gate keys
        off of, so we bump `self._step` here (0.15.2 doesn't do it for us).
        """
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
        """Scale the per-step batch by G (steps_per_generation) for the breadth
        axis, so one generation covers G optimizer steps. Idempotent via a
        cached base batch size."""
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
        """Either generate fresh rollouts or replay a buffered slice.

        Decides via `_step % (G*mu)`: on a generation step it scores the big
        batch and splits it into G buffered slices; otherwise it returns the
        slice for the current step. See the detailed off-policy notes below.
        """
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
        """transformers entrypoint. Delegates to _compute_loss; returning raw
        outputs is unsupported here (GRPO only needs the scalar loss)."""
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
        """Roll out completions for one batch of prompts and score them.

        Pipeline: (1) process + sample one completion per row via Molmo's
        single-example API; (2) left-pad prompts, right-pad completions;
        (3) batch the image tensors with padding-aware index shifts; (4) build
        the EOS-truncated completion mask; (5) snapshot pi_theta_old log-probs
        (and the theta_old routing top-k) when the batch will be reused;
        (6) decode, compute rewards and group-relative advantages. Returns the
        scored batch dict consumed by _compute_loss (and split by
        _split_scored_batch when G > 1).
        """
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

        # 5b) theta_old routing snapshot: per-token top-k experts for the
        # completion, captured under the SAME parameters used to generate. Only
        # meaningful when the batch will be reused (G*mu > 1); on-policy steps
        # have theta == theta_old so churn is identically zero and we skip it.
        old_route_topk = None
        if self._churn is not None and reuse:
            old_route_topk = self._capture_route_topk(
                prompt_completion_ids, attention_mask, image_batch, logits_to_keep
            )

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
        local_rewards = rewards[process_slice]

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
            "rewards": local_rewards,
        }
        if old_per_token_logps is not None:
            output["old_per_token_logps"] = old_per_token_logps
        if ref_per_token_logps is not None:
            output["ref_per_token_logps"] = ref_per_token_logps
        if old_route_topk is not None:
            output["old_route_topk"] = old_route_topk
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
        was_training = model.training
        model.eval()
        try:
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
        finally:
            if was_training:
                model.train()

        logps = torch.cat(all_logps, dim=0)
        entropies = torch.cat(all_entropies, dim=0) if compute_entropy else None
        return logps, entropies

    def _compute_loss(self, model, inputs):
        """GRPO/PPO surrogate loss for one (possibly reused) scored batch.

        Recomputes per-token log-probs and entropies under the CURRENT theta,
        optionally captures theta routing and diffs it against the theta_old
        snapshot to get route churn, forms the importance ratio r = pi_theta /
        pi_theta_old (per-token for GRPO, sequence geometric mean for GSPO),
        applies the clipped surrogate (+ optional KL when beta>0), and records
        the clip/ratio/churn diagnostics that feed the RIFT figures.
        """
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

        # Collect each block's final router logits during this grad forward so
        # the Pillar-E / C4 / D1 auxiliary losses can be built from them.
        if self._reg is not None:
            self._reg.reset()
            self._reg.enabled = True
        per_token_logps, entropies = self._get_per_token_logps_and_entropies(
            model, input_ids, attention_mask, logits_to_keep,
            batch_size=self._logps_micro_bs or None,
            compute_entropy=True, image_batch=image_batch,
        )
        if self._reg is not None:
            self._reg.enabled = False

        # theta routing snapshot + per-token route churn vs the theta_old snapshot
        # taken at generation time. churn_t = 1 - |TopK_theta(t) ∩ TopK_theta_old(t)| / k.
        churn_mean = churn_max = None
        if self._churn is not None and "old_route_topk" in inputs:
            cur_route_topk = self._capture_route_topk(
                input_ids, attention_mask, image_batch, logits_to_keep
            )
            old_route_topk = inputs["old_route_topk"]
            if cur_route_topk is not None and cur_route_topk.shape == old_route_topk.shape:
                churn_mean, churn_max = self._route_churn(cur_route_topk, old_route_topk)

        # Route-effect delta_t = log pi_theta(y|E_theta) - log pi_theta(y|E_old):
        # the slice of the IS ratio from routing drift alone (current params, old
        # routes forced). One extra forward; only on reuse steps (else ~0 since
        # theta == theta_old). param_effect = the complementary parameter slice,
        # so delta + param_effect == log_ratio exactly.
        delta = param_effect = None
        if self._forcer is not None and "old_route_topk" in inputs:
            cf_logps = self._counterfactual_logps(
                input_ids, attention_mask, image_batch, logits_to_keep,
                inputs["old_route_topk"],
            )
            if cf_logps is not None:
                delta = per_token_logps.detach() - cf_logps
                old_lp = inputs.get("old_per_token_logps")
                param_effect = None if old_lp is None else (cf_logps - old_lp)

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
        # Pillar H.5 one-sided route trust region: rebuild the ratio with its
        # ROUTE slice delta_t clamped, leaving the weight slice param_effect
        # (= cf_logps - old_logps, gradient-free) untouched. The upper cap is
        # generous when advantage>=0 and tiny (rtr_c_minus) when advantage<0, the
        # one {A<0, delta>0} quadrant PPO's clip leaves unprotected. cf_logps is a
        # no_grad forward and old_logps is frozen, so only delta_t carries
        # gradient (stop-gradient on the forced old-route likelihood). With the
        # caps wide this is exactly log_ratio above.
        if self._route_trust_region and param_effect is not None:
            c_hi = torch.where(
                adv >= 0,
                adv.new_tensor(self._rtr_c_plus),
                adv.new_tensor(self._rtr_c_minus),
            )
            delta_clipped = torch.minimum(
                torch.clamp(per_token_logps - cf_logps, min=-self._rtr_c_plus), c_hi
            )
            log_ratio = param_effect + delta_clipped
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
        # Standard PPO clip: coef_2 is the ratio clamped to [1-eps_low, 1+eps_high].
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
        # Surrogate = min(unclipped, clipped) * advantage; negate for a loss to
        # MINIMISE. Taking the min is what makes the clip one-sided per token.
        per_token_loss1 = coef_1 * adv
        per_token_loss2 = coef_2 * adv
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl

        # Average the loss over the unmasked completion tokens only (padding and
        # post-EOS tokens are excluded via completion_mask).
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
            if churn_mean is not None:
                cm = churn_mean[mask]
                if cm.numel():
                    self._metrics["route_churn/mean"].append(cm.mean().item())
                    self._metrics["route_churn/max"].append(churn_max[mask].max().item())
            self._log_rift_tokens(
                full_ratio, entropies, advantages, completion_mask, churn_mean, churn_max
            )
            if delta is not None:
                self._log_route_effect(
                    delta, param_effect, full_ratio, advantages, completion_mask,
                    churn_mean, inputs.get("rewards"),
                )

        loss = self._add_router_reg(loss, input_ids.size(0))
        return loss

    def _add_router_reg(self, loss, batch_size):
        """Add the Pillar-E (entropy/stability/margin), C4 (compute budget) and
        D1 (autoencoder reconstruction) auxiliary terms collected by self._reg
        during the grad forward. No-op when no router-reg coef is set."""
        if self._reg is None:
            return loss
        from moe_variants import router_reg_losses

        reg = router_reg_losses(
            self._reg.logits, batch_size,
            self.router_entropy_coef, self.router_stability_coef,
            self.router_margin_coef, self.router_margin_target,
        )
        for k, v in reg.items():
            loss = loss + v
            self._metrics[k].append(v.item())
        if self.compute_penalty_coef and self._reg.softactive:
            sa = torch.stack(self._reg.softactive).mean()
            loss = loss + self.compute_penalty_coef * sa
            self._metrics["router_reg/active_experts"].append(sa.item())
        if self.ae_recon_coef and self._reg.recon:
            rc = torch.stack(self._reg.recon).mean()
            loss = loss + self.ae_recon_coef * rc
            self._metrics["router_reg/ae_recon"].append(rc.item())
        if self.router_aux_coef and self._reg.logits:
            from moe_variants import router_load_balance_loss

            aux = router_load_balance_loss(self._reg.logits, self._churn.top_k if self._churn else 8)
            if aux is not None:
                loss = loss + self.router_aux_coef * aux
                self._metrics["router_reg/load_balance"].append(aux.item())
        self._reg.reset()
        return loss

    def _capture_route_topk(self, input_ids, attention_mask, image_batch, logits_to_keep):
        """Run one no-grad forward with the gate hooks live and return per-token
        top-k expert ids for the COMPLETION span only.

        Returns a tensor of shape (B, num_layers, C, k) so it slices along dim 0
        in lockstep with the other batch tensors (see _split_scored_batch), or
        None if tracking is off / no gates fired. Capture runs in eval() so the
        churn reflects PARAMETER drift, not LoRA-dropout noise.

        Micro-batched like the grad / counterfactual forwards: Molmo materialises
        (rows, L, V) logits that accelerate upcasts to fp32, so a whole-batch
        capture spikes memory even though we only read the gate top-k. Routing is
        per-row independent, so concatenating per-chunk captures along the batch
        axis is identical to one whole-batch capture.
        """
        if self._churn is None:
            return None
        B, l = input_ids.shape
        mb = self._logps_micro_bs or B
        was_training = self.model.training
        self.model.eval()
        chunks = []
        try:
            for s in range(0, B, mb):
                e = min(s + mb, B)
                model_inputs = {"input_ids": input_ids[s:e], "attention_mask": attention_mask[s:e]}
                if image_batch is not None:
                    model_inputs["images"] = image_batch["images"][s:e]
                    model_inputs["image_input_idx"] = image_batch["image_input_idx"][s:e]
                    model_inputs["image_masks"] = image_batch["image_masks"][s:e]
                with torch.no_grad(), self._churn.capture(e - s, l):
                    self.model(**model_inputs)
                part = self._churn.last_topk()  # (num_layers, e-s, L, k) or None
                if part is None:
                    return None
                chunks.append(part)
        finally:
            if was_training:
                self.model.train()
        topk = torch.cat(chunks, dim=1)                   # (num_layers, B, L, k)
        topk = topk[:, :, -logits_to_keep:, :]            # (num_layers, B, C, k)
        return topk.permute(1, 0, 2, 3).contiguous()      # (B, num_layers, C, k)

    @staticmethod
    def _route_churn(cur_topk, old_topk):
        """Per-token route churn between two (B, num_layers, C, k) top-k id sets.

        churn = 1 - |intersection| / k, computed per layer then reduced over
        layers. Returns (churn_mean, churn_max), each (B, C).
        """
        k = cur_topk.size(-1)
        # (B, L, C, k_cur, k_old): does each current expert appear in the old set?
        match = (cur_topk.unsqueeze(-1) == old_topk.unsqueeze(-2)).any(dim=-1)
        intersect = match.sum(dim=-1).float()            # (B, num_layers, C)
        churn_layer = 1.0 - intersect / k
        return churn_layer.mean(dim=1), churn_layer.amax(dim=1)

    def _log_rift_tokens(
        self, ratio, entropies, advantages, completion_mask, churn_mean=None, churn_max=None
    ):
        """Append per-completion-token rows to ./logs.csv with a (step, row,
        token_pos) join key so route churn can be aligned to the importance
        ratio, entropy and advantage of the exact same token. churn_* are NaN on
        on-policy steps (no theta_old snapshot). This is the raw substrate for
        the RIFT figures (churn vs |r-1|, clip-rate vs entropy decile)."""
        if entropies is None:
            return
        mask = completion_mask.bool()
        if not mask.any():
            return
        b, c = completion_mask.shape
        device = completion_mask.device
        rows = torch.arange(b, device=device).unsqueeze(1).expand(b, c)
        poss = torch.arange(c, device=device).unsqueeze(0).expand(b, c)
        adv_tok = advantages.unsqueeze(1).expand(b, c)
        if churn_mean is None:
            churn_mean = torch.full((b, c), float("nan"), device=device)
            churn_max = torch.full((b, c), float("nan"), device=device)

        def sel(t):
            return t[mask].reshape(-1).tolist()

        row_, pos_ = sel(rows), sel(poss)
        r_, e_, a_ = sel(ratio), sel(entropies), sel(adv_tok)
        cm_, cx_ = sel(churn_mean), sel(churn_max)
        file_exists = os.path.exists("./logs.csv")
        with open("./logs.csv", "a", encoding="utf-8") as f:
            if not file_exists:
                f.write("step,row,token_pos,ratio,entropy,advantage,churn_mean,churn_max\n")
            step = self._step
            for ro, po, ri, ei, ai, cmi, cxi in zip(row_, pos_, r_, e_, a_, cm_, cx_):
                f.write(f"{step},{int(ro)},{int(po)},{ri},{ei},{ai},{cmi},{cxi}\n")

    def _counterfactual_logps(
        self, input_ids, attention_mask, image_batch, logits_to_keep, old_route_topk
    ):
        """Per-token completion log-probs under the OLD routes but CURRENT params:
        one no-grad forward with every MoE block forced to the theta_old top-k
        selection (the route-effect delta_t counterfactual).

        old_route_topk is (B, num_layers, C, k); prompt positions are padded with
        -1 so the blocks route them normally (identical in both forwards, so they
        cancel in delta). Returns (B, C) log-probs or None if shapes don't line up.
        """
        forcer = self._forcer
        if forcer is None or not forcer.blocks:
            return None
        B, nl, C, k = old_route_topk.shape
        if nl != len(forcer.blocks):
            return None
        P = input_ids.size(1) - C                              # prompt length
        if P < 0:
            return None
        pad = old_route_topk.new_full((B, nl, P, k), -1)
        full = torch.cat([pad, old_route_topk], dim=2)         # (B, num_layers, L, k)
        full = full.permute(1, 0, 2, 3).contiguous()           # (num_layers, B, L, k)
        # Micro-batch HERE rather than inside the logps helper: route forcing is
        # per-block over the whole batch (block._rift_force is (rows, L, k)), so
        # the forced-route tensor must be sliced in lockstep with the rows of
        # each chunk. full[:, s:e] keeps (num_layers, mb, L, k) aligned with
        # input_ids[s:e]. Routing is per-row independent, so concatenating the
        # per-chunk log-probs is identical to one whole-batch forced forward.
        mb = self._logps_micro_bs or B
        out = []
        for s in range(0, B, mb):
            e = s + mb
            img = None if image_batch is None else {
                "images": image_batch["images"][s:e],
                "image_input_idx": image_batch["image_input_idx"][s:e],
                "image_masks": image_batch["image_masks"][s:e],
            }
            with torch.no_grad(), forcer.force(full[:, s:e].contiguous()):
                lp, _ = self._get_per_token_logps_and_entropies(
                    self.model, input_ids[s:e], attention_mask[s:e], logits_to_keep,
                    compute_entropy=False, image_batch=img,
                )
            out.append(lp)
        return torch.cat(out, dim=0)

    def _log_route_effect(
        self, delta, param_effect, ratio, advantages, completion_mask, churn_mean,
        rewards=None,
    ):
        """Per-completion-token route-effect rows to ./route_effect.csv plus step
        aggregates to self._metrics. delta_t>0 means the current route raises the
        token's likelihood vs the old route; misalign = max(0, -A*delta) and the
        {A<0, delta>0} quadrant are the hypothesised collapse precursors (a route
        shift that makes a token on a bad trajectory more likely). `rewards` is
        the per-row raw reward (B,), logged so reward-collapse can be defined
        directly from this file (advantage is group-centred, so its mean is ~0)."""
        mask = completion_mask.bool()
        if not mask.any():
            return
        b, c = completion_mask.shape
        device = completion_mask.device
        adv_tok = advantages.unsqueeze(1).expand(b, c)
        a_delta = adv_tok * delta
        misalign = torch.clamp(-a_delta, min=0.0)
        bad_quad = (adv_tok < 0) & (delta > 0)
        if rewards is None:
            rewards = torch.full((b,), float("nan"), device=device)
        rew_tok = rewards.unsqueeze(1).expand(b, c)

        md = delta[mask]
        self._metrics["route_effect/reward_mean"].append(rewards.float().mean().item())
        self._metrics["route_effect/delta_mean"].append(md.mean().item())
        self._metrics["route_effect/delta_abs_mean"].append(md.abs().mean().item())
        self._metrics["route_effect/misalign_mean"].append(misalign[mask].mean().item())
        self._metrics["route_effect/bad_quadrant_frac"].append(
            (bad_quad & mask).sum().float().div(mask.sum().clamp_min(1)).item()
        )
        self._metrics["route_effect/bad_quadrant_misalign"].append(
            (misalign * bad_quad.float())[mask].mean().item()
        )

        if churn_mean is None:
            churn_mean = torch.full((b, c), float("nan"), device=device)
        pe = param_effect if param_effect is not None else torch.full((b, c), float("nan"), device=device)
        rows = torch.arange(b, device=device).unsqueeze(1).expand(b, c)
        poss = torch.arange(c, device=device).unsqueeze(0).expand(b, c)

        def sel(t):
            return t[mask].reshape(-1).tolist()

        cols = (
            sel(rows), sel(poss), sel(ratio), sel(adv_tok), sel(churn_mean),
            sel(delta), sel(pe), sel(a_delta), sel(misalign), sel(rew_tok),
        )
        file_exists = os.path.exists("./route_effect.csv")
        with open("./route_effect.csv", "a", encoding="utf-8") as f:
            if not file_exists:
                f.write(
                    "step,row,token_pos,ratio,advantage,churn_mean,"
                    "delta,param_effect,a_delta,misalign,reward\n"
                )
            step = self._step
            for ro, po, ri, ai, ci, di, pei, adi, mi, rwi in zip(*cols):
                f.write(
                    f"{step},{int(ro)},{int(po)},{ri},{ai},{ci},{di},{pei},{adi},{mi},{rwi}\n"
                )


# ---------------------------------------------------------------------------
# Pipeline.
# ---------------------------------------------------------------------------
class MolmoGRPOPipeline:
    """Top-level orchestrator: load the model, build the dataset, assemble the
    GRPOConfig, attach the RIFT instrumentation, run training, and clean up the
    hooks. `run()` is the single entry point used by `main()` and the Modal app.
    """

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
        """Execute the full training run end to end and persist the model.

        Loads MolmoE, matches the AMP flags to the loaded dtype, builds the
        dataset, constructs GRPOConfig (with the newer-TRL knobs attached
        post-construction), wires up the optional router-usage probe and the
        route-churn tracker, trains, saves, and removes all hooks in a finally
        block.
        """
        use_cuda = torch.cuda.is_available()
        if not use_cuda:
            logger.warning("CUDA not available; MolmoE will be extremely slow on CPU.")

        loader = MolmoLoader(self.model_config, use_cuda)
        model, processor = loader.load()

        # Match the trainer's AMP flags to the dtype actually loaded: bf16 on
        # A100 (sm_80+), fp16 on Turing. They are mutually exclusive.
        is_bf16 = loader.dtype == torch.bfloat16
        is_fp16 = loader.dtype == torch.float16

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
            fp16=is_fp16,
            bf16=is_bf16,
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
        grpo_config.track_route_churn = self.model_config.track_route_churn
        # Router architecture + auxiliary-loss knobs (read by the trainer).
        grpo_config.moe_variant = self.model_config.moe_variant
        grpo_config.measure_route_effect = self.model_config.measure_route_effect
        grpo_config.router_entropy_coef = tc.router_entropy_coef
        grpo_config.router_stability_coef = tc.router_stability_coef
        grpo_config.router_margin_coef = tc.router_margin_coef
        grpo_config.router_margin_target = tc.router_margin_target
        grpo_config.compute_penalty_coef = tc.compute_penalty_coef
        grpo_config.ae_recon_coef = tc.ae_recon_coef
        grpo_config.router_aux_coef = tc.router_aux_coef
        grpo_config.logps_micro_batch_size = tc.logps_micro_batch_size
        grpo_config.route_trust_region = tc.route_trust_region
        grpo_config.rtr_c_plus = tc.rtr_c_plus
        grpo_config.rtr_c_minus = tc.rtr_c_minus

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
            if getattr(trainer, "_churn", None) is not None:
                trainer._churn.remove()
            if getattr(trainer, "_reg", None) is not None:
                trainer._reg.remove()


def main() -> None:
    """Run the pipeline with default configs (used for `python molmoe_grpo_training.py`)."""
    MolmoGRPOPipeline().run()


if __name__ == "__main__":
    main()
