"""Modal Labs launcher for MolmoE-1B GRPO (RIFT) training on A100.

This wraps the existing `molmoe_grpo_training.py` pipeline and runs it on a
serverless A100-80GB. The training code itself is hardware-agnostic now: on
Ampere it auto-selects bf16 + (optionally) a faster attention kernel, which is
both faster and more numerically stable than the Turing fp16 path.

Usage (from this directory, with the Modal CLI installed + `modal token new`):

    pip install modal
    modal run modal_app.py                 # full A100 GRPO run
    modal run modal_app.py::smoke          # quick 5-step sanity run
    modal run modal_app.py::chartqa        # ChartQA small-slice run
    modal run modal_app.py::infer_smoke    # load + one generation only
    modal run modal_app.py::experiment --variant a4_esk   # one matrix variant
    modal run modal_app.py::route_effect   # baseline + delta_t collapse-precursor probe

Artifacts (./logs.csv, ./router_usage.csv, ./trl_grpo_molmoe_outputs) are
written into the persistent `molmoe-outputs` Volume and can be pulled with:

    modal volume get molmoe-outputs / ./modal_artifacts --force
"""

import modal

APP_NAME = "molmoe-grpo-rift"

# Persistent volumes: one caches HF downloads (model weights) so reruns are
# fast; the other stores training artifacts/checkpoints.
HF_CACHE = modal.Volume.from_name("molmoe-hf-cache", create_if_missing=True)
OUTPUTS = modal.Volume.from_name("molmoe-outputs", create_if_missing=True)

HF_CACHE_DIR = "/cache/huggingface"
OUTPUT_DIR = "/outputs"

# ---------------------------------------------------------------------------
# Container image: the pinned AllenAI/Molmo stack. transformers MUST stay at
# 4.46.3 (newer breaks Molmo's remote code). torch comes from the cu124 wheels.
# ---------------------------------------------------------------------------
image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "triton==3.1.0",
        index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "transformers==4.46.3",
        "tokenizers==0.20.3",
        "trl==0.15.2",
        "peft==0.13.2",
        "accelerate==1.1.1",
        "huggingface-hub==0.26.3",
        "datasets>=3.0,<3.2",
        "einops==0.8.0",
        "pillow==11.0.0",
        "numpy<2.0",
        "requests",
    )
    .env(
        {
            "HF_HOME": HF_CACHE_DIR,
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "TOKENIZERS_PARALLELISM": "false",
            # Big alternating fp32 logit spikes (grad + capture + counterfactual
            # forwards, V~152k) fragment the allocator; without this the pool
            # creeps full and a tiny alloc OOMs ~step 104 even with headroom.
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    # Ship the training module into the image so it is importable in-container.
    .add_local_python_source("molmoe_grpo_training", "moe_variants")
)

app = modal.App(APP_NAME, image=image)

# A100-80GB gives bf16 + headroom for larger groups. Bump to "H100" by changing
# this string if you have the quota and want it even faster.
GPU = "A100-80GB"
VOLUMES = {HF_CACHE_DIR: HF_CACHE, OUTPUT_DIR: OUTPUTS}
TIMEOUT = 60 * 60 * 4  # 4h ceiling


def _build_configs(max_steps: int):
    """A100-tuned configs. Imported lazily so this runs inside the container."""
    from molmoe_grpo_training import DatasetConfig, ModelConfig, TrainingConfig

    model_cfg = ModelConfig(
        # bf16 is auto-selected on A100; keep eager attention for guaranteed
        # Molmo compatibility. Try "sdpa" for more speed once a run is green;
        # the loader falls back to eager if Molmo rejects it.
        attn_implementation="eager",
        prefer_bf16=True,
        finetune_mode="lora",
        train_router=False,        # stable baseline; flip True for the RIFT ablation
        instrument_router=True,
    )
    dataset_cfg = DatasetConfig(
        train_split="train[:10%]",
    )
    train_cfg = TrainingConfig(
        output_dir="./trl_grpo_molmoe_outputs",
        learning_rate=1e-6,
        # A100-80GB can hold a bigger group. per_device must stay divisible by
        # num_generations because steps_per_generation (G) > 1.
        per_device_train_batch_size=4,
        num_generations=4,
        gradient_accumulation_steps=1,   # keep 1 for a clean off-policy signal
        num_iterations=2,                # mu (depth axis)
        steps_per_generation=2,          # G (breadth axis); 4 % 4 == 0 OK
        max_completion_length=256,
        max_steps=max_steps,
        logging_steps=1,
        save_steps=50,
        report_to="none",
        dataloader_num_workers=4,        # Linux can parallelise data loading
        dataloader_pin_memory=True,
    )
    return model_cfg, dataset_cfg, train_cfg


def _build_chartqa_configs(samples: int, max_steps: int):
    from molmoe_grpo_training import DatasetConfig, ModelConfig, TrainingConfig

    model_cfg, _dataset_cfg, train_cfg = _build_configs(max_steps)
    dataset_cfg = DatasetConfig(
        dataset_name="HuggingFaceM4/ChartQA",
        train_split=f"train[:{samples}]",
        image_column="image",
        question_column="query",
        answer_column="label",
        system_prompt=(
            "You are a careful chart reasoning assistant. Read the chart and answer "
            "the question. Put your reasoning between <think> and </think>, and the "
            "final short answer between <answer> and </answer>."
        ),
    )
    train_cfg.output_dir = "./trl_grpo_chartqa_outputs"
    train_cfg.run_name_prefix = "molmoe-1b-chartqa-grpo"
    train_cfg.per_device_train_batch_size = 8
    # Larger groups => fewer all-tie groups => fewer zero-advantage (zero-loss)
    # steps. per_device stays 8 completions (1 prompt x 8 gens), so no extra mem.
    train_cfg.num_generations = 8
    train_cfg.max_completion_length = 128
    train_cfg.max_steps = max_steps
    return model_cfg, dataset_cfg, train_cfg


def _run(max_steps: int) -> None:
    import os

    from molmoe_grpo_training import MolmoGRPOPipeline

    # All relative artifact paths (logs.csv, router_usage.csv, output_dir) land
    # in the persistent OUTPUTS volume.
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.chdir(OUTPUT_DIR)

    model_cfg, dataset_cfg, train_cfg = _build_configs(max_steps)
    MolmoGRPOPipeline(model_cfg, dataset_cfg, train_cfg).run()

    # Persist HF cache (downloaded weights) and artifacts.
    HF_CACHE.commit()
    OUTPUTS.commit()


def _run_chartqa(samples: int, max_steps: int) -> None:
    import os

    from molmoe_grpo_training import MolmoGRPOPipeline

    run_dir = os.path.join(OUTPUT_DIR, "chartqa")
    os.makedirs(run_dir, exist_ok=True)
    os.chdir(run_dir)
    for path in ("logs.csv", "router_usage.csv"):
        if os.path.exists(path):
            os.remove(path)

    model_cfg, dataset_cfg, train_cfg = _build_chartqa_configs(samples, max_steps)
    MolmoGRPOPipeline(model_cfg, dataset_cfg, train_cfg).run()

    HF_CACHE.commit()
    OUTPUTS.commit()


def _run_experiment(
    variant, samples, max_steps, kwargs_json,
    entropy_coef, stability_coef, margin_coef, compute_coef, recon_coef,
    measure_route_effect=False, lr=None, num_iterations=None, run_subdir=None,
    train_router=False, aux_coef=0.0, beta=None, lora_include_experts=False,
    logps_micro_batch_size=0,
    route_trust_region=False, rtr_c_plus=0.2, rtr_c_minus=0.02,
) -> None:
    import json
    import os

    from molmoe_grpo_training import MolmoGRPOPipeline

    model_cfg, dataset_cfg, train_cfg = _build_chartqa_configs(samples, max_steps)
    model_cfg.moe_variant = variant
    model_cfg.measure_route_effect = measure_route_effect
    model_cfg.train_router = train_router
    model_cfg.lora_include_experts = lora_include_experts
    if kwargs_json:
        model_cfg.moe_variant_kwargs = json.loads(kwargs_json)
    train_cfg.router_entropy_coef = entropy_coef
    train_cfg.router_stability_coef = stability_coef
    train_cfg.router_margin_coef = margin_coef
    train_cfg.compute_penalty_coef = compute_coef
    train_cfg.router_aux_coef = aux_coef
    train_cfg.logps_micro_batch_size = logps_micro_batch_size
    train_cfg.route_trust_region = route_trust_region
    train_cfg.rtr_c_plus = rtr_c_plus
    train_cfg.rtr_c_minus = rtr_c_minus
    # D1 only learns its per-expert autoencoders if the recon loss is on.
    if variant == "d1_autoencoder" and recon_coef == 0.0:
        recon_coef = 0.1
    train_cfg.ae_recon_coef = recon_coef
    # Optional overrides to push into a less-stable regime (route-effect probe).
    if lr is not None:
        train_cfg.learning_rate = lr
    if num_iterations is not None:
        train_cfg.num_iterations = num_iterations
    if beta is not None:
        train_cfg.beta = beta
    train_cfg.run_name_prefix = f"molmoe-1b-chartqa-{variant}"
    train_cfg.output_dir = "./out"

    # Each run writes its own logs.csv / route_effect.csv / router_usage.csv.
    run_dir = os.path.join(OUTPUT_DIR, "experiments", run_subdir or variant)
    os.makedirs(run_dir, exist_ok=True)
    os.chdir(run_dir)
    for path in ("logs.csv", "router_usage.csv", "route_effect.csv"):
        if os.path.exists(path):
            os.remove(path)

    MolmoGRPOPipeline(model_cfg, dataset_cfg, train_cfg).run()

    HF_CACHE.commit()
    OUTPUTS.commit()


@app.function(gpu=GPU, volumes=VOLUMES, timeout=TIMEOUT)
def train(max_steps: int = 50) -> None:
    """Full A100 GRPO run (default 50 optimizer steps)."""
    _run(max_steps)


@app.function(gpu=GPU, volumes=VOLUMES, timeout=60 * 30)
def smoke() -> None:
    """Quick 5-step sanity run to confirm the end-to-end loop on A100."""
    _run(max_steps=5)


@app.function(gpu=GPU, volumes=VOLUMES, timeout=TIMEOUT)
def chartqa(samples: int = 100, max_steps: int = 20) -> None:
    """Small ChartQA GRPO run for 100-500 sample ratio/churn calibration."""
    _run_chartqa(samples=samples, max_steps=max_steps)


@app.function(gpu=GPU, volumes=VOLUMES, timeout=TIMEOUT)
def route_effect(
    samples: int = 400, max_steps: int = 150, lr: float = 5e-6, mu: int = 4
) -> None:
    """Baseline GRPO with the route-effect (delta_t) probe ON, to test whether
    advantage-misaligned route shifts (A<0, delta>0) precede reward collapse.

    Writes route_effect.csv (per-token delta_t / a_delta / misalign + ratio /
    advantage / churn) and logs.csv under /outputs/experiments/route_effect/.
    Defaults push a less-stable regime (lr 5e-6, mu=4 off-policy reuse) so the
    precursor can actually appear within the step budget; lower lr/mu for a
    purely descriptive distribution run.

        modal run modal_app.py::route_effect --max-steps 200 --lr 1e-5
    """
    _run_experiment(
        "baseline", samples, max_steps, "", 0.0, 0.0, 0.0, 0.0, 0.0,
        measure_route_effect=True, lr=lr, num_iterations=mu, run_subdir="route_effect",
    )


@app.function(gpu=GPU, volumes=VOLUMES, timeout=TIMEOUT)
def route_effect_hot(
    samples: int = 400, max_steps: int = 400, lr: float = 3e-5, mu: int = 4,
    aux_coef: float = 0.01, beta: float = 0.0,
) -> None:
    """Router-TRAINING route-effect run designed to actually induce collapse.

    Trains the MoE gate as FULL parameters (no LoRA) plus attention AND expert
    LoRA, with the standard load-balancing aux loss (OLMoE coef 0.01) that
    practitioners use to keep a trained gate balanced. KL anchor off (beta=0)
    and a higher lr let routing drift -> the regime where the {A<0, delta>0}
    misaligned-shift precursor and reward collapse can appear. route_effect.csv
    now carries a `reward` column so collapse is defined directly from per-step
    reward. The log-prob forwards are micro-batched (size 2) so the full-vocab
    fp32 logits spike does not OOM the A100.

        modal run modal_app.py::route_effect_hot --max-steps 400 --lr 3e-5
    """
    _run_experiment(
        "baseline", samples, max_steps, "", 0.0, 0.0, 0.0, 0.0, 0.0,
        measure_route_effect=True, lr=lr, num_iterations=mu,
        run_subdir="route_effect_hot", train_router=True, aux_coef=aux_coef, beta=beta,
        lora_include_experts=True, logps_micro_batch_size=2,
    )


@app.function(gpu=GPU, volumes=VOLUMES, timeout=TIMEOUT)
def route_effect_fix(
    samples: int = 400, max_steps: int = 400, lr: float = 3e-5, mu: int = 4,
    aux_coef: float = 0.01, beta: float = 0.0,
    c_plus: float = 0.2, c_minus: float = 0.02,
) -> None:
    """Pillar-H FIX run: the same collapse-inducing regime as route_effect_hot,
    but with the one-sided route trust region (H.5) ON. The route slice delta_t
    of the importance ratio is clamped before the PPO surrogate -- generously
    when advantage>=0, tightly (c_minus) on delta_t>0 when advantage<0, the
    {A<0, delta>0} quadrant that drives collapse. measure_route_effect stays ON
    so route_effect.csv still logs the RAW bad_quadrant_misalign; success is
    collapse delayed/prevented at matched reward vs route_effect_hot. Writes
    under /outputs/experiments/route_effect_fix/.

        modal run modal_app.py::route_effect_fix --max-steps 400
    """
    _run_experiment(
        "baseline", samples, max_steps, "", 0.0, 0.0, 0.0, 0.0, 0.0,
        measure_route_effect=True, lr=lr, num_iterations=mu,
        run_subdir="route_effect_fix", train_router=True, aux_coef=aux_coef, beta=beta,
        lora_include_experts=True, logps_micro_batch_size=2,
        route_trust_region=True, rtr_c_plus=c_plus, rtr_c_minus=c_minus,
    )


@app.function(gpu=GPU, volumes=VOLUMES, timeout=TIMEOUT)
def experiment(
    variant: str = "baseline",
    samples: int = 200,
    max_steps: int = 30,
    kwargs_json: str = "",
    entropy_coef: float = 0.0,
    stability_coef: float = 0.0,
    margin_coef: float = 0.0,
    compute_coef: float = 0.0,
    recon_coef: float = 0.0,
) -> None:
    """Run one router/MoE experiment-matrix variant on ChartQA.

    Examples:
        modal run modal_app.py::experiment --variant a4_esk --kwargs-json '{"kernel_size": 4}'
        modal run modal_app.py::experiment --variant c2_threshold --kwargs-json '{"tau": 0.02}'
        modal run modal_app.py::experiment --variant baseline --entropy-coef 0.01   # Pillar E2
        modal run modal_app.py::experiment --variant c1_topp --compute-coef 0.001    # C4
    """
    _run_experiment(
        variant, samples, max_steps, kwargs_json,
        entropy_coef, stability_coef, margin_coef, compute_coef, recon_coef,
    )


@app.function(gpu=GPU, volumes=VOLUMES, timeout=60 * 20)
def infer_smoke() -> None:
    """Load MolmoE on A100 and run a single generation (no training)."""
    import torch
    from PIL import Image
    import requests
    from transformers import GenerationConfig

    from molmoe_grpo_training import ModelConfig, MolmoLoader

    loader = MolmoLoader(ModelConfig(attn_implementation="eager"), use_cuda=torch.cuda.is_available())
    model, processor = loader.load()
    print("Loaded dtype:", loader.dtype)

    url = "https://picsum.photos/id/237/536/354"
    image_in = Image.open(requests.get(url, stream=True).raw).convert("RGB")
    inputs = processor.process(images=[image_in], text="Describe this image in one sentence.")
    inputs = {k: v.to(model.device).unsqueeze(0) for k, v in inputs.items()}
    out = model.generate_from_batch(
        inputs,
        GenerationConfig(max_new_tokens=64, stop_strings="<|endoftext|>"),
        tokenizer=processor.tokenizer,
    )
    text = processor.tokenizer.decode(out[0, inputs["input_ids"].size(1):], skip_special_tokens=True)
    print("=== Generated ===\n", text.strip())
    HF_CACHE.commit()


@app.local_entrypoint()
def main(max_steps: int = 50):
    """`modal run modal_app.py` -> launches the full training run."""
    train.remote(max_steps=max_steps)
