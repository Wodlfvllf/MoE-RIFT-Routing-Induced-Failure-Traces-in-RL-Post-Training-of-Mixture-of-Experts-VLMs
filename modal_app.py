"""Modal Labs launcher for MolmoE-1B GRPO (RIFT) training on A100.

This wraps the existing `molmoe_grpo_training.py` pipeline and runs it on a
serverless A100-80GB. The training code itself is hardware-agnostic now: on
Ampere it auto-selects bf16 + (optionally) a faster attention kernel, which is
both faster and more numerically stable than the Turing fp16 path.

Usage (from this directory, with the Modal CLI installed + `modal token new`):

    pip install modal
    modal run modal_app.py                 # full A100 GRPO run
    modal run modal_app.py::smoke          # quick 5-step sanity run
    modal run modal_app.py::infer_smoke    # load + one generation only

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
        }
    )
    # Ship the training module into the image so it is importable in-container.
    .add_local_python_source("molmoe_grpo_training")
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


@app.function(gpu=GPU, volumes=VOLUMES, timeout=TIMEOUT)
def train(max_steps: int = 50) -> None:
    """Full A100 GRPO run (default 50 optimizer steps)."""
    _run(max_steps)


@app.function(gpu=GPU, volumes=VOLUMES, timeout=60 * 30)
def smoke() -> None:
    """Quick 5-step sanity run to confirm the end-to-end loop on A100."""
    _run(max_steps=5)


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
