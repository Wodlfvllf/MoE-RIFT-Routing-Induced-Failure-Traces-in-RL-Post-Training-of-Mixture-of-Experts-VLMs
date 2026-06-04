"""Standalone DeepSeek-VL2 + VERL runner entrypoint.

Phase 1 implementation goal:
1. Validate runtime pinning.
2. Validate CUDA/device visibility assumptions.
3. Load DeepSeek model + processor without modifying DeepSeek package files.
4. Execute an optional tiny smoke forward pass.
"""

from __future__ import annotations

import argparse
import ctypes
import logging
import os
import random
import subprocess
import sys
from pathlib import Path

import torch

from verl_runner.config import from_yaml
from verl_runner.deepseek_adapter import (
    DeepSeekLoadConfig,
    load_deepseek_model_and_processor,
    smoke_multimodal_forward,
    smoke_text_forward,
)
from verl_runner.runtime_stack import runtime_summary_text, validate_runtime_stack


logger = logging.getLogger("verl_deepseek_runner")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone DeepSeek + VERL runner")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/verl_deepseek_base.yaml",
        help="Path to YAML config",
    )
    parser.add_argument(
        "--skip-stack-validation",
        action="store_true",
        help="Skip strict package/runtime pin validation",
    )
    parser.add_argument(
        "--skip-smoke-forward",
        action="store_true",
        help="Skip tiny text-only model forward smoke check",
    )
    parser.add_argument(
        "--skip-multimodal-smoke-forward",
        action="store_true",
        help="Skip synthetic image+text multimodal forward smoke check",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Launch training even when config run.check_only is true",
    )
    return parser.parse_args()


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _validate_cuda(require_cuda: bool) -> None:
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by config but torch.cuda.is_available() is False")


def _validate_cuda_loader_stack() -> None:
    """Fail early when libcuda is not visible to dynamic loader in WSL."""
    if os.name != "posix":
        return
    if not torch.cuda.is_available():
        return

    try:
        ctypes.CDLL("libcuda.so")
    except OSError as exc:
        hint = (
            "CUDA device is visible to torch, but libcuda.so is not loadable by dynamic linker. "
            "On WSL run with: export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH"
        )
        raise RuntimeError(f"{hint}\nOriginal error: {exc}") from exc


def _launch_grpo_composer_training(cfg, repo_root: Path) -> None:
    composer_repo = Path(cfg.training.grpo_composer_repo)
    if not composer_repo.is_absolute():
        composer_repo = (repo_root / composer_repo).resolve()

    launcher = composer_repo / "scripts" / "train_local.py"
    if not launcher.exists():
        raise FileNotFoundError(f"grpo-composer launcher not found: {launcher}")

    command = [
        sys.executable,
        str(launcher),
        "--config",
        cfg.training.launcher_config,
        "--model",
        cfg.model.model_name,
        "--dataset-preset",
        cfg.training.dataset_preset,
        "--run-name",
        cfg.training.run_name,
        "--total-epochs",
        str(cfg.training.total_epochs),
        "--n-gpus-per-node",
        str(cfg.training.n_gpus_per_node),
    ]

    if cfg.training.train_files.strip():
        command.extend(["--train-files", cfg.training.train_files.strip()])
    if cfg.training.val_files.strip():
        command.extend(["--val-files", cfg.training.val_files.strip()])

    extra_overrides = cfg.training.extra_overrides.strip()
    if "actor_rollout_ref.model.path=" not in extra_overrides:
        model_override = f"++actor_rollout_ref.model.path={cfg.model.model_name}"
        extra_overrides = f"{extra_overrides} {model_override}".strip()

    if extra_overrides:
        command.extend(["--extra-overrides", extra_overrides])

    env = os.environ.copy()
    # Ensure both repositories are importable in launcher and Ray workers.
    existing_pythonpath = env.get("PYTHONPATH", "")
    extra_paths = [str(repo_root), str(composer_repo), str(repo_root / "DeepSeek-VL2")]
    env["PYTHONPATH"] = ":".join(extra_paths + ([existing_pythonpath] if existing_pythonpath else []))
    env.setdefault("TOKENIZERS_PARALLELISM", "false")

    logger.info("Launching VERL training via grpo-composer: %s", " ".join(command))
    subprocess.run(command, cwd=str(composer_repo), env=env, check=True)


def main() -> None:
    _setup_logging()
    args = parse_args()

    repo_root = Path(__file__).resolve().parent
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (repo_root / cfg_path).resolve()

    cfg = from_yaml(cfg_path)
    random.seed(cfg.run.seed)
    torch.manual_seed(cfg.run.seed)

    logger.info("Loaded config: %s", cfg_path)
    logger.info("Expected runtime: %s", runtime_summary_text())

    if cfg.runtime.validate_stack and not args.skip_stack_validation:
        validate_runtime_stack()
        logger.info("Runtime stack validation passed")
    else:
        logger.info("Runtime stack validation skipped")

    _validate_cuda(cfg.runtime.require_cuda)
    _validate_cuda_loader_stack()
    logger.info("CUDA available=%s device_count=%s", torch.cuda.is_available(), torch.cuda.device_count())

    load_cfg = DeepSeekLoadConfig(
        model_name=cfg.model.model_name,
        trust_remote_code=cfg.model.trust_remote_code,
        device_map=cfg.model.device_map,
        torch_dtype=cfg.model.torch_dtype,
    )
    model, processor, adapter = load_deepseek_model_and_processor(repo_root, load_cfg)
    logger.info(
        "DeepSeek load ok: model=%s tokenizer=%s",
        cfg.model.model_name,
        type(getattr(processor, "tokenizer", None)).__name__,
    )

    smoke_enabled = cfg.run.smoke_text_forward and not args.skip_smoke_forward
    if smoke_enabled:
        batch_size, vocab_size = smoke_text_forward(model, adapter)
        logger.info("Smoke forward ok: batch_size=%d vocab_size=%d", batch_size, vocab_size)
    else:
        logger.info("Smoke forward skipped")

    multimodal_smoke_enabled = (
        cfg.run.smoke_multimodal_forward and not args.skip_multimodal_smoke_forward
    )
    if multimodal_smoke_enabled:
        bsz, seq_len, vocab_size = smoke_multimodal_forward(model, processor)
        logger.info(
            "Multimodal smoke forward ok: batch_size=%d seq_len=%d vocab_size=%d",
            bsz,
            seq_len,
            vocab_size,
        )
    else:
        logger.info("Multimodal smoke forward skipped")

    if cfg.run.check_only and not args.train:
        logger.info("Check-only mode complete")
        return

    if cfg.training.launcher == "grpo_composer":
        _launch_grpo_composer_training(cfg, repo_root)
        return

    raise ValueError(
        f"Unsupported training.launcher '{cfg.training.launcher}'. "
        "Use 'grpo_composer'."
    )


if __name__ == "__main__":
    main()
