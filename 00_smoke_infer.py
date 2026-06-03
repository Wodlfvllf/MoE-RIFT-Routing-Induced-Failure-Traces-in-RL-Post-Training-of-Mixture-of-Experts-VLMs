"""Standalone smoke test for MolmoE-1B-0924.

Run this FIRST, before any RL, to prove the pinned environment loads the model
and that `processor.process` + `model.generate_from_batch` work on your GPU.
If this passes, the dependency conflicts are resolved.

    python 00_smoke_infer.py
"""

import sys

import requests
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig

MODEL = "allenai/MolmoE-1B-0924"


def main() -> int:
    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    device_map = "cuda:0" if use_cuda else None
    if use_cuda:
        cap = torch.cuda.get_device_capability(0)
        print(f"GPU: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]}), dtype={dtype}")

    processor = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map=device_map,
        attn_implementation="eager",  # Turing has no flash-attn2
    )

    url = "https://picsum.photos/id/237/536/354"
    image = Image.open(requests.get(url, stream=True).raw).convert("RGB")

    inputs = processor.process(images=[image], text="Describe this image in one sentence.")
    inputs = {k: v.to(model.device).unsqueeze(0) for k, v in inputs.items()}
    print("processor.process keys:", {k: tuple(v.shape) for k, v in inputs.items()})

    output = model.generate_from_batch(
        inputs,
        GenerationConfig(max_new_tokens=80, stop_strings="<|endoftext|>"),
        tokenizer=processor.tokenizer,
    )
    generated = output[0, inputs["input_ids"].size(1):]
    text = processor.tokenizer.decode(generated, skip_special_tokens=True)
    print("\n=== Generated ===\n", text.strip())

    n_gate = sum(1 for n, _ in model.named_modules() if n.endswith("mlp.gate"))
    print(f"\nMoE gate modules found: {n_gate}")
    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
