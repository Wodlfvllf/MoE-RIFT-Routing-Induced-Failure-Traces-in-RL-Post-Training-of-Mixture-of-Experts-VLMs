# Implementation Resources for MoE-RIFT

This document lists the open-source repositories and docs worth reading before implementing the first experiments for router-induced RL instability in MoE VLMs.

The main rule: start with a small, inspectable stack. You need router traces more than distributed throughput in the first month.

## Best Starting Stack

Use this stack for the first implementation:

```text
PyTorch + Transformers + TRL + Accelerate + Datasets + PEFT
```

Use `veRL`, `OpenRLHF`, or larger distributed stacks later, after you have a working router logger and at least one route-churn vs importance-ratio plot.

## Read First: Core RL Post-Training Stack

### 1. Hugging Face TRL

Repository:

- https://github.com/huggingface/trl

Docs:

- https://huggingface.co/docs/trl
- https://huggingface.co/docs/trl/main/en/grpo_trainer
- https://huggingface.co/docs/trl/main/en/ppo_trainer
- https://huggingface.co/docs/trl/main/en/rloo_trainer

Why read it:

- This is the most practical starting point for PPO/GRPO/RLOO-style experiments.
- It is easier to modify than a large distributed RL system.
- You can add custom metrics for importance ratios, route churn, router entropy, and expert load.

What to focus on:

- How rollouts are generated.
- Where old logprobs are stored.
- Where current logprobs are recomputed during the update.
- How KL, clipping, and rewards are logged.
- How custom reward functions are passed in.

First implementation target:

```text
Run a tiny GRPO/PPO-style text experiment and add custom ratio logging.
```

### 2. Hugging Face Transformers

Repository:

- https://github.com/huggingface/transformers

Docs:

- https://huggingface.co/docs/transformers

Useful model docs/source areas:

- Mixtral model implementation.
- Qwen MoE model implementation.
- Switch Transformers implementation.
- Any model class containing `router`, `gate`, `moe`, or `experts` modules.

Why read it:

- Your router instrumentation will be model-specific.
- You need to know where router logits are computed and how top-k expert IDs are selected.

What to focus on:

```python
for name, module in model.named_modules():
    lower = name.lower()
    if "router" in lower or "gate" in lower or "moe" in lower or "expert" in lower:
        print(name, type(module))
```

Your first technical milestone is to identify the exact module that outputs router logits.

### 3. Hugging Face Accelerate

Repository:

- https://github.com/huggingface/accelerate

Docs:

- https://huggingface.co/docs/accelerate

Why read it:

- Lets you move from single GPU to multi-GPU without rewriting everything.
- Works naturally with Transformers/TRL.

What to focus on:

- Launch configs.
- Mixed precision.
- Gradient accumulation.
- DeepSpeed/FSDP integration only after the single-GPU version works.

### 4. Hugging Face Datasets

Repository:

- https://github.com/huggingface/datasets

Docs:

- https://huggingface.co/docs/datasets

Why read it:

- You need small deterministic reward tasks.
- You want easy dataset slicing for cheap debug runs.

Good first tasks:

- GSM8K subset for text-only MoE diagnostics.
- ScienceQA image multiple choice for VLM.
- ChartQA or DocVQA exact-answer subsets for VLM.

### 5. PEFT

Repository:

- https://github.com/huggingface/peft

Docs:

- https://huggingface.co/docs/peft

Why read it:

- You may need LoRA/adapters if GPU memory is limited.
- You can test whether router instability appears when only adapters and routers are trained.

Important caution:

- If router parameters are frozen but LoRA adapters are trainable, you are testing expert/attention drift without router drift.
- If routers are trainable but most of the model is LoRA-tuned, you can isolate router effects more cleanly.

## Read Second: MoE Model Repositories

### 1. OLMoE

Repository:

- https://github.com/allenai/OLMoE

Hugging Face models:

- https://huggingface.co/allenai

Why read it:

- Good candidate for text-only MoE diagnostics.
- More realistic than a toy MoE, but still more approachable than very large MoE VLMs.

Use for:

```text
Stage 1: prove route churn correlates with ratio tails in text-only RL.
```

### 2. Qwen MoE Models

Repository:

- https://github.com/QwenLM/Qwen

Docs:

- https://qwen.readthedocs.io/

Hugging Face organization:

- https://huggingface.co/Qwen

Why read it:

- Qwen MoE variants are practical candidates for modern MoE experiments.
- Qwen VLM models are widely used, even when the specific VLM checkpoint is dense.

Use for:

- Text MoE diagnostic experiments.
- Studying model code patterns that may transfer to VLM setups.

### 3. Mixtral / Mistral Models

Repository:

- https://github.com/mistralai/mistral-inference

Hugging Face organization:

- https://huggingface.co/mistralai

Why read it:

- Mixtral is a canonical sparse MoE architecture.
- Good for understanding production-style top-k routing.

Caution:

- Mixtral-class models are often too large for quick early experiments unless you have strong GPU access.

### 4. DeepSeek MoE / DeepSeek-VL2

Repositories:

- https://github.com/deepseek-ai/DeepSeek-MoE
- https://github.com/deepseek-ai/DeepSeek-VL2

Why read it:

- DeepSeek-VL2 is one of the most relevant open MoE VLM directions to inspect.
- It is closer to the final research target than text-only MoE.

Use for:

```text
Stage 2: VLM MoE experiments after text-only instrumentation works.
```

Caution:

- Start by reading code and running inference. Do not start your first RL implementation here unless compute and dependencies are already smooth.

### 5. MoE-LLaVA

Repository:

- https://github.com/PKU-YuanGroup/MoE-LLaVA

Why read it:

- Directly relevant to MoE VLMs.
- Useful for understanding how vision-language components interact with MoE routing.

Use for:

- VLM-specific routing ideas.
- Inspecting multimodal token handling.

Caution:

- It may require more custom engineering than Transformers-native models.

## Read Third: VLM Training and Evaluation Repositories

### 1. LLaVA

Repository:

- https://github.com/haotian-liu/LLaVA

Why read it:

- Canonical VLM training and evaluation pipeline.
- Useful for prompt formatting, image preprocessing, and VQA-style evaluation.

Use for:

- Understanding VLM data flow.
- Reward/evaluation formatting.

### 2. LLaVA-NeXT

Repository:

- https://github.com/LLaVA-VL/LLaVA-NeXT

Why read it:

- More modern VLM infrastructure and evaluation practices.

Use for:

- Dataset formatting.
- Inference and evaluation patterns.

### 3. lmms-eval

Repository:

- https://github.com/EvolvingLMMs-Lab/lmms-eval

Why read it:

- Useful for VLM benchmark/evaluation code.
- Helps avoid writing messy evaluation scripts from scratch.

Use for:

- ScienceQA, ChartQA, DocVQA, VQA-style evaluation references.

### 4. VLMEvalKit

Repository:

- https://github.com/open-compass/VLMEvalKit

Why read it:

- Practical VLM evaluation harness.
- Useful once you need broader evaluation beyond your RL reward task.

Use later, not first.

## Read Later: Distributed RL Frameworks

### 1. veRL

Repository:

- https://github.com/volcengine/verl

Docs:

- https://verl.readthedocs.io/

Why read it:

- Strong candidate for scaling RL post-training after the first diagnostic experiments.
- Relevant if you need vLLM rollouts, larger models, and many GPUs.

When to use it:

- After route logging works in a simpler stack.
- After you know exactly which metrics to preserve.

Do not start here unless:

- You already have strong distributed training infrastructure.
- You are comfortable modifying internals to log router state.

### 2. OpenRLHF

Repository:

- https://github.com/OpenRLHF/OpenRLHF

Docs:

- https://openrlhf.readthedocs.io/

Why read it:

- Good reference for PPO/RLHF infrastructure.
- Useful for understanding large-scale policy/reference/reward model plumbing.

Use for:

- Later scale-up comparison.
- Infrastructure ideas.

### 3. DeepSpeed Chat

Repository:

- https://github.com/microsoft/DeepSpeedExamples/tree/master/applications/DeepSpeed-Chat

Docs:

- https://www.deepspeed.ai/

Why read it:

- Useful historical reference for RLHF systems and DeepSpeed training.

Use later, mostly as infrastructure reference.

## Useful Inference and Serving Repositories

### 1. vLLM

Repository:

- https://github.com/vllm-project/vllm

Docs:

- https://docs.vllm.ai/

Why read it:

- Important for high-throughput rollouts later.
- Many RL stacks use vLLM for generation.

Caution:

- It may hide internals you want to instrument.
- For early experiments, standard Transformers generation is easier.

### 2. SGLang

Repository:

- https://github.com/sgl-project/sglang

Docs:

- https://docs.sglang.ai/

Why read it:

- Useful for later large-scale rollout/inference pipelines.

Use later, not for the first diagnostic run.

## MoE Systems References

These are useful for understanding routing and expert execution, but not necessary for the first TRL experiment.

### 1. MegaBlocks

Repository:

- https://github.com/databricks/megablocks

Why read it:

- Important MoE systems implementation.
- Helps understand efficient sparse expert computation.

### 2. Tutel

Repository:

- https://github.com/microsoft/tutel

Why read it:

- Microsoft MoE optimization library.
- Useful background on routing and expert parallelism.

### 3. DeepSpeed MoE

Docs:

- https://www.deepspeed.ai/tutorials/mixture-of-experts/

Why read it:

- Useful for expert parallelism and large MoE training concepts.

Use later if scaling beyond one machine.

## Papers and Concepts to Keep Open While Implementing

Read these for conceptual grounding while building:

- PPO: clipped importance ratios and trust regions.
- GRPO / group-relative policy optimization: modern LLM RL objective behavior.
- GSPO: sequence-level policy optimization and importance-ratio instability.
- R3 / replay-routing style work: route replay and routing-induced instability ideas.
- Switch Transformers: sparse top-1 routing and load balancing.
- GShard: early large-scale sparse expert routing.
- ST-MoE: stabilizing MoE training.
- Mixtral technical reports: top-k expert routing in modern LLMs.

What to extract from papers:

- How ratios are defined.
- Where clipping fails.
- Whether instability is token-level, sequence-level, or route-level.
- What metrics are used before collapse.
- Whether routing decisions are treated as part of the policy or hidden computation.

## Recommended Reading Order

### Day 1: Understand the RL Loop

Read:

1. TRL GRPO docs.
2. TRL PPO docs.
3. One TRL example script.
4. Transformers generation docs.

Goal:

```text
Know exactly where rollout logprobs and current logprobs are computed.
```

### Day 2: Understand Router Internals

Read:

1. Transformers source for one MoE model.
2. Model config fields for number of experts and top-k.
3. Forward pass where router logits are produced.

Goal:

```text
Write a script that prints router module names and captures router logits for one forward pass.
```

### Day 3: Build First Logger

Implement:

1. Forward hooks for router logits.
2. Top-k expert ID extraction.
3. Router entropy.
4. Top-k margin.
5. Expert load histogram.

Goal:

```text
Run inference on 16 prompts and save router traces.
```

### Day 4: Add Ratio Logging

Implement:

1. Old logprobs from rollout.
2. Current logprobs during update.
3. `log_ratio = logprob_current - logprob_old`.
4. Ratio p95, p99, p99.9, max, and clip fraction.

Goal:

```text
Produce a ratio histogram before real RL training.
```

### Day 5: Combine Route Churn and Ratios

Implement:

1. Store old top-k routes during rollout.
2. Store new top-k routes during update.
3. Compute route churn.
4. Plot route churn vs absolute log ratio.

Goal:

```text
Make the first advisor-facing diagnostic plot.
```

## What I Would Clone Locally First

Clone these first:

```powershell
git clone https://github.com/huggingface/trl.git external/trl
git clone https://github.com/huggingface/transformers.git external/transformers
git clone https://github.com/huggingface/accelerate.git external/accelerate
git clone https://github.com/allenai/OLMoE.git external/OLMoE
```

Clone these later:

```powershell
git clone https://github.com/volcengine/verl.git external/verl
git clone https://github.com/OpenRLHF/OpenRLHF.git external/OpenRLHF
git clone https://github.com/deepseek-ai/DeepSeek-VL2.git external/DeepSeek-VL2
git clone https://github.com/PKU-YuanGroup/MoE-LLaVA.git external/MoE-LLaVA
git clone https://github.com/EvolvingLMMs-Lab/lmms-eval.git external/lmms-eval
```

Do not modify these external repos directly at first. Read them, run examples, and copy only the minimal ideas into your own experiment code.

## First Implementation Milestone

The first real milestone is not full RL training. It is this:

```text
Given a batch of prompts and generated completions, compute:

1. old token logprobs
2. current token logprobs
3. token-level log ratios
4. old router top-k IDs
5. current router top-k IDs
6. token-level route churn
7. scatter plot: route churn vs abs(log ratio)
```

Once this works, the RL algorithm becomes much easier to reason about.

## Suggested First Repo Structure

```text
MoE-RIFT/
  docs/
    implementation_resources.md
  external/
    trl/
    transformers/
    accelerate/
    OLMoE/
  src/
    router_trace.py
    ratio_metrics.py
    rewards.py
    data.py
    train_text_moe_rl.py
    analyze_traces.py
  configs/
    text_moe_debug.yaml
  outputs/
```

Keep the first version small. A clean 500-line prototype with excellent diagnostics is better than a large framework that cannot answer the research question.
