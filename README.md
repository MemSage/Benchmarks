# MemSage verified results

These are 78 real bugs from open-source ML software. Each one was reproduced on a pinned
environment and run under MemSage, and MemSage reported every one of them. The bugs come from
PyTorch, DeepSpeed, NCCL, SGLang, vLLM, Hugging Face transformers / PEFT / TRL, Megatron-LM,
Unsloth, Lightning, torchtune, verl, Lance, polars, PyO3 and others. Almost all of them were taken
from public issue reports. All but two bugs run beside a control that does not have it: the
upstream fix where one exists, or else a workaround or the comparison the report itself makes. For
all but three cases the bug's cost is measured by comparing the two without MemSage, so the cost is
established independently of MemSage. The exceptions are listed under
[How the results were obtained](#how-the-results-were-obtained).

## Results by category

| Category | Cases |
|---|---|
| [GPU peak memory](gpu-peak/README.md) | 23 |
| [GPU memory held by dead references](gpu-dead-references/README.md) | 7 |
| [Memory leaks and retention](memory-leaks/README.md) | 13 |
| [NCCL GPU memory](nccl-gpu-memory/README.md) | 5 |
| [Inference servers](inference-serving/README.md) | 9 |
| [RL training and rollout stacks](rl-training/README.md) | 3 |
| [Configuration: a requested setting silently not applied](configuration/README.md) | 10 |
| [Training step time](step-time/README.md) | 6 |
| [Correctness: wrong results or corrupted state](correctness/README.md) | 2 |
| **Total** | **78** |

Each category's page lists its applications in a table, with one file per case. Every case file
has two parts:

1. **Problem analysis:** the upstream report, the root cause, how the bug was reproduced, and, where
   both were measured, the bug against the control measured without MemSage.
2. **MemSage report:** how MemSage was run, then MemSage's own report for each mode that was run
   (`memsage run`, `memsage preflight`, or `memsage perf`), with the lines that identify the
   bug, and how the report leads to the cause and the fix.

In 12 cases the control was not run under MemSage, so false alarms on the fixed program were not
checked there, and 2 cases have no control; the case file says so and its category table marks it.

## How MemSage helps find the problem

MemSage is used in three ways:

- **`memsage run`** records a whole training or serving run. It reports the exact GPU peak, the
  phase and step the peak falls in, and the allocation sites holding the memory at that moment. It
  also judges whether host, GPU or native memory keeps growing.
- **`memsage preflight`** runs a few steps of a program and checks it. It flags leaks and names the
  object holding the memory. It also flags tensors kept alive by variables the code never reads
  again, memory owned by NCCL or CUDA graphs, settings that were requested but not applied, and
  RL engines that do not release GPU memory when they should.
- **`memsage perf`** explains why a training step is slower than it should be.

Some examples of what users see:

| Category | Example (full details in the case file) |
|---|---|
| GPU peak | Under ZeRO-3 with activation checkpointing, MemSage gave the exact peak, 2,939.4 MiB in backward. Its largest site was the ZeRO-3 gather, 1,536.0 MiB at `NoGatherHandle.__init__`: parameters re-gathered by the recompute and kept through backward (1,835.4 MiB with the fix). |
| Dead references | In minGPT, `preflight` named `logits` (785.3 MiB) at `trainer.py:97` in `Trainer.run`. The tensor is never read again but is held through backward at the step's peak, and the suggested fix is `del logits`. The control has no finding. |
| Leaks | In DeepSpeed ZeRO-3, CUDA memory grew 82.2 MiB per step. MemSage named the holder: the module-global dict `deepspeed.runtime.zero.linear.tensor_map`. |
| NCCL | For a one-rank communicator, `preflight` warned that 512.1 MiB was held by NCCL. It traced the memory to `sharedNetBuffersInit` (`transport/net.cc:656`) and named the fix; the fixed NCCL has no finding. |
| Inference | In vLLM, a stored `ImportError` keeps the `LLM` alive after `del llm`. MemSage reported 5,907.7 MiB of CUDA tensors held only through the traceback of exceptions cached by `warning_once`'s `lru_cache`. This case has no control and no run without MemSage. |
| RL | An SGLang rollout engine shares a GPU with its trainer. `preflight` warned that the engine held 24.9 GiB at every training step although it can release that memory; on the fixed control, the same check passes. |
| Configuration | A LoRA adapter loaded with `is_trainable=True` stays frozen. `preflight` reported that exactly that adapter's `lora_A` / `lora_B` weights are missing from the optimizer. |
| Step time | `memsage perf` named the `torch.cuda.empty_cache()` that the Hugging Face Trainer calls on every step (`trainer.py:3241`) in 3 of 3 bug runs, and in none of the control runs. |

## How the results were obtained

- **Reproduction first.** Each bug was first reproduced without MemSage, against its control, with
  exact byte counts or timings. Only then was MemSage run. Three cases are exceptions:
  [sglang-priority-label-cardinality-growth](inference-serving/sglang-priority-label-cardinality-growth.md)
  and [vllm-warning-once-exception-pins-llm](inference-serving/vllm-warning-once-exception-pins-llm.md)
  have no control and no measurement without MemSage, so their figures are MemSage's own; in
  [pyronova-cross-thread-tstate](memory-leaks/pyronova-cross-thread-tstate.md) the bug was measured
  without MemSage but the control only under it.
- **Real code.** The application code is the upstream release, or the commit before the fix,
  pinned with every dependency. Where a case differs from the original report (a smaller model,
  fewer steps, two ranks on one GPU), its file says so.
- **Hardware.** One NVIDIA RTX PRO 4500 Blackwell (32 GB) on Linux. Cases that need no GPU ran on
  the host CPU (an Intel Core Ultra 9 285K), and their files say "CPU only". PyTorch 2.8 to 2.14,
  CUDA 12.8 and 13.0, CPython 3.12 to 3.14.
- **MemSage version.** MemSage 1.0.0 development builds from October and November 2026. Each case
  file names the build and date of its run. Where a result came from a build before a change was
  merged, or where a control was run on an earlier build, the case file says so.
- **Only reported bugs.** This page lists only the bugs MemSage reports. Bugs it does not yet report
  are left out.

## Applications covered

PyTorch (core, `torch.compile` / Inductor, FSDP2, DTensor, CUDA graphs, caching allocator) ·
NVIDIA NCCL · DeepSpeed · Megatron-LM with TransformerEngine · NeMo-RL · Hugging Face
transformers, PEFT, TRL, datasets and diffusers · sentence-transformers · Axolotl · LlamaFactory ·
Unsloth · Liger Kernel · PyTorch Lightning · torchtune · TorchVision · torchmetrics · minGPT · verl ·
SGLang · vLLM · Harbor with mini-swe-agent · NVIDIA Warp · Awex · Lance · polars · PyO3 · Pyronova
