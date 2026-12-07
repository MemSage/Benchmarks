# MemSage Verified Results

These are 93 real bugs from open-source ML software. Each one was reproduced on a pinned
environment and run under MemSage, and for all but one of them MemSage's report shows the problem, either as a warning or as the memory and the code that holds it; each case file gives its status (Detected, Reported or Attributed). The exception, a new bug found from MemSage's capture data rather than from a warning, is marked as not detected. The bugs come from
PyTorch, DeepSpeed, NCCL, SGLang, vLLM, Hugging Face transformers / PEFT / TRL, Megatron-LM,
Unsloth, Lightning, torchtune, verl, Lance, polars, PyO3 and others. Almost all of them were taken
from public issue reports; [ten](new-bugs/README.md) were reported upstream by us after MemSage found them, nine of them new and one a known bug that its fix did not cover. 

## Results by category

| Category | Cases |
|---|---|
| [GPU peak memory](gpu-peak/README.md) | 23 |
| [GPU memory held by dead references](gpu-dead-references/README.md) | 7 |
| [Memory leaks and retention](memory-leaks/README.md) | 13 |
| [NCCL GPU memory](nccl-gpu-memory/README.md) | 5 |
| [Inference servers](inference-serving/README.md) | 9 |
| [RL training and rollout stacks](rl-training/README.md) | 3 |
| [Configuration: a requested setting silently not applied](configuration/README.md) | 16 |
| [Performance](performance/README.md) | 6 |
| [Correctness: wrong results or corrupted state](correctness/README.md) | 2 |
| [New bugs found by MemSage](new-bugs/README.md) | 10 |
| **Total** | **94** |

The FlexAttention fallback has a page under both Configuration and New bugs, so the 94 pages cover 93 bugs.

Each category's page lists its applications in a table, with one file per case. Every case file
has two parts:

1. **Problem analysis:** the upstream report, the root cause, how the bug was reproduced, and, where
   both were measured, the bug against the control measured without MemSage.
2. **MemSage report:** how MemSage was run, then MemSage's own report for each mode that was run
   (`memsage run`, `memsage preflight`, or `memsage perf`), with the lines that identify the
   bug, and how the report leads to the cause and the fix.

## How MemSage helps find the problem

MemSage is used in three ways:

- **`memsage run`** records a whole training or serving run. It reports the exact GPU peak, the
  phase and step the peak falls in, and the allocation sites holding the memory at that moment. It
  also judges whether host, GPU or native memory keeps growing.
- **`memsage preflight`** runs a few steps of a program and checks it. It flags leaks and names the
  object holding the memory. It also flags tensors kept alive by variables the code never reads
  again, memory owned by NCCL or CUDA graphs, FSDP2 parameters copied at unshard when the shard is
  already the whole parameter, settings that were requested but not applied, and RL engines that
  do not release GPU memory when they should.
- **`memsage perf`** explains why a training step is slower than it should be.

Some examples of what users see:

| Category | Example (full details in the case file) |
|---|---|
| GPU peak | Under ZeRO-3 with activation checkpointing, MemSage gave the exact peak, 2,939.4 MiB in backward. Its largest site was the ZeRO-3 gather, 1,536.0 MiB at `NoGatherHandle.__init__`: parameters re-gathered by the recompute and kept through backward (1,835.4 MiB with the fix). |
| Dead references | In minGPT, `preflight` named `logits` (785.3 MiB) at `trainer.py:97` in `Trainer.run`. The tensor is never read again but is held through backward at the step's peak, and the suggested fix is `del logits`. |
| Leaks | In DeepSpeed ZeRO-3, CUDA memory grew 82.2 MiB per step. MemSage named the holder: the module-global dict `deepspeed.runtime.zero.linear.tensor_map`. |
| NCCL | For a one-rank communicator, `preflight` warned that 512.1 MiB was held by NCCL. It traced the memory to `sharedNetBuffersInit` (`transport/net.cc:656`) and named the fix; the fixed NCCL has no finding. |
| Inference | In vLLM, a stored `ImportError` keeps the `LLM` alive after `del llm`. MemSage reported 5,907.7 MiB of CUDA tensors held only through the traceback of exceptions cached by `warning_once`'s `lru_cache`.  |
| RL | An SGLang rollout engine shares a GPU with its trainer. `preflight` warned that the engine held 24.9 GiB at every training step although it can release that memory; |
| Configuration | A LoRA adapter loaded with `is_trainable=True` stays frozen. `preflight` reported that exactly that adapter's `lora_A` / `lora_B` weights are missing from the optimizer. |
| Performance | `memsage perf` named the `torch.cuda.empty_cache()` that the Hugging Face Trainer calls on every step (`trainer.py:3241`) in 3 of 3 bug runs. |

## How the results were obtained

- **Reproduction first.** Each bug was first reproduced without MemSage, with
  exact byte counts or timings. Only then was MemSage run. 
- **Real code.** The application code is the upstream release, or the commit before the fix,
  pinned with every dependency. Where a case differs from the original report (a smaller model,
  fewer steps, two ranks on one GPU), its file says so.
- **Hardware.** One NVIDIA RTX PRO 4500 Blackwell (32 GB) on Linux. Cases that need no GPU ran on
  the host CPU (an Intel Core Ultra 9 285K), and their files say "CPU only". PyTorch 2.8 to 2.14,
  CUDA 12.8 and 13.0, CPython 3.12 to 3.14.

## Applications covered

PyTorch (core, `torch.compile` / Inductor, FSDP2, DTensor, CUDA graphs, caching allocator) ·
NVIDIA NCCL · DeepSpeed · Megatron-LM with TransformerEngine · NeMo-RL · Hugging Face
transformers, PEFT, TRL, datasets and diffusers · sentence-transformers · Axolotl · LlamaFactory ·
Unsloth · Liger Kernel · PyTorch Lightning · torchtune · TorchVision · torchmetrics · minGPT · verl ·
SGLang · vLLM · Harbor with mini-swe-agent · NVIDIA Warp · Awex · Lance · polars · PyO3 · Pyronova
