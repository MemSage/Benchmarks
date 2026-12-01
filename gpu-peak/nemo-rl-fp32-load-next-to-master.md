# NeMo-RL: an fp32 model load next to AdamW doubles parameter and optimizer-state memory

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | NeMo-RL automodel backend (load-dtype pattern emulated), transformers 5.22.2, PyTorch 2.14.1+cu130 |
| Upstream report | [NVIDIA-NeMo/RL#2865](https://github.com/NVIDIA-NeMo/RL/issues/2865), open; no fix merged |
| Fix / control | None merged; candidate PRs NeMo-RL #3156 and #2888 change only the fp32-master-weights path, not plain AdamW. The control is the report's "modified to bf16 load" column |
| MemSage status | Reported |

### Summary

NeMo-RL's automodel backend hard-codes the model load dtype to fp32 and computes in bf16. With a plain
`torch.optim.AdamW`, the parameters, their gradients and both AdamW states are then fp32, each twice
its bf16 size, and the whole training step sits on top of that. On Qwen2.5-0.5B the peak is
14,082.1 MiB against 9,832.5 MiB with a bf16 load (ratio 1.43). This reproduction covers only the
plain-AdamW half of the report, not its TE `FusedAdam` master-weights claim.

### Root cause

The load dtype is fixed at fp32 in `nemo_rl/models/automodel/setup.py`, while compute runs in bf16.
Every parameter, gradient and AdamW state is therefore stored in fp32. Of the 4,249.6 MiB peak
difference, 2,964,197,376 B are the doubled parameters and states; the rest is the fp32 gradients
(+988,065,536 B) and autocast's bf16 weight copies. On the plain-AdamW path a bf16 load is not a safe
fix: small updates underflow in bf16 storage, which is why NeMo-RL keeps fp32 there.

### Reproduction

- `Qwen/Qwen2.5-0.5B` built from its config (random weights), trained for 8 steps on one fixed batch of
  2 x 1024 tokens with `labels = input_ids`, `torch.optim.AdamW(lr=1e-5)` (CUDA `foreach` default).
- Bug: fp32 load, bf16 compute under `torch.autocast`. Control: bf16 load, bf16 compute.
- Deviations: one GPU, no FSDP2, no NeMo-RL and no GRPO; the fp32-parameter, bf16-compute pattern is
  emulated with `torch.autocast`; a 0.5B model instead of the report's. The TE `FusedAdam` half is not
  covered (its TransformerEngine package was not built).
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB); torch 2.14.1+cu130, Triton 3.8.0,
  transformers 5.22.2, CPython 3.12.15.

### Measured impact

Measured without MemSage; identical peak bytes in every launch (3 per variant).

| | Bug (fp32 load) | Control (bf16 load) |
|---|---|---|
| Peak allocated | 14,766,137,856 B (14,082.1 MiB) | 10,310,074,368 B (9,832.5 MiB) |
| Peak reserved | 15,533,604,864 B (14,814.0 MiB) | 11,058,282,496 B (10,546.0 MiB) |
| Parameters | 1,976,131,072 B fp32 | 988,065,536 B bf16 |
| AdamW states | 3,952,262,144 B fp32 | 1,976,131,072 B bf16 |
| Allocated between steps 3-8 | 6,700,359,680 B | 3,710,205,440 B |
| Loss after 8 steps | 9.9021 | 11.6195 |

A contributor on the issue measured 9.310 against 4.697 GiB on an RTX 4090 with the same parameter and
state sizes.

### Limitations

- Only the plain-AdamW half of the report.
- The control is the report's comparison, not a fix: on this path the fp32 load is intended, and the
  bf16 control's loss falls more slowly.
- A random-weight 0.5B model, one GPU, one host, one torch version.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` measured the exact peak, 14,082.1 MiB, placed it in backward, and
listed as its largest sites the fp32 parameters and both Adam states, 1,884.6 MiB each: the three
tensors the fp32 load doubles. It does not show the load dtype and gives no warning about the peak.
It also prints `POTENTIAL MEMORY LEAK DETECTED` for host memory at `Linear.__init__` (model
construction), which is not this bug.

### How it was run

`memsage run --torch` on the bug, one launch, 2026-11-25, then `memsage report` on the capture.
`memsage preflight` was not run. An earlier verification on 2026-11-10 (build `95c86a8d`, three
launches) gave the same peak in backward, with both Adam states as one 3,769.2 MiB site at the
`optimizer.step()` line.

| | |
|---|---|
| MemSage build | `30fe9325` (1.0.0, MemScope analysis and deep provider) |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | transformers 5.22.2, Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

`memsage run --torch` on build `30fe9325`, launched 2026-11-25; the text is `memsage report --color never <capture>` on that capture (paths shortened).

```text
memsage · torch · overhead not measured   collector 21.9 ms CPU/s, peak RSS 78.8 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (reserved changing)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       3,403.6 MiB       highest resident memory of the training process

GPU MEMORY
  GPU peak        14,082.1 MiB      highest allocated bytes observed during recorded step 2; includes the in-step
                                    maximum
  allocator peak  14,082.1 MiB      the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   14,814.0 MiB      allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  13,991.4 MiB      tracked requested bytes; step 2 in backward; steady 13,991.4 MiB in backward (steps
                                    2-3), 0 MiB; startup 10,190.3 MiB in backward; batches during step 2 unknown (no
                                    batch from a DataLoader was seen); usage layer unavailable (baseline not yet active)
    ACTIVATION    5,931.7 MiB       42% of the peak
    OPTIMIZER_STATE
                  3,769.2 MiB       27% of the peak
    INTERMEDIATE  2,374.0 MiB       17% of the peak
    PARAMETER     1,884.6 MiB       13% of the peak
    call site     1,884.6 MiB       PreTrainedModel.cuda:3649 <- run:60 <- run:71; PARAMETER; 13% of the peak; from B's
                                    peak, built from step 2
    call site     1,884.6 MiB       Adam._init_group:178 (torch) <- run:75 <- run:71 <- main:115; OPTIMIZER_STATE; 13%
                                    of the peak
    call site     1,884.6 MiB       Adam._init_group:182 (torch) <- run:75 <- run:71 <- main:115; OPTIMIZER_STATE; 13%
                                    of the peak
    call site     1,678.5 MiB       Linear.forward:134 (torch) <- Qwen2MLP.forward:46 <- Qwen2DecoderLayer.forward:288
                                    <- GradientCh; ACTIVATION; 12% of the peak
    call site     1,187.0 MiB       cross_entropy:3561 (torch) <- fixed_cross_entropy:42 <- ForCausalLMLoss:72 <-
                                    Qwen2ForCausalLM.f; ACTIVATION; 8% of the peak
    other sites   5,472.2 MiB       39% of the peak
  cuda:0 allocator at peak
                  14,814.0 MiB      reserved; read at the boundary after step 2; allocated 8,289.9 MiB, active 8,289.9
                                    MiB; pending free 0 MiB (freed, waiting for other streams); cached free 6,524.1 MiB:
                                    3,250.1 MiB in split blocks, 3,274.0 MiB other; outside the allocator unavailable
                                    (readings inconsistent)
  cuda:0 outside the allocator
                  unavailable (reserved changing)
                                    outside the allocator: not judged (reserved changing)
  cuda:0 outside the step
                  9,010.3 MiB       tracked requested bytes, not in the step peaks; setup 9,010.3 MiB (until the first
                                    training signal; includes step 1's forward); at its end reading, 1,455.7 MiB of
                                    reserved memory gained while it was open was not allocated (1,455.7 MiB free cache;
                                    reserved 0 MiB -> 9,410.0 MiB, live back to 7,816.3 MiB): held by the allocator, not
                                    by the program; setup's call sites not known (step 1's recorded peak, 10,190.3 MiB,
                                    is not setup's)
  GPU peak baseline
                  built             built at step 2: 5,346 entries in 3 sequences (matched by order); step 1 -> 2 match
                                    confidence 81.8%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  ⚠  POTENTIAL MEMORY LEAK DETECTED (3 suspects)                    ║
║     Evidence: potential leak at Linear.__init__ (torch/nn/modules  ║
║               /linear.py:109)                                      ║
╚════════════════════════════════════════════════════════════════════╝
Suspect #1  [GROWING SITE]  Linear.__init__ (torch/nn/modules/linear.py:109)
  Evidence      : potential leak at Linear.__init__ (torch/nn/modules/linear.py:109); in 1 growth
                  window
  Window 1      : 166.2 MiB not freed of 166.2 MiB allocated; 100% of its
                  first-half bytes kept (cut: deadline)
  Native stack  : c10::alloc_cpum in libc10.so <-
                  c10::DefaultCPUAllocator::allocatem in libc10.so <-
                  at::detail::empty_generic(c10::ArrayRef<long>,
                  c10::Allocator*, c10::DispatchKeySet, c10::ScalarType,
                  std::optional<c10::MemoryFormat>) in libtorch_cpu.so <-
                  at::detail::empty_cpu(c10::ArrayRef<long>, c10::ScalarType,
                  bool, std::optional<c10::MemoryFormat>) in libtorch_cpu.so
                  (largest allocation)
Suspect #2  [GROWING SITE]  Linear.__init__ (torch/nn/modules/linear.py:109)
  Evidence      : potential leak at Linear.__init__ (torch/nn/modules/linear.py:109); in 1 growth
                  window
  Window 1      : 166.2 MiB not freed of 166.2 MiB allocated; 100% of its
                  first-half bytes kept (cut: deadline)
  Native stack  : c10::alloc_cpum in libc10.so <-
                  c10::DefaultCPUAllocator::allocatem in libc10.so <-
                  at::detail::empty_generic(c10::ArrayRef<long>,
                  c10::Allocator*, c10::DispatchKeySet, c10::ScalarType,
                  std::optional<c10::MemoryFormat>) in libtorch_cpu.so <-
                  at::detail::empty_cpu(c10::ArrayRef<long>, c10::ScalarType,
                  bool, std::optional<c10::MemoryFormat>) in libtorch_cpu.so
                  (largest allocation)
Suspect #3  [GROWING SITE]  Linear.__init__ (torch/nn/modules/linear.py:109)
  Evidence      : potential leak at Linear.__init__ (torch/nn/modules/linear.py:109); in 1 growth
                  window
  Window 1      : 149.6 MiB not freed of 149.6 MiB allocated; 100% of its
                  first-half bytes kept (cut: deadline)
  Native stack  : c10::alloc_cpum in libc10.so <-
                  c10::DefaultCPUAllocator::allocatem in libc10.so <-
                  at::detail::empty_generic(c10::ArrayRef<long>,
                  c10::Allocator*, c10::DispatchKeySet, c10::ScalarType,
                  std::optional<c10::MemoryFormat>) in libtorch_cpu.so <-
                  at::detail::empty_cpu(c10::ArrayRef<long>, c10::ScalarType,
                  bool, std::optional<c10::MemoryFormat>) in libtorch_cpu.so
                  (largest allocation)
Status: POTENTIAL MEMORY LEAK DETECTED (3 suspects)
```

Key lines:

- `GPU peak        14,082.1 MiB`: the exact peak, `step 2 in backward`.
- `call site     1,884.6 MiB       PreTrainedModel.cuda:3649 ... PARAMETER`: the model's parameters, 4 bytes per element for a 0.5B-parameter model, so fp32.
- `call site     1,884.6 MiB       Adam._init_group:178` and `Adam._init_group:182`, `OPTIMIZER_STATE`: both Adam states, also fp32 and of the same size.
- `POTENTIAL MEMORY LEAK DETECTED (3 suspects)` at `Linear.__init__`: host memory kept by model construction, not this bug.

### memsage preflight report

Not run for this case.

### How MemSage points to the problem

The report lists the parameters and each Adam state as separate 1,884.6 MiB sites. For a 0.5B-parameter
model that size is 4 bytes per element, so a user can see that weights and optimizer states are held
in fp32 while the model computes in bf16. That leads to the load dtype chosen when the model is built,
and to the trade-off the issue discusses: load in bf16, or keep fp32 only where master weights need it.
