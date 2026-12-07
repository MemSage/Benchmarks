# Hugging Face `run_clm_no_trainer.py`: the dead `outputs` keeps the logits through backward

[← gpu-dead-references](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU memory held by dead references |
| Application | transformers v5.19.0, `examples/pytorch/language-modeling/run_clm_no_trainer.py` (loop unchanged from v4.46.3 to v5.19.0, the last release that ships the example), run on transformers 5.22.2 with Accelerate 1.15.0 |
| Upstream report | None. Code: [`run_clm_no_trainer.py` lines 635-645](https://github.com/huggingface/transformers/blob/v5.19.0/examples/pytorch/language-modeling/run_clm_no_trainer.py#L635-L645); `examples/` was removed by [huggingface/transformers#49357](https://github.com/huggingface/transformers/pull/49357) |
| Fix / control | No upstream fix. The control is the one-line workaround `del outputs` after `loss = outputs.loss` |
| MemSage status | Reported |

### Summary

The example's training loop reads `loss` from the model output and never reads `outputs` again, but the
local still owns the whole `ModelOutput`: its fp32 logits and, with GPT-2's default `use_cache=True`,
its `past_key_values`. The logits stay allocated through backward, the optimizer step and the next
forward. With GPT-2 at batch 2 x 1024 the peak is 5,279.0 MiB against 4,887.1 MiB with `del outputs`:
392.6 MiB of logits. The memory is bounded (one step's output), not growing.

### Root cause

```python
outputs = model(**batch)
loss = outputs.loss
...
accelerator.backward(loss)
optimizer.step()
```

Cross-entropy saves its log-softmax output for backward, not its input, so nothing but `outputs` owns
the logits during backward. The cache's keys and values are saved by attention for backward in both
variants, so they do not add to the difference at the peak; the dead cache costs memory only between
backward and the next forward.

### Reproduction

- The loop lines (635-645) of the pinned example, compiled unchanged at their own line numbers, run on
  the example's objects with its defaults: GPT-2 from `GPT2Config()` with random weights, fp32,
  `use_cache=True`; block size 1024; `Accelerator` without mixed precision; AdamW with the example's
  two parameter groups (lr 5e-5); linear schedule; 8 optimizer steps.
- Bug: the lines as published. Control: the same lines plus `del outputs`.
- Deviations: batch 2 instead of 8 (fits in about 6 GiB); random tokens instead of a tokenized dataset;
  the schedule runs over the case's 8 steps; no evaluation, checkpointing or progress bar; transformers
  5.22.2 does not ship the example, but its loop calls only `model(**batch)` and `outputs.loss`.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.14.1+cu130, Triton 3.8.0,
  transformers 5.22.2, Accelerate 1.15.0, CPython 3.12.15.

### Measured impact

Measured without MemSage; identical in every launch (3 per variant).

| | Bug | Control (`del outputs`) |
|---|---|---|
| Peak allocated | 5,535,424,000 B (5,279.0 MiB) | 5,124,505,088 B (4,887.1 MiB) |
| Peak requested, first reached | 5,525,683,212 B, step 2 backward | 5,113,977,868 B, step 2 backward |
| `outputs.logits` per step | 411,705,344 B (2 x 1024 x 50,257 x fp32) | same |
| `outputs.past_key_values` per step | 150,994,944 B | same |
| Allocated at the start of steps 2-8's forward | 2,126,033,408 B | 1,562,546,688 B |

The requested peaks differ by exactly 411,705,344 B, the logits. Between backward and the next
forward the bug holds 563,486,720 B more (logits plus cache), but that is not the step's peak.

### Limitations

- One model (GPT-2 small, random weights), batch 2 instead of the example's 8, fp32, one host, one
  torch version.
- The control is a workaround; transformers has no fix and no longer ships the example.
- The runs were on a shared machine; other cases used the GPU between launches.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` names the dead `outputs.logits` (392.6 MiB) at
`run_clm_no_trainer.py:642` in `train`, held through backward of step 2 at the step's peak, with the
fix `del`. `memsage run --torch` measures the peak exactly (5,279.0 MiB, in backward); by design it does
not judge whether a reference is dead, and no named call site in its report is the logits.

### How it was run

`memsage run --torch` and `memsage preflight --torch` (default window, 5 steps) on the bug, one launch
each, 2026-11-22, through the case's runtime.

| | |
|---|---|
| MemSage build | a MemSage development build |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0; transformers 5.22.2; Accelerate 1.15.0; the example from transformers v5.19.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### memsage run report

`memsage run --torch` on the bug, 2026-11-22. The full rendered report; a
transformers warning printed before it is left out.

```text
memsage · torch · overhead not measured   collector 11.2 ms CPU/s, peak RSS 53.8 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (reserved changing)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       1,825.1 MiB       highest resident memory of the training process
  DataLoader      pass              worst of 1 measured: DataLoader 2, 0 workers x unavailable prefetch x 0.047 MiB per
                                    batch

GPU MEMORY
  GPU peak        5,279.0 MiB       highest allocated bytes observed during recorded step 2; includes the in-step
                                    maximum
  allocator peak  5,279.0 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   5,566.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  5,269.7 MiB       tracked requested bytes; step 2 in backward; steady 5,269.7 MiB in backward (steps
                                    2-3), 0 MiB; startup 4,288.3 MiB in backward; usage layer unavailable (baseline not
                                    yet active)
    ACTIVATION    3,028.3 MiB       57% of the peak
    OPTIMIZER_STATE
                  949.4 MiB         18% of the peak
    INTERMEDIATE  785.3 MiB         15% of the peak
    PARAMETER     474.7 MiB         9% of the peak
    call site     1,152.0 MiB       NewGELUActivation.forward:66 <- GPT2MLP.forward:240 <- GPT2Block.forward:305;
                                    ACTIVATION; 22% of the peak; from B's peak, built from step 2
    call site     474.7 MiB         Adam._init_group:178 (torch) <- AcceleratedOptimizer.step:186 <- train:643 <-
                                    run:195; OPTIMIZER_STATE; 9% of the peak
    call site     474.7 MiB         Adam._init_group:182 (torch) <- AcceleratedOptimizer.step:186 <- train:643 <-
                                    run:195; OPTIMIZER_STATE; 9% of the peak
    call site     474.7 MiB         PreTrainedModel.to:3710 <- Accelerator.prepare_model:1881 <-
                                    Accelerator._prepare_one:1404; PARAMETER; 9% of the peak
    call site     392.6 MiB         cross_entropy:3561 (torch) <- fixed_cross_entropy:42 <- ForCausalLMLoss:72 <-
                                    GPT2LMHeadModel.fo; ACTIVATION; 7% of the peak
    other sites   2,301.0 MiB       44% of the peak
  cuda:0 allocator at peak
                  5,566.0 MiB       reserved; read at the boundary after step 2; allocated 2,510.2 MiB, active 2,510.2
                                    MiB; pending free 0 MiB (freed, waiting for other streams); cached free 3,055.8 MiB:
                                    831.8 MiB in split blocks, 2,224.0 MiB other; outside the PyTorch allocator ~328.0
                                    MiB (target-process NVML, sampled 0.0 s later)
  cuda:0 outside the allocator
                  unavailable (reserved changing)
                                    outside the allocator: not judged (reserved changing)
  cuda:0 outside the step
                  474.7 MiB         tracked requested bytes, not in the step peaks; setup 474.7 MiB; restore 474.7 MiB
                                    at step 1; setup's call sites not known (step 1's recorded peak, 4,288.3 MiB, is not
                                    setup's)
  GPU peak baseline
                  built             built at step 2: 1,685 entries in 3 sequences (matched by order); step 1 -> 2 match
                                    confidence 92.4%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch workload.py <same arguments>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  LEAK CHECK INCONCLUSIVE                                           ║
║     Evidence: no suspect found, but the run ended before a growth  ║
║               window could open                                    ║
╚════════════════════════════════════════════════════════════════════╝
Status: LEAK CHECK INCONCLUSIVE
```

Key lines:

- `GPU peak 5,279.0 MiB ... during recorded step 2`, `step 2 in backward`.
- The five named call sites are the GELU activations, AdamW state, the model's `.to()` and the loss's
  `cross_entropy:3561` (392.6 MiB); GPT-2's `lm_head`, which allocates the dead logits, is not among
  them, so the logits sit in `other sites 2,301.0 MiB`.
- `NO SUSTAINED GROWTH`, no finding.

### memsage preflight report

`memsage preflight --torch` on the bug, 2026-11-22. The full rendered output; the
workload's own warnings are cut (`[...]`).

```text
preflight: recording until the target exits, 5 optimizer steps, or 600 s without one (--steps N --seconds M waits longer)
MemSage WARNING: Correcting symbol for malloc from 0x421760 to 0x76ec3aaad730
MemSage WARNING: Correcting symbol for free from 0x421c00 to 0x76ec3aaade10
[...]
GPU preflight process-1675516-ea4236850d1e: measured 
  Allocation sites (fixed window, process-wide allocator births):
    allocation sites measured for 5 steps; of the 5 kept in the record: 4 covered, 1 partial from arming, 0 not covered; 3 shown, 2 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
    note: coverage assumes memsage's allocator-history settings stayed in place between boundaries
    note: another thread allocating during a snapshot can move a block to the next step
    Step 1 (allocated since the recording started before the first optimizer step, still live at the step-1 optimizer post-hook, process-wide; partial from arming): 2,024.7 MiB in 472 blocks
      949.4 MiB  296 blocks, most often 3 KiB (148 of them)  accelerate/optimizer.py:186 in step
      392.6 MiB  1 × 392.6 MiB  transformers/models/gpt2/modeling_gpt2.py:697 in forward
      72.0 MiB  12 × 6.0 MiB  transformers/cache_utils.py:135 in update
      72.0 MiB  12 × 6.0 MiB  transformers/cache_utils.py:136 in update
      32.0 MiB  2 blocks in 2 more sites
      506.7 MiB  149 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Step 2 (allocated since the step-1 post-hook, still live at the step-2 optimizer post-hook, process-wide; covered): 1,011.4 MiB in 177 blocks
      392.6 MiB  1 × 392.6 MiB  transformers/models/gpt2/modeling_gpt2.py:697 in forward
      72.0 MiB  12 × 6.0 MiB  transformers/cache_utils.py:135 in update
      72.0 MiB  12 × 6.0 MiB  transformers/cache_utils.py:136 in update
      48 KiB  3 × 16 KiB  accelerate/utils/operations.py:160 in send_to_device
      4 B  1 blocks in 1 more site
      474.7 MiB  148 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Step 3 (allocated since the step-2 post-hook, still live at the step-3 optimizer post-hook, process-wide; covered): 1,011.4 MiB in 177 blocks
      392.6 MiB  1 × 392.6 MiB  transformers/models/gpt2/modeling_gpt2.py:697 in forward
      72.0 MiB  12 × 6.0 MiB  transformers/cache_utils.py:135 in update
      72.0 MiB  12 × 6.0 MiB  transformers/cache_utils.py:136 in update
      48 KiB  3 × 16 KiB  accelerate/utils/operations.py:160 in send_to_device
      4 B  1 blocks in 1 more site
      474.7 MiB  148 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Allocation sites, not holders: where the bytes were allocated, not what keeps them alive.
  GPU 0: peak 5,525,683,212 B; final 2,620,895,236 B
  4 more step comparisons in analysis.json (analysis.increments)
  Process native aggregate (all devices, not per device): CUDA allocations=5,756, frees=5,133, dropped=0, unmatched=0, incomplete=0; spool drops 0; budget exhausted False
  Live storage cut: not_collected
    Full inventory: <capture>/training/process-1675516-ea4236850d1e/live-storage.json
  Limitation: Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
  Details: <capture>/training/process-1675516-ea4236850d1e/analysis.json
  (reported while the target was still training; the final report is written when it exits)
memsage · torch preflight · snapshot · process-1675516-ea4236850d1e · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      5,269.7 MiB       tracked peak 5,269.7 MiB at step 2 in backward; by category below, from B's peak,
                                    built from step 2; the peak is the highest bytes at an analysed point on this
                                    device; devices are never summed
    ACTIVATION    3,028.3 MiB       57% of the tracked peak
    OPTIMIZER_STATE
                  949.4 MiB         18% of the tracked peak
    INTERMEDIATE  785.3 MiB         15% of the tracked peak
    PARAMETER     474.7 MiB         9% of the tracked peak
    call site     1,152.0 MiB       NewGELUActivation.forward:66 <- GPT2MLP.forward:240 <- GPT2Block.forward:305;
                                    ACTIVATION; 22% of the tracked peak; from B's peak, built from step 2
    call site     474.7 MiB         Adam._init_group:178 (torch) <- AcceleratedOptimizer.step:186 <- train:643 <-
                                    run:195; OPTIMIZER_STATE; 9% of the tracked peak
    call site     474.7 MiB         Adam._init_group:182 (torch) <- AcceleratedOptimizer.step:186 <- train:643 <-
                                    run:195; OPTIMIZER_STATE; 9% of the tracked peak
    call site     474.7 MiB         PreTrainedModel.to:3710 <- Accelerator.prepare_model:1881 <-
                                    Accelerator._prepare_one:1404; PARAMETER; 9% of the tracked peak
    call site     392.6 MiB         cross_entropy:3561 (torch) <- fixed_cross_entropy:42 <- ForCausalLMLoss:72 <-
                                    GPT2LMHeadModel.fo; ACTIVATION; 7% of the tracked peak
    other sites   2,301.0 MiB       44% of the tracked peak
  cuda:0 outside the step
                  474.7 MiB         tracked requested bytes, not in the step peaks; setup 474.7 MiB; restore 474.7 MiB
                                    at step 1; setup's call sites not known (step 1's recorded peak, 4,288.3 MiB, is not
                                    setup's)

EVIDENCE  observed
  allocation site step 1 · accelerate/optimizer.py:186 in step
                  949.4 MiB (partial: partial from arming)
                                    296 blocks, most often 3 KiB (148 of them); allocated since the recording started
                                    before the first optimizer step, still live at the step-1 optimizer post-hook,
                                    process-wide; partial from arming
  11 more recorded entries with --verbose

COVERAGE
  allocation sites measured for 5 steps; of the 5 kept in the record: 4 covered, 1 partial from arming, 0 not covered; 3
  shown, 2 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
  lineage not collected (peak copies, copy checks, view pins, live storages); add --gpu-capture

NEXT
  → inspect the capture's detail
    memsage report <capture> --verbose
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch workload.py <same arguments>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <capture>/training
preflight: WARN
  Model bound automatically: GPT2LMHeadModel and AdamW (custom loop).
  [warn] GPU memory held only by dead Python references
      392.6 MiB is held only by locals the code does not read again, held through backward of step 2 (this call's peak 5,269.7 MiB, the step's peak):
  outputs.logits (392.6 MiB)  run_clm_no_trainer.py:642 in train, held until the function returns
      Checked over 5 steps (3.3 s).
      Not checked: dead references — some frames could not be analysed (a function that reads its locals by name, an escaped frame or an active tracer).
      -> Delete the name after its last use (`del name`), or narrow its scope, for example by taking the loss inside a helper so the model's outputs die with it; the bytes then go back to the CUDA caching allocator before the peak. A lower point can move the peak to another moment, so the saving is an upper bound.
  [skip] GPU memory outside the PyTorch allocator
      GPU memory outside the PyTorch allocator could not be judged.
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 0.0 MiB (0 communicators in the registry; survival not judged: the ledger could not hook a family of driver calls, so it was not judged; NCCL was in use before MemSage activated, so a communicator initialization's outcome (live, or pending until its NCCL group ends) may be misread; this MemSage build does not track NCCL communicators' lifetimes, so communicator survival was not judged; a library loaded since the last check had not yet had its routes to ncclCommDestroy or ncclCommAbort checked, so communicator survival was not judged at that step), PyTorch other 0.0 MiB, libcublas.so.13 16.3 MiB.
      Checked over 5 steps (3.3 s).
      Not checked: GPU memory outside the PyTorch allocator — the ledger could not hook a family of driver calls, so it was not judged.
      Not checked: GPU memory outside the PyTorch allocator — NCCL was in use before MemSage activated, so a communicator initialization's outcome (live, or pending until its NCCL group ends) may be misread.
      Not checked: GPU memory outside the PyTorch allocator — this MemSage build does not track NCCL communicators' lifetimes, so communicator survival was not judged.
      Not checked: GPU memory outside the PyTorch allocator — a library loaded since the last check had not yet had its routes to ncclCommDestroy or ncclCommAbort checked, so communicator survival was not judged at that step.
      note: Each rank's evidence is in --json.
  [skip] Parameters the optimizer never changed
      Whether the optimizers changed their parameters could not be decided.
      Checked over 5 steps (3.3 s).
      Not checked: parameter updates — the optimizer stepped with a closure, which recomputes gradients after they were read.
      Not checked: parameter updates — no parameter was judged at any step.
      note: Each process's evidence is in --json.
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (3.3 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 0.64 s per process); those steps ran with this memory freed
preflight advisory reports: <capture>
capture: 1 + 0 processes, 924.3 MiB peak (root), complete; stopped at --steps 5
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `[warn] GPU memory held only by dead Python references`: `392.6 MiB ... held through backward of
  step 2 (this call's peak 5,269.7 MiB, the step's peak)`.
- `outputs.logits (392.6 MiB)  run_clm_no_trainer.py:642 in train`: the container path through the
  `ModelOutput` held by `outputs`.
- ``-> Delete the name after its last use (`del name`)``: the fix.
- `Not checked: dead references — some frames could not be analysed`: the check's coverage was partial,
  but it still reached this frame.

### memsage preflight report: rerun on main, 2026-12-05

`memsage preflight --torch` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-05; CPython 3.12.15, PyTorch 2.14.1+cu130, NVIDIA RTX PRO 4500 Blackwell. MemSage's console output as printed; the workload's own lines are cut (`[...]`). New since the run above: the warning "GPU memory held across a peak after its last use", which points at the same tensor as the dead-reference warning.

```text
[...]
preflight: WARN
  Model bound automatically: GPT2LMHeadModel and AdamW (custom loop).
  [warn] GPU memory held only by dead Python references
      392.6 MiB is held only by locals the code does not read again, held through backward of step 2 (this call's peak 5,269.7 MiB, the step's peak):
  outputs.logits (392.6 MiB)  run_clm_no_trainer.py:642 in train, held until the function returns
    last read or written by cross_entropy_loss in forward of step 2
  392.6 MiB of it idle across the step's peak; not saved for backward
      Checked over 5 steps (6.5 s).
      Not checked: dead references — some frames could not be analysed (a function that reads its locals by name, an escaped frame or an active tracer).
      -> Delete the name after its last use (`del name`), or narrow its scope, for example by taking the loss inside a helper so the model's outputs die with it; the bytes then go back to the CUDA caching allocator before the peak. A lower point can move the peak to another moment, so the saving is an upper bound.
  [warn] GPU memory held across a peak after its last use
      392.6 MiB of GPU memory stayed allocated across the peak of step 4 (5,269.7 MiB) after its last observed use:
  392.6 MiB, last used by aten::cross_entropy_loss in the forward of step 4; its release was requested outside forward, backward and the optimizer step of step 5; held only by outputs.logits, run_clm_no_trainer.py:642 in train (dead references, B14); not saved for backward; allocated at modeling_gpt2.py:697 in forward (aten::mm) (3 times)
      Checked over 5 steps (6.5 s).
      Not checked: storage lifetimes — the search for what holds a storage reached one of its limits, so some holders may not be named.
      -> Release the tensor once it has been used for the last time: `del` the name that keeps it, let it go out of scope before the peak (for example by taking the loss inside a helper), or set it to None. MemSage's dead references check (B14) names the name when it can. The last use is the last one observed in eager PyTorch operations; a use inside a custom CUDA kernel is not seen, so check it before freeing earlier.
  [pass] GPU memory outside the PyTorch allocator
      No growth in GPU memory the ledger observed outside the PyTorch allocator (families: context, host, linear; 1 device(s) over 1 rank(s); IPC imports and VMM imports not judged: no such call observed), as of step 5.
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 0.0 MiB (0 communicators in the registry), libcublas.so.13 16.3 MiB.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 5 steps (6.5 s).
      note: IPC imports were not judged: no IPC call was observed in a process with a step window (workers that never bind, such as torch.multiprocessing children, are not observed).
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (6.5 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 0.58 s per process); those steps ran with this memory freed
  [skip] 1 check not decided (why: --json): Losses, gradients and parameter updates with no learning signal
preflight advisory reports: <capture>
```

### How MemSage points to the problem

The `preflight` warning names `outputs.logits` (392.6 MiB) at `run_clm_no_trainer.py:642` in `train`,
held through backward at the step's peak. The container path tells the user that it is the whole model
output, kept by `outputs` after `loss = outputs.loss`, that holds the logits, not the loss itself. The
remedy, `del` after the loss is read, is the one-line fix that lowers the peak by the logits' size. The
run report alone would not lead there: the logits have no call site of their own in it.
