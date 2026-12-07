# minGPT: `Trainer.run()` keeps the step's logits in a dead local

[← gpu-dead-references](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU memory held by dead references |
| Application | minGPT at `37baab71` (karpathy/minGPT, last commit 2023-01-08) |
| Upstream report | None. Code: [minGPT `mingpt/trainer.py` line 93](https://github.com/karpathy/minGPT/blob/37baab71b9abea1b76ab957409a1cc2fbfba8a26/mingpt/trainer.py#L93) |
| Fix / control | No upstream fix. The control is the one-line workaround `del logits` after the forward |
| MemSage status | Reported |

### Summary

minGPT's training loop binds the model's logits to a local and never reads it again. The local is
the tensor's last owner, so the full fp32 (batch, block, vocab) logits stay allocated through
backward, gradient clipping, the optimizer step and the next forward. In the reproduction that is
785 MiB on top of every step's peak: 4,636.3 MiB against 3,850.3 MiB with `del logits`, with
bit-identical losses. The memory is bounded (one logits tensor), not growing.

### Root cause

```python
# mingpt/trainer.py, Trainer.run() (karpathy/minGPT 37baab71)
logits, self.loss = model(x, y)

# backprop and update the parameters
model.zero_grad(set_to_none=True)
self.loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_norm_clip)
self.optimizer.step()
```

The loss does not need the logits: `GPT.forward` computes `F.cross_entropy(...)` on them, and
cross-entropy's log-softmax saves its output, not its input. Only the frame local `logits` keeps the
tensor alive, until the next `logits, self.loss = model(x, y)` rebinds the name.

### Reproduction

- minGPT's real `Trainer.run()` and `GPT`: `gpt-mini` (6 layers, 6 heads, n_embd 192) with GPT-2's
  vocabulary (50,257) and block size 512, minGPT's own AdamW groups and gradient clipping, batch 8,
  8 optimizer steps. The fp32 logits are 8 x 512 x 50,257 x 4 B = 823,410,688 B (785.3 MiB).
- Bug: the trainer as published. Control: the same source with `del logits` inserted after the
  forward line.
- Deviations: GPT-2's vocabulary and this model size instead of minGPT's examples; seeded random token
  ids instead of a text dataset; `num_workers=0` instead of minGPT's default 4 (the peaks are the same
  with workers).
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.14.1+cu130, Triton 3.8.0,
  CPython 3.12.15.

### Measured impact

Measured without MemSage; identical in every launch (3 per variant).

| | Bug | Control (`del logits`) |
|---|---|---|
| Peak allocated | 4,861,501,440 B (4,636.3 MiB) | 4,037,320,704 B (3,850.3 MiB) |
| Peak reserved | 5,298 MiB | 4,512 MiB |
| Allocated after every step | 1,250,759,168 B | 426,578,432 B |
| Final loss (step 8) | 10.862637519836426 | 10.862637519836426 |

Both differences are 824,180,736 B (786.0 MiB): the logits' 823,410,688 B in one allocator block.

### Limitations

- One model size, one batch, fp32, one host, one torch version.
- The control is a workaround; minGPT has no upstream fix.
- The runs were on a shared machine with other jobs on the GPU.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` names the dead `logits` (785.3 MiB) at `trainer.py:97` in
`Trainer.run`, held through backward of step 2 at the step's peak, and gives the fix: `del` the name
after its last use. `memsage run --torch` measures the peak exactly (4,636.3 MiB, in backward) and lists
the lm_head output as a 785.3 MiB call site; by design it does not judge whether a reference is dead.

### How it was run

`memsage run --torch` and `memsage preflight --torch` (default window, 5 steps) on the bug, one launch
each, 2026-11-22, through the case's runtime.

| | |
|---|---|
| MemSage build | a MemSage development build |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0; minGPT `37baab71` |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### memsage run report

`memsage run --torch` on the bug, 2026-11-22. The full rendered report; its first
two lines are a pin-memory hint that run mode prints before the report.

```text
preflight: [warn] pin_memory: pin_memory declared but no pages are locked (VmLck stayed 0): pinning silently degraded, the transfer speed-up did not happen
      -> raise RLIMIT_MEMLOCK (`ulimit -l unlimited` / `--ulimit memlock=-1`)
memsage · torch · overhead not measured   collector 10.8 ms CPU/s, peak RSS 53.9 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (no target process sample)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       1,975.1 MiB       highest resident memory of the training process
  DataLoader      pass              worst of 1 measured: DataLoader 1, 0 workers x unavailable prefetch x 0.062 MiB per
                                    batch; pin_memory degraded

GPU MEMORY
  GPU peak        4,636.3 MiB       highest allocated bytes observed during recorded step 2; includes the in-step
                                    maximum
  allocator peak  4,636.3 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   5,298.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  4,633.3 MiB       tracked requested bytes; step 2 in backward; steady 4,633.3 MiB in backward (steps
                                    2-3), 0 MiB; startup 4,433.0 MiB in backward; usage layer unavailable (baseline not
                                    yet active)
    ACTIVATION    2,772.2 MiB       60% of the peak
    INTERMEDIATE  1,570.5 MiB       34% of the peak
    OPTIMIZER_STATE
                  168.4 MiB         4% of the peak
    PARAMETER     84.2 MiB          2% of the peak
    call site     785.3 MiB         cross_entropy:3561 (torch) <- GPT.forward:278 <- Trainer.run:93 <- run:109;
                                    ACTIVATION; 17% of the peak; from B's peak, built from step 2
    call site     785.3 MiB         Linear.forward:134 (torch) <- GPT.forward:273 <- Trainer.run:93 <- run:109;
                                    ACTIVATION; 17% of the peak
    call site     785.3 MiB         LogSoftmaxBackward0 ← cross_entropy:3561 (torch) <- GPT.forward:278 <-
                                    Trainer.run:93 <- run:109; INTERMEDIATE; 17% of the peak
    call site     785.3 MiB         NllLossBackward0 ← Trainer.run:97 <- run:109 <- run:71; INTERMEDIATE; 17% of the
                                    peak
    call site     360.0 MiB         dropout:1497 (torch) <- CausalSelfAttention.forward:65 <- Block.forward:91 <-
                                    GPT.forward:271; ACTIVATION; 8% of the peak
    other sites   1,132.3 MiB       24% of the peak
  cuda:0 allocator at peak
                  5,298.0 MiB       reserved; read at the boundary after step 2; allocated 1,192.8 MiB, active 1,192.8
                                    MiB; pending free 0 MiB (freed, waiting for other streams); cached free 4,105.2 MiB:
                                    779.2 MiB in split blocks, 3,326.0 MiB other; outside the allocator unavailable (no
                                    target process sample)
  cuda:0 outside the allocator
                  unavailable (no target process sample)
                                    outside the allocator: not judged (no target process sample)
  cuda:0 outside the step
                  90.2 MiB          tracked requested bytes, not in the step peaks; setup 90.2 MiB; setup's call sites
                                    not known (step 1's recorded peak, 4,433.0 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 1,038 entries in 4 sequences (matched by order); step 1 -> 2 match
                                    confidence 74.3%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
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

- `GPU peak 4,636.3 MiB ... during recorded step 2`, and `step 2 in backward` in the phase row: the
  peak is in backward, where the logits should already be gone.
- `call site 785.3 MiB Linear.forward:134 (torch) <- GPT.forward:273 <- Trainer.run:93`: the lm_head
  output, created by the forward line that binds `logits`, still allocated at the peak.
- `NO SUSTAINED GROWTH` and no finding: run mode shows the tensor as an ordinary ACTIVATION site and
  does not say that it is dead.

### memsage preflight report

`memsage preflight --torch` on the bug, 2026-11-22. The full rendered output: the
interim per-step allocation sites, the snapshot report, then the checks.

```text
preflight: recording until the target exits, 5 optimizer steps, or 600 s without one (--steps N --seconds M waits longer)
MemSage WARNING: Correcting symbol for malloc from 0x421760 to 0x7aa9c64ad730
MemSage WARNING: Correcting symbol for free from 0x421c00 to 0x7aa9c64ade10
GPU preflight process-1653243-7f73d5f9e565: measured 
  Allocation sites (fixed window, process-wide allocator births):
    allocation sites measured for 5 steps; of the 5 kept in the record: 4 covered, 1 partial from arming, 0 not covered; 3 shown, 2 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
    note: coverage assumes memsage's allocator-history settings stayed in place between boundaries
    note: another thread allocating during a snapshot can move a block to the next step
    Step 1 (allocated since the recording started before the first optimizer step, still live at the step-1 optimizer post-hook, process-wide; partial from arming): 1,103.0 MiB in 239 blocks
      785.3 MiB  1 × 785.3 MiB  minGPT/mingpt/model.py:273 in forward
      169.6 MiB  158 blocks, most often 768 B (76 of them)  minGPT/mingpt/trainer.py:99 in run
      32.0 MiB  1 × 32.0 MiB  minGPT/mingpt/model.py:56 in forward
      4 B  1 × 4 B  minGPT/mingpt/model.py:278 in forward
      116.2 MiB  78 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Step 2 (allocated since the step-1 post-hook, still live at the step-2 optimizer post-hook, process-wide; covered): 869.5 MiB in 81 blocks
      785.3 MiB  1 × 785.3 MiB  minGPT/mingpt/model.py:273 in forward
      64 KiB  2 × 32 KiB  minGPT/mingpt/trainer.py:89 in run
      4 B  1 × 4 B  minGPT/mingpt/model.py:278 in forward
      84.2 MiB  77 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Step 3 (allocated since the step-2 post-hook, still live at the step-3 optimizer post-hook, process-wide; covered): 869.5 MiB in 81 blocks
      785.3 MiB  1 × 785.3 MiB  minGPT/mingpt/model.py:273 in forward
      64 KiB  2 × 32 KiB  minGPT/mingpt/trainer.py:89 in run
      4 B  1 × 4 B  minGPT/mingpt/model.py:278 in forward
      84.2 MiB  77 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Allocation sites, not holders: where the bytes were allocated, not what keeps them alive.
  GPU 0: peak 4,859,695,624 B; final 1,249,941,508 B
  4 more step comparisons in analysis.json (analysis.increments)
  Process native aggregate (all devices, not per device): CUDA allocations=3,857, frees=3,537, dropped=0, unmatched=0, incomplete=0; spool drops 0; budget exhausted False
  Live storage cut: not_collected
    Full inventory: <capture>/training/process-1653243-7f73d5f9e565/live-storage.json
  Limitation: Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
  Details: <capture>/training/process-1653243-7f73d5f9e565/analysis.json
  (reported while the target was still training; the final report is written when it exits)
memsage · torch preflight · snapshot · process-1653243-7f73d5f9e565 · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      4,634.6 MiB       tracked peak 4,634.6 MiB at step 2 in backward; by category below, from B's peak,
                                    built from step 2; the peak is the highest bytes at an analysed point on this
                                    device; devices are never summed
    ACTIVATION    2,772.2 MiB       60% of the tracked peak
    INTERMEDIATE  1,571.8 MiB       34% of the tracked peak
    OPTIMIZER_STATE
                  168.4 MiB         4% of the tracked peak
    PARAMETER     84.2 MiB          2% of the tracked peak
    call site     785.3 MiB         cross_entropy:3561 (torch) <- GPT.forward:278 <- Trainer.run:93 <- run:109;
                                    ACTIVATION; 17% of the tracked peak; from B's peak, built from step 2
    call site     785.3 MiB         Linear.forward:134 (torch) <- GPT.forward:273 <- Trainer.run:93 <- run:109;
                                    ACTIVATION; 17% of the tracked peak
    call site     785.3 MiB         LogSoftmaxBackward0 ← cross_entropy:3561 (torch) <- GPT.forward:278 <-
                                    Trainer.run:93 <- run:109; INTERMEDIATE; 17% of the tracked peak
    call site     785.3 MiB         NllLossBackward0 ← Trainer.run:97 <- run:109 <- run:71; INTERMEDIATE; 17% of the
                                    tracked peak
    call site     360.0 MiB         dropout:1497 (torch) <- CausalSelfAttention.forward:65 <- Block.forward:91 <-
                                    GPT.forward:271; ACTIVATION; 8% of the tracked peak
    other sites   1,133.5 MiB       24% of the tracked peak
  cuda:0 outside the step
                  90.2 MiB          tracked requested bytes, not in the step peaks; setup 90.2 MiB; setup's call sites
                                    not known (step 1's recorded peak, 4,433.0 MiB, is not setup's)

EVIDENCE  observed
  allocation site step 1 · minGPT/mingpt/model.py:273 in forward
                  785.3 MiB (partial: partial from arming)
                                    1 × 785.3 MiB; allocated since the recording started before the first optimizer
                                    step, still live at the step-1 optimizer post-hook, process-wide; partial from
                                    arming
  9 more recorded entries with --verbose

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
  Model bound automatically: GPT and AdamW (custom loop).
  [warn] GPU memory held only by dead Python references
      785.3 MiB is held only by locals the code does not read again, held through backward of step 2 (this call's peak 4,634.6 MiB, the step's peak):
  logits (785.3 MiB)  trainer.py:97 in Trainer.run, held until the function returns
      Checked over 5 steps (2.6 s).
      -> Delete the name after its last use (`del name`), or narrow its scope, for example by taking the loss inside a helper so the model's outputs die with it; the bytes then go back to the CUDA caching allocator before the peak. A lower point can move the peak to another moment, so the saving is an upper bound.
  [skip] GPU memory outside the PyTorch allocator
      GPU memory outside the PyTorch allocator could not be judged.
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 0.0 MiB (0 communicators in the registry; survival not judged: the ledger could not hook a family of driver calls, so it was not judged; NCCL was in use before MemSage activated, so a communicator initialization's outcome (live, or pending until its NCCL group ends) may be misread; this MemSage build does not track NCCL communicators' lifetimes, so communicator survival was not judged; a library loaded since the last check had not yet had its routes to ncclCommDestroy or ncclCommAbort checked, so communicator survival was not judged at that step), PyTorch other 0.0 MiB, libcublas.so.13 16.3 MiB.
      Checked over 5 steps (2.6 s).
      Not checked: GPU memory outside the PyTorch allocator — the ledger could not hook a family of driver calls, so it was not judged.
      Not checked: GPU memory outside the PyTorch allocator — NCCL was in use before MemSage activated, so a communicator initialization's outcome (live, or pending until its NCCL group ends) may be misread.
      Not checked: GPU memory outside the PyTorch allocator — this MemSage build does not track NCCL communicators' lifetimes, so communicator survival was not judged.
      Not checked: GPU memory outside the PyTorch allocator — a library loaded since the last check had not yet had its routes to ncclCommDestroy or ncclCommAbort checked, so communicator survival was not judged at that step.
      note: Each rank's evidence is in --json.
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (2.6 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 0.38 s per process); those steps ran with this memory freed
preflight advisory reports: <capture>
capture: 1 + 0 processes, 1248.9 MiB peak (root), complete; stopped at --steps 5
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `[warn] GPU memory held only by dead Python references`: `785.3 MiB is held only by locals the code
  does not read again, held through backward of step 2 (this call's peak 4,634.6 MiB, the step's peak)`.
- `logits (785.3 MiB)  trainer.py:97 in Trainer.run`: the variable and the line where it is still held
  (the `self.loss.backward()` call).
- ``-> Delete the name after its last use (`del name`)``: the fix.
- `785.3 MiB  1 × 785.3 MiB  minGPT/mingpt/model.py:273 in forward` in every step's allocation sites:
  one logits tensor per step is still live at the optimizer post-hook.

### memsage preflight report: rerun on main, 2026-12-05

`memsage preflight --torch` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-05; CPython 3.12.8, PyTorch 2.14.1+cu130, NVIDIA RTX PRO 4500 Blackwell. MemSage's console output as printed; the workload's own lines are cut (`[...]`). New since the run above: the warning "GPU memory held across a peak after its last use", which points at the same tensor as the dead-reference warning.

```text
[...]
preflight: WARN
  Model bound automatically: GPT and AdamW (custom loop).
  [warn] GPU memory held only by dead Python references
      785.3 MiB is held only by locals the code does not read again, held through backward of step 2 (this call's peak 4,634.6 MiB, the step's peak):
  logits (785.3 MiB)  trainer.py:97 in Trainer.run, held until the function returns
    last read or written by cross_entropy_loss in forward of step 2
  785.3 MiB of it idle across the step's peak; not saved for backward
      Checked over 5 steps (4.1 s).
      -> Delete the name after its last use (`del name`), or narrow its scope, for example by taking the loss inside a helper so the model's outputs die with it; the bytes then go back to the CUDA caching allocator before the peak. A lower point can move the peak to another moment, so the saving is an upper bound.
  [warn] GPU memory held across a peak after its last use
      785.3 MiB of GPU memory stayed allocated across the peak of step 2 (4,634.6 MiB) after its last observed use:
  785.3 MiB, last used by aten::cross_entropy_loss in the forward of step 2; its release was requested outside forward, backward and the optimizer step of step 3; held only by logits, trainer.py:97 in Trainer.run (dead references, B14); not saved for backward; allocated at model.py:273 in forward (aten::mm) (3 times)
      Checked over 5 steps (4.1 s).
      -> Release the tensor once it has been used for the last time: `del` the name that keeps it, let it go out of scope before the peak (for example by taking the loss inside a helper), or set it to None. MemSage's dead references check (B14) names the name when it can. The last use is the last one observed in eager PyTorch operations; a use inside a custom CUDA kernel is not seen, so check it before freeing earlier.
  [pass] GPU memory outside the PyTorch allocator
      No growth in GPU memory the ledger observed outside the PyTorch allocator (families: context, host, linear; 1 device(s) over 1 rank(s); IPC imports and VMM imports not judged: no such call observed), as of step 5.
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 0.0 MiB (0 communicators in the registry), libcublas.so.13 16.3 MiB.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 5 steps (4.2 s).
      note: IPC imports were not judged: no IPC call was observed in a process with a step window (workers that never bind, such as torch.multiprocessing children, are not observed).
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (4.2 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 0.36 s per process); those steps ran with this memory freed
preflight advisory reports: <capture>
```

### How MemSage points to the problem

The `preflight` warning names the variable (`logits`), the function and line where it is still held
(`Trainer.run`, `trainer.py:97`, the backward call), its size (785.3 MiB) and that it is held at the
step's peak. That points the user straight at the forward line that binds `logits` and never reads it
again, and the warning's own remedy, `del` after its last use, is the fix. The run report confirms the
size from the other side: a 785.3 MiB call site at `GPT.forward:273 <- Trainer.run:93` in the peak's
breakdown.
