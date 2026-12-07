# torchtune: the training loop keeps its dead `logits` through backward

[← gpu-dead-references](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU memory held by dead references |
| Application | torchtune at `f0a15c55` (the parent of #1235), `recipes/full_finetune_single_device.py` |
| Upstream report | [pytorch/torchtune#1046](https://github.com/pytorch/torchtune/pull/1046) (merged 2024-06-04, LoRA distributed recipe) and [#1235](https://github.com/pytorch/torchtune/pull/1235) (merged 2024-07-28 as `8a98fbaa`), fixed |
| Fix / control | #1235's `del logits` right after the loss |
| MemSage status | Reported |

### Summary

torchtune's single-device full fine-tuning recipe never reads `logits` after computing the loss, but
the local still owns the fp32 (batch, seq - 1, vocab) tensor through `loss.backward()` and the
optimizer step. In the reproduction that is 500 MiB on top of the backward peak: 3,497.4 MiB against
2,997.4 MiB with the upstream `del logits`. The memory is bounded (one batch's logits), not growing.
A comment on #1235 reports "13GB less for 24k sequence len with QLoRA, bsz=1".

### Root cause

```python
logits = self._model(tokens, mask=mask, input_pos=input_pos)
logits = logits[..., :-1, :].contiguous()
labels = labels[..., 1:].contiguous()
logits = logits.transpose(1, 2)
loss = self._loss_fn(logits, labels)
...
loss.backward()
```

`CrossEntropyLoss` saves `log_softmax`'s output, not its input, so autograd does not need the logits.
Only the local keeps them, until the next batch's forward rebinds `logits`. Here that is
524,032,000 B (2 x 2047 x 32000 x 4).

### Reproduction

- The loop lines of `FullFinetuneRecipeSingleDevice.train()` at `f0a15c55`, run unchanged apart from
  indentation; the control adds #1235's lines (the patched file equals `8a98fbaa`'s byte for byte).
- Model: transformers' `LlamaForCausalLM` from a config (vocabulary 32,000, hidden 1024, 4 layers,
  8 heads, intermediate 2752, untied output, random weights, bf16, 221.5 MiB of parameters); a wrapper
  returns `.logits.float()`, as torchtune's decoder does.
- 8 batches of 2 x 2048 random tokens, `CrossEntropyLoss`, `torch.optim.AdamW` at lr 2e-5.
- Deviations: an HF Llama of about 116 M parameters instead of `llama2_7b`; random tokens instead of
  Alpaca; `AdamW` instead of `PagedAdamW`; current torch and transformers; torchtune itself is not
  installed (only the loop's own lines run, so variable lifetimes are upstream's).
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.14.1+cu130, transformers
  5.22.2, Triton 3.8.0, CPython 3.12.15.

### Measured impact

Measured without MemSage; identical in every launch (3 per variant).

| | Bug | Control (#1235) |
|---|---|---|
| Peak allocated | 3,667,276,288 B (3,497.4 MiB) | 3,142,988,288 B (2,997.4 MiB) |
| Peak requested, first reached | 3,658,774,876 B, step 2, backward | 3,134,742,876 B, step 2, backward |
| Peak reserved | 4,068,474,880 B | 3,544,186,880 B |
| Allocated after the run | 764,599,296 B | 764,599,296 B |

The difference is 524,288,000 B (500.0 MiB): the dead logits rounded up to the allocator's block.

### Limitations

- One model shape, one sequence length, one host, one torch version. The saving scales with
  batch x sequence x vocabulary; the 13 GB reported upstream came from a 24k sequence.
- Only the loop is upstream code; the model, data and optimizer are stand-ins.
- The losses differ slightly from step 2 on although the `del` changes nothing computed; the cause was
  not established.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` names the dead `logits` (499.8 MiB) in the recipe's training
loop (`scenario.py:142` in `Recipe.train_bug`), held through backward of step 2 at the step's peak,
with the fix `del`. `memsage run --torch` measures the peak exactly (3,497.4 MiB, in backward) and lists
the `.contiguous()` line that creates the logits as a 499.8 MiB call site; by design it does not judge
whether a reference is dead.

### How it was run

`memsage run --torch` and `memsage preflight --torch` (default window, 5 steps) on the bug, one launch
each, 2026-11-22, through the case's runtime.

| | |
|---|---|
| MemSage build | a MemSage development build |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0; transformers 5.22.2; torchtune `f0a15c55` (loop lines only) |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### memsage run report

`memsage run --torch` on the bug, 2026-11-22. The full rendered report.

```text
memsage · torch · overhead not measured   collector 8.9 ms CPU/s, peak RSS 54.0 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (no target process sample)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       2,063.3 MiB       highest resident memory of the training process

GPU MEMORY
  GPU peak        3,497.4 MiB       highest allocated bytes observed during recorded step 2; includes the in-step
                                    maximum
  allocator peak  3,497.4 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   3,880.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  3,489.3 MiB       tracked requested bytes; step 2 in backward; steady 3,489.3 MiB in backward (steps
                                    2-3), 0 MiB; startup 3,014.2 MiB in backward; usage layer unavailable (baseline not
                                    yet active)
    ACTIVATION    1,793.2 MiB       51% of the peak
    INTERMEDIATE  999.5 MiB         29% of the peak
    OPTIMIZER_STATE
                  443.0 MiB         13% of the peak
    PARAMETER     221.5 MiB         6% of the peak
    call site     499.8 MiB         Recipe.train_bug:133 <- run:233 <- run:71; ACTIVATION; 14% of the peak; from B's
                                    peak, built from step 2
    call site     499.8 MiB         cross_entropy:3561 (torch) <- Recipe.train_bug:137 <- run:233 <- run:71; ACTIVATION;
                                    14% of the peak
    call site     499.8 MiB         LogSoftmaxBackward0 ← cross_entropy:3561 (torch) <- Recipe.train_bug:137 <- run:233
                                    <- run:71; INTERMEDIATE; 14% of the peak
    call site     499.8 MiB         NllLoss2DBackward0 ← cross_entropy:3561 (torch) <- Recipe.train_bug:137 <- run:233
                                    <- run:71; INTERMEDIATE; 14% of the peak
    call site     221.5 MiB         PreTrainedModel.to:3710 <- run:229 <- run:71; PARAMETER; 6% of the peak
    other sites   1,268.7 MiB       36% of the peak
  cuda:0 allocator at peak
                  3,880.0 MiB       reserved; read at the boundary after step 2; allocated 1,456.4 MiB, active 1,456.4
                                    MiB; pending free 0 MiB (freed, waiting for other streams); cached free 2,423.6 MiB:
                                    537.6 MiB in split blocks, 1,886.0 MiB other; outside the allocator unavailable (no
                                    target process sample)
  cuda:0 outside the allocator
                  unavailable (no target process sample)
                                    outside the allocator: not judged (no target process sample)
  cuda:0 outside the step
                  2,514.5 MiB       tracked requested bytes, not in the step peaks; setup 2,514.5 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 3,014.2 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 729 entries in 3 sequences (matched by order); step 1 -> 2 match
                                    confidence 70.5%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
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

- `GPU peak 3,497.4 MiB ... during recorded step 2`, `step 2 in backward`: the peak is in backward.
- `call site 499.8 MiB Recipe.train_bug:133 <- run:233 <- run:71; ACTIVATION`: the `.contiguous()`
  line that creates `logits`, still allocated at the backward peak.
- `NO SUSTAINED GROWTH`, no finding: run mode labels the tensor ACTIVATION and does not say that it is
  dead.

### memsage preflight report

`memsage preflight --torch` on the bug, 2026-11-22. The full rendered output.

```text
preflight: recording until the target exits, 5 optimizer steps, or 600 s without one (--steps N --seconds M waits longer)
MemSage WARNING: Correcting symbol for malloc from 0x421760 to 0x7d5efa6ad730
MemSage WARNING: Correcting symbol for free from 0x421c00 to 0x7d5efa6ade10
GPU preflight process-1663083-d2c5f7fa1fb2: measured 
  Allocation sites (fixed window, process-wide allocator births):
    allocation sites measured for 5 steps; of the 5 kept in the record: 4 covered, 1 partial from arming, 0 not covered; 3 shown, 2 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
    note: coverage assumes memsage's allocator-history settings stayed in place between boundaries
    note: another thread allocating during a snapshot can move a block to the next step
    Step 1 (allocated since the recording started before the first optimizer step, still live at the step-1 optimizer post-hook, process-wide; partial from arming): 1,229.2 MiB in 127 blocks
      499.8 MiB  1 × 499.8 MiB  gpu-leak/torchtune-dead-logits-before-backward/scenario.py:133 in train_bug
      443.9 MiB  82 blocks, most often 2.0 MiB (32 of them)  gpu-leak/torchtune-dead-logits-before-backward/scenario.py:148 in train_bug
      32.0 MiB  1 × 32.0 MiB  transformers/models/llama/modeling_llama.py:243 in forward
      32 KiB  1 × 32 KiB  gpu-leak/torchtune-dead-logits-before-backward/scenario.py:134 in train_bug
      8 B  2 blocks in 2 more sites
      253.5 MiB  40 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Step 2 (allocated since the step-1 post-hook, still live at the step-2 optimizer post-hook, process-wide; covered): 721.3 MiB in 44 blocks
      499.8 MiB  1 × 499.8 MiB  gpu-leak/torchtune-dead-logits-before-backward/scenario.py:133 in train_bug
      32 KiB  1 × 32 KiB  gpu-leak/torchtune-dead-logits-before-backward/scenario.py:123 in train_bug
      32 KiB  1 × 32 KiB  gpu-leak/torchtune-dead-logits-before-backward/scenario.py:134 in train_bug
      4 B  1 × 4 B  gpu-leak/torchtune-dead-logits-before-backward/scenario.py:139 in train_bug
      4 B  1 blocks in 1 more site
      221.5 MiB  39 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Step 3 (allocated since the step-2 post-hook, still live at the step-3 optimizer post-hook, process-wide; covered): 721.3 MiB in 44 blocks
      499.8 MiB  1 × 499.8 MiB  gpu-leak/torchtune-dead-logits-before-backward/scenario.py:133 in train_bug
      32 KiB  1 × 32 KiB  gpu-leak/torchtune-dead-logits-before-backward/scenario.py:123 in train_bug
      32 KiB  1 × 32 KiB  gpu-leak/torchtune-dead-logits-before-backward/scenario.py:134 in train_bug
      4 B  1 × 4 B  gpu-leak/torchtune-dead-logits-before-backward/scenario.py:139 in train_bug
      4 B  1 blocks in 1 more site
      221.5 MiB  39 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Allocation sites, not holders: where the bytes were allocated, not what keeps them alive.
  GPU 0: peak 3,659,692,380 B; final 1,520,318,712 B
  4 more step comparisons in analysis.json (analysis.increments)
  Process native aggregate (all devices, not per device): CUDA allocations=2,969, frees=2,804, dropped=0, unmatched=0, incomplete=0; spool drops 0; budget exhausted False
  Live storage cut: not_collected
    Full inventory: <capture>/training/process-1663083-d2c5f7fa1fb2/live-storage.json
  Limitation: Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
  Details: <capture>/training/process-1663083-d2c5f7fa1fb2/analysis.json
  (reported while the target was still training; the final report is written when it exits)
memsage · torch preflight · snapshot · process-1663083-d2c5f7fa1fb2 · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      3,490.2 MiB       tracked peak 3,490.2 MiB at step 2 in backward; by category below, from B's peak,
                                    built from step 2; the peak is the highest bytes at an analysed point on this
                                    device; devices are never summed
    ACTIVATION    1,793.2 MiB       51% of the tracked peak
    INTERMEDIATE  1,000.4 MiB       29% of the tracked peak
    OPTIMIZER_STATE
                  443.0 MiB         13% of the tracked peak
    PARAMETER     221.5 MiB         6% of the tracked peak
    call site     499.8 MiB         Recipe.train_bug:133 <- run:233 <- run:71; ACTIVATION; 14% of the tracked peak; from
                                    B's peak, built from step 2
    call site     499.8 MiB         cross_entropy:3561 (torch) <- Recipe.train_bug:137 <- run:233 <- run:71; ACTIVATION;
                                    14% of the tracked peak
    call site     499.8 MiB         LogSoftmaxBackward0 ← cross_entropy:3561 (torch) <- Recipe.train_bug:137 <- run:233
                                    <- run:71; INTERMEDIATE; 14% of the tracked peak
    call site     499.8 MiB         NllLoss2DBackward0 ← cross_entropy:3561 (torch) <- Recipe.train_bug:137 <- run:233
                                    <- run:71; INTERMEDIATE; 14% of the tracked peak
    call site     221.5 MiB         PreTrainedModel.to:3710 <- run:229 <- run:71; PARAMETER; 6% of the tracked peak
    other sites   1,269.6 MiB       36% of the tracked peak
  cuda:0 outside the step
                  2,514.5 MiB       tracked requested bytes, not in the step peaks; setup 2,514.5 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 3,014.2 MiB, is not setup's)

EVIDENCE  observed
  allocation site step 1 · gpu-leak/torchtune-dead-logits-before-backward/scenario.py:133 in train_bug
                  499.8 MiB (partial: partial from arming)
                                    1 × 499.8 MiB; allocated since the recording started before the first optimizer
                                    step, still live at the step-1 optimizer post-hook, process-wide; partial from
                                    arming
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
  Model bound automatically: LlamaForCausalLM and AdamW (custom loop).
  [warn] GPU memory held only by dead Python references
      499.8 MiB is held only by locals the code does not read again, held through backward of step 2 (this call's peak 3,490.2 MiB, the step's peak):
  logits (499.8 MiB)  scenario.py:142 in Recipe.train_bug, held until the function returns
      Checked over 5 steps (3.1 s).
      -> Delete the name after its last use (`del name`), or narrow its scope, for example by taking the loss inside a helper so the model's outputs die with it; the bytes then go back to the CUDA caching allocator before the peak. A lower point can move the peak to another moment, so the saving is an upper bound.
  [skip] GPU memory outside the PyTorch allocator
      GPU memory outside the PyTorch allocator could not be judged.
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 0.0 MiB (0 communicators in the registry; survival not judged: the ledger could not hook a family of driver calls, so it was not judged; NCCL was in use before MemSage activated, so a communicator initialization's outcome (live, or pending until its NCCL group ends) may be misread; this MemSage build does not track NCCL communicators' lifetimes, so communicator survival was not judged; a library loaded since the last check had not yet had its routes to ncclCommDestroy or ncclCommAbort checked, so communicator survival was not judged at that step), PyTorch other 0.0 MiB, libcublas.so.13 16.3 MiB.
      Checked over 5 steps (3.1 s).
      Not checked: GPU memory outside the PyTorch allocator — the ledger could not hook a family of driver calls, so it was not judged.
      Not checked: GPU memory outside the PyTorch allocator — NCCL was in use before MemSage activated, so a communicator initialization's outcome (live, or pending until its NCCL group ends) may be misread.
      Not checked: GPU memory outside the PyTorch allocator — this MemSage build does not track NCCL communicators' lifetimes, so communicator survival was not judged.
      Not checked: GPU memory outside the PyTorch allocator — a library loaded since the last check had not yet had its routes to ncclCommDestroy or ncclCommAbort checked, so communicator survival was not judged at that step.
      note: Each rank's evidence is in --json.
  [skip] Parameters the optimizer never changed
      Whether the optimizers changed their parameters could not be decided.
      Checked over 5 steps (3.1 s).
      Not checked: parameter updates — no parameter was judged at any step.
      Not checked: parameter updates — some parameters had no sampled position with a non-zero gradient large enough not to round away.
      note: Each process's evidence is in --json.
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (3.1 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 0.64 s per process); those steps ran with this memory freed
preflight advisory reports: <capture>
capture: 1 + 0 processes, 1086.0 MiB peak (root), complete; stopped at --steps 5
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `[warn] GPU memory held only by dead Python references`: `499.8 MiB ... held through backward of
  step 2 (this call's peak 3,490.2 MiB, the step's peak)`.
- `logits (499.8 MiB)  scenario.py:142 in Recipe.train_bug, held until the function returns`: the
  variable and the loop it lives in.
- ``-> Delete the name after its last use (`del name`)``: the line upstream added in #1235.

### memsage preflight report: rerun on main, 2026-12-05

`memsage preflight --torch` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-05; CPython 3.12.15, PyTorch 2.14.1+cu130, NVIDIA RTX PRO 4500 Blackwell. MemSage's console output as printed; the workload's own lines are cut (`[...]`). New since the run above: the warning "GPU memory held across a peak after its last use", which points at the same tensor as the dead-reference warning.

```text
[...]
preflight: WARN
  Model bound automatically: LlamaForCausalLM and AdamW (custom loop).
  [warn] GPU memory held only by dead Python references
      499.8 MiB is held only by locals the code does not read again, held through backward of step 2 (this call's peak 3,490.2 MiB, the step's peak):
  logits (499.8 MiB)  scenario.py:142 in Recipe.train_bug, held until the function returns
    last read or written by cross_entropy_loss outside forward, backward and the optimizer step of step 2
  499.8 MiB of it idle across the step's peak; not saved for backward
      Checked over 5 steps (8.1 s).
      -> Delete the name after its last use (`del name`), or narrow its scope, for example by taking the loss inside a helper so the model's outputs die with it; the bytes then go back to the CUDA caching allocator before the peak. A lower point can move the peak to another moment, so the saving is an upper bound.
  [warn] GPU memory held across a peak after its last use
      499.8 MiB of GPU memory stayed allocated across the peak of step 2 (3,490.2 MiB) after its last observed use:
  499.8 MiB, last used by aten::cross_entropy_loss outside forward, backward and the optimizer step of step 2; its release was requested outside forward, backward and the optimizer step of step 3; held only by logits, scenario.py:142 in Recipe.train_bug (dead references, B14); not saved for backward; allocated at scenario.py:133 in train_bug (aten::clone) (3 times)
      Checked over 5 steps (8.1 s).
      -> Release the tensor once it has been used for the last time: `del` the name that keeps it, let it go out of scope before the peak (for example by taking the loss inside a helper), or set it to None. MemSage's dead references check (B14) names the name when it can. The last use is the last one observed in eager PyTorch operations; a use inside a custom CUDA kernel is not seen, so check it before freeing earlier.
  [pass] GPU memory outside the PyTorch allocator
      No growth in GPU memory the ledger observed outside the PyTorch allocator (families: context, host, linear; 1 device(s) over 1 rank(s); IPC imports and VMM imports not judged: no such call observed), as of step 5.
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 0.0 MiB (0 communicators in the registry), libcublas.so.13 16.3 MiB.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 5 steps (8.1 s).
      note: IPC imports were not judged: no IPC call was observed in a process with a step window (workers that never bind, such as torch.multiprocessing children, are not observed).
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (8.1 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 0.83 s per process); those steps ran with this memory freed
  [skip] 1 check not decided (why: --json): Losses, gradients and parameter updates with no learning signal
preflight advisory reports: <capture>
```

### How MemSage points to the problem

The `preflight` warning says that `logits` (499.8 MiB) in the recipe's training loop is held only by a
variable the code never reads again, through backward and at the step's peak. A user reading the loop
finds that `logits` is last used to compute the loss, and the warning's remedy, `del`, is exactly the
line upstream added in #1235. In `run` mode the same tensor appears as a 499.8 MiB call site at the
`.contiguous()` line that creates it, but only as an ACTIVATION.
