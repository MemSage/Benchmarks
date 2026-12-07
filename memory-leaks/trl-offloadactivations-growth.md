# TRL `OffloadActivations`: stale tracker entries leak CUDA memory every step

[← memory-leaks](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Memory leaks and retention |
| Application | TRL 1.4.0 (`trl/models/activation_offloading.py`), with PyTorch 2.9.1 and transformers 5.8.0 |
| Upstream report | Fix [huggingface/trl#5730](https://github.com/huggingface/trl/pull/5730) (merge `5da60783`); independent report [axolotl#3638](https://github.com/axolotl-ai-cloud/axolotl/issues/3638); fixed |
| Fix / control | TRL 1.5.0, the first release with #5730 (its `activation_offloading.py` equals 1.4.0's plus the fix) |
| MemSage status | Reported |

### Summary

`OffloadActivations` records every tensor autograd saves in `self.tracker` and removes the entry when
backward unpacks it; its per-step reset runs only once the tracker is empty. A saved tensor whose
backward never runs (a graph branch that does not reach the loss) is never unpacked, so from then on
the tracker is never reset and grows every step. Entries that TRL kept on the GPU stay allocated. In
the reproduction, allocated CUDA memory grows by exactly 32 MiB per step (110 -> 1,998 MiB by step 60)
on 1.4.0 and stays flat on 1.5.0. In the axolotl report, `max_allocated` grew from 24 to 260 GiB.

### Root cause

In TRL 1.4.0, `pack_tensor` resets its per-step state only on the first forward call, and
`is_first_forward_call` becomes true again only when `unpack_tensor_*` has emptied the tracker:

```python
# pack_tensor
if self.is_first_forward_call:
    if len(self.tracker) != 0:
        raise ValueError("Backward pass should have cleared tracker of all tensors")
    ...
    self.storage_to_tensor_id = {}
```

An entry that is never unpacked keeps `tracker` and `storage_to_tensor_id` growing. Offloaded tensors
leave a CPU copy; deduplicated storages (the same storage saved twice in one forward), tensors under
`min_offload_size` and parameters are kept on the GPU. The fix clears the tracker, the storage map,
the ids, flags and stashes in `__enter__`.

### Reproduction

- Model, fp32, seed 0: `trunk = Linear(1024, 1024)` gives `h`; `used(h)` feeds `lm_head` and a
  cross-entropy loss; `unused(h)` is computed and discarded. 8,192 tokens per step, fresh batch,
  AdamW, 60 steps. `used` saves `h` first, so it is offloaded; `unused` saves the same storage again,
  so it is deduplicated and kept on the GPU, and its backward never runs.
- W1: `get_act_offloading_ctx_manager(model)` with SFTTrainer's defaults, forward, loss and backward
  inside the context, as `SFTTrainer.training_step` does. W2: `OffloadActivations` with the upstream
  test's settings. W0: the upstream regression test.
- For the MemSage runs, a wrapper sleeps 2.5 s after every optimizer step (about 150 s per run); the
  steps and the leak per step are unchanged.
- Hardware and runtime (reproduction): NVIDIA RTX PRO 4500 Blackwell (32 GB), CPython 3.12.15,
  torch 2.9.1+cu130, transformers 5.8.0, accelerate 1.13.0. The 2026-11-25 MemSage runs used
  CPython 3.12.8 and torch 2.9.1+cu128.

### Measured impact

Without MemSage (2026-10-21), 18/18 runs (3 per cell), identical across repetitions:

| | W0 (upstream test) | W1 (SFTTrainer path) | W2 (upstream-test settings) |
|---|---|---|---|
| TRL 1.4.0 (bug) | fails, tracker counts `[1, 2, 3]` | +32.0 MiB every step, R² 1.0; 110 -> 1,998 MiB by step 60; tracker 10 -> 120 entries; 1,920 MiB of CUDA tensors held by the tracker | +32.0 MiB every step; tracker 10 -> 120; 1,920 MiB held |
| TRL 1.5.0 (fix) | passes | flat at 110.1 MiB; tracker 2 | flat at 110.1 MiB; tracker 2 |

Reserved memory (recorded only): W1 bug 598 -> 4,008 MiB; fixed flat. Losses are identical between
versions and host RSS is flat.

### Limitations

- Only the deduplicated-storage path of #5730 is exercised; its bitsandbytes QLoRA path is not.
- A small synthetic model; one host, one GPU.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` and `memsage preflight --torch` both reported CUDA allocated bytes
growing 32.0 MiB per step over steps 3-7, at the model line that creates the retained activation
(`workload.py:84`, the forward of the reproduction's model), and both named the holder,
`OffloadActivations`' `self.tracker`, through the closure of its `get_tensor_id` hook: the entries
the fix clears. `preflight` gives it as a `POTENTIAL LEAK`.

### How it was run

One run of the bug (workload W1) per mode under the case's pacing wrapper: `run` on 2026-11-30,
`preflight` on 2026-11-25.

| | `run --torch --no-live` | `preflight --torch` |
|---|---|---|
| MemSage build | captured with a development build of 2026-11-29; the report was rendered on 2026-12-04 with a development build of that day | a MemSage development build of 2026-11-25 |
| Pacing | 2.5 s per step | 1 s per step |
| Python | CPython 3.12.8 | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 | 2.9.1+cu128 |
| Libraries | TRL 1.4.0, transformers 5.8.0, accelerate 1.13.0 | same |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | same |

### memsage run report

`memsage run --torch --no-live`, 2026-11-30, rendered on 2026-12-04 with `memsage report`.

```text
memsage · torch · overhead not measured   holder pass paused 369 ms, collector 18.4 ms CPU/s, peak RSS 85.8 MiB
────────────────────────────────────────────────────────────────────────────
PERSISTENT GROWTH  outside-allocator memory not judged (reserved changing)
CUDA allocated bytes grew 32.0 MiB per step over steps 3-7

IMPACT
  growth          32.0 MiB/step     rise in allocated bytes per step, at the optimizer post-hook, steps 3-7, R² 1.00
  not freed       32.0 MiB          1 block allocated in step 9, not freed by step 10
  growth share    100%              of the 32.0 MiB growth in step 9 (not freed ÷ growth)

CPU MEMORY
  host peak       1,429.4 MiB       highest resident memory of the training process
  process peak    1,427.8 MiB       pid 6881's own highest resident memory (the kernel's high-water mark, VmHWM); it
                                    ended without its last result (killed, or its connection lost); read from the record
                                    it left; 58.8 MiB in big blocks were live when it stopped
  peak sampled    1,427.8 MiB       highest RSS sampled at an allocation or a big block's free, 0 MiB below the
                                    high-water mark; running then: Signature.__str__ (python3.12/inspect.py:3334) ←
                                    <module> (torch/_export/serde/schema.py:240) ← …
  big at peak     298.8 MiB         blocks of 16.0 MiB or more live at the sampled peak: 260.0 MiB at
                                    LiveFacts.attach_cuda (bridge/live_facts.py:2305) ← …; 38.7 MiB at
                                    _multi_tensor_adam (torch/optim/adam.py:777) ← main
                                    (trl-offloadactivations-growth/workload.py:118) ← …
  big allocations 298.8 MiB         6 blocks of 16.0 MiB or more, by Python stack: 260.0 MiB in 4 at
                                    LiveFacts.attach_cuda (bridge/live_facts.py:2305) ← …; 38.7 MiB in 2 at
                                    _multi_tensor_adam (torch/optim/adam.py:777) ← main
                                    (trl-offloadactivations-growth/workload.py:118) ← …

GPU MEMORY
  GPU peak        2,128.3 MiB       highest allocated bytes observed during recorded step 60; includes the in-step
                                    maximum
  allocator peak  2,128.3 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   4,008.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak     2,128.3 MiB       cuda:0 (GPU-…) allocated, whole run; reserved 4,008.0 MiB; lower bound
                                    (reset_race_possible)
  cuda:0 peak by phase
                  2,127.8 MiB       tracked requested bytes; step 60 in backward; steady 303.8 MiB in backward (steps
                                    2-3), +1,824.0 MiB; startup 259.3 MiB in backward; 57 later steps 10% above the
                                    steady peak or in another phase; batches during step 60 unknown (no batch from a
                                    DataLoader was seen); usage layer (matched by order): live through step 3 1,966.0
                                    MiB, held across steps 36.3 MiB, periodic transient 125.5 MiB; taken at 2,127.8 MiB,
                                    3.05e-05 MiB below the tracked peak
    ACTIVATION    1,929.1 MiB       91% of the peak
    INTERMEDIATE  64.0 MiB          3% of the peak
    TEMPORARY     61.5 MiB          3% of the peak
    INPUT         32.1 MiB          2% of the peak
    call site     1,929.1 MiB       Linear.forward:134 (torch) <- main.<locals>.ModelWithUnusedBranch.forward:84 <-
                                    main:112 <- <mod; ACTIVATION; 91% of the peak; copy at 2,127.8 MiB, 3.05e-05 MiB
                                    below the peak
    call site     97.5 MiB          AddmmBackward0 ← Linear.forward:134 (torch) <-
                                    main.<locals>.ModelWithUnusedBranch.forward:85 <-; TEMPORARY 61.5 MiB + INTERMEDIATE
                                    32.0 MiB; 5% of the peak
    call site     40.4 MiB          AddmmBackward0 ← Linear.forward:134 (torch) <-
                                    main.<locals>.ModelWithUnusedBranch.forward:87 <-; INTERMEDIATE; 2% of the peak
    call site     32.0 MiB          main:106 <- <module>:159 <- <module>:23; INPUT; 2% of the peak
    other sites   28.8 MiB          1% of the peak
  cuda:0 allocator at peak
                  4,008.0 MiB       reserved; read at the boundary after step 60; allocated 2,006.4 MiB, active 2,006.4
                                    MiB; pending free 0 MiB (freed, waiting for other streams); cached free 2,001.6 MiB:
                                    1,731.6 MiB in split blocks, 270.0 MiB other; outside the allocator unavailable (no
                                    target process sample)
  cuda:0 outside the allocator
                  unavailable (reserved changing)
                                    outside the allocator: not judged (reserved changing)
  cuda:0 outside the step
                  149.4 MiB         tracked requested bytes, not in the step peaks; setup 149.4 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 259.3 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 66 entries in 4 sequences (matched by order); step 1 -> 2 match
                                    confidence 100.0%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%); baseline partly dynamic: 1 entries, 32.0 MiB

EVIDENCE  observed
  allocation site case/trl-offloadactivations-growth/workload.py:84 forward
                  32.0 MiB/step     1 block
  holder          trl.models.activation_offloading.OffloadActivations.__init__.get_tensor_id.self.tracker[<int>][*]
                  32.0 MiB          closure; reaches 1 of 1 inspected of 1 surviving blocks
  2 more recorded entries with --verbose; 1 holder roots not recorded

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>
```

Key lines:

- `CUDA allocated bytes grew 32.0 MiB per step over steps 3-7` (`R² 1.00`).
- `allocation site case/trl-offloadactivations-growth/workload.py:84 forward`, `32.0 MiB/step`: the
  activation created in the model's forward.
- `holder trl.models.activation_offloading.OffloadActivations.__init__.get_tensor_id.self.tracker[<int>][*]`,
  `closure`: the offloading tracker keeps the activation.

### memsage preflight report

`memsage preflight --torch` on a MemSage development build of 2026-11-25. This is what `preflight`
printed when the program stopped, from the final snapshot on; the workload's own output and the
interim report printed during training are left out.

```text
memsage · torch preflight · snapshot · process-1347390-77733a6f1144 · overhead not measured
────────────────────────────────────────────────────────────────────────────
PERSISTENT GROWTH
CUDA allocated bytes grew 32.0 MiB per step over steps 3-7

IMPACT
  growth          32.0 MiB/step     rise in allocated bytes per step, at the optimizer post-hook, steps 3-7, R² 1.00
  not freed       32.0 MiB          1 block allocated in step 8, not freed by step 9
  growth share    100%              of the 32.0 MiB growth in step 8 (not freed ÷ growth)

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      527.8 MiB         tracked peak 527.8 MiB at step 10 in backward; by category below; the peak is the
                                    highest bytes at an analysed point on this device; devices are never summed
    ACTIVATION    329.1 MiB         62% of the tracked peak
    INTERMEDIATE  64.0 MiB          12% of the tracked peak
    TEMPORARY     61.5 MiB          12% of the tracked peak
    INPUT         32.1 MiB          6% of the tracked peak
    OPTIMIZER_STATE
                  16.5 MiB          3% of the tracked peak
    PARAMETER     12.3 MiB          2% of the tracked peak
    AUTOGRAD      8.1 MiB           2% of the tracked peak
    call site     329.1 MiB         Linear.forward:134 (torch) <- main.<locals>.ModelWithUnusedBranch.forward:84 <-
                                    main:112 <- <mod; ACTIVATION; 62% of the tracked peak; copy at 527.8 MiB, 3.05e-05
                                    MiB below the peak
    call site     97.5 MiB          AddmmBackward0 ← Linear.forward:134 (torch) <-
                                    main.<locals>.ModelWithUnusedBranch.forward:85 <-; TEMPORARY 61.5 MiB + INTERMEDIATE
                                    32.0 MiB; 18% of the tracked peak
    call site     40.4 MiB          AddmmBackward0 ← Linear.forward:134 (torch) <-
                                    main.<locals>.ModelWithUnusedBranch.forward:87 <-; INTERMEDIATE 32.0 MiB + AUTOGRAD
                                    8.1 MiB; 8% of the tracked peak
    call site     32.0 MiB          main:106 <- <module>:159 <- <module>:23; INPUT; 6% of the tracked peak
    call site     12.3 MiB          main:89 <- <module>:159 <- <module>:23; PARAMETER; 2% of the tracked peak
    other sites   16.6 MiB          3% of the tracked peak
  cuda:0 outside the step
                  149.4 MiB         tracked requested bytes, not in the step peaks; setup 149.4 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 259.3 MiB, is not setup's)
  optimizer       AdamW foreach (inferred)
                                    configuration, not what executed

EVIDENCE  observed
  allocation site step 1 · case/trl-offloadactivations-growth/workload.py:84 in forward, allocated by aten::addmm
                  41.1 MiB (partial: partial from arming)
                                    3 blocks, most often 32.0 MiB (1 of them); allocated since the recording started
                                    before the first optimizer step, still live at the step-1 optimizer post-hook,
                                    process-wide; partial from arming
  holder          trl.models.activation_offloading.OffloadActivations.__init__.get_tensor_id.self.tracker[<int>][*]
                  32.0 MiB          closure; reaches 1 of 1 inspected of 1 surviving blocks
  14 more recorded entries with --verbose; 1 holder roots not recorded

COVERAGE
  GPU peak and allocation sites recorded
  allocation sites partial (growth_recording)
  allocation sites measured for 7 steps; of the 7 kept in the record: 6 covered, 1 partial from arming, 0 not covered; 3
  shown, 4 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
  lineage not collected (peak copies, copy checks, view pins, live storages); add --gpu-capture

NEXT
  → inspect the capture's detail
    memsage report <capture> --verbose
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch paced.py <same arguments>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <capture>
preflight: POTENTIAL LEAK
  Potential leak of GPU memory at case/trl-offloadactivations-growth/workload.py:84 forward: CUDA allocated bytes grew 32.0 MiB per step over steps 3-7 (pid 1347390)
  Model bound automatically: ModelWithUnusedBranch and AdamW (custom loop).
  [pass] GPU memory outside the PyTorch allocator
      No growth in GPU memory the ledger observed outside the PyTorch allocator (families: context, host, linear; 1 device(s) over 1 rank(s); IPC imports and VMM imports not judged: no such call observed), as of step 5.
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 0.0 MiB (0 communicators in the registry), libcublas.so.12 16.3 MiB.
      Where it was allocated:
        libcublas.so.12 16.3 MiB in 6 allocations (no symbols)
      Checked over 5 steps (5.2 s).
      note: IPC imports were not judged: no IPC call was observed in a process with a step window (workers that never bind, such as torch.multiprocessing children, are not observed).
  [pass] Parameters the optimizer never changed
      Every judged parameter changed at its optimizer's steps (6 parameter(s); 2 more never had a gradient and were not judged).
      Checked over 5 steps (5.2 s).
      Not checked: parameter updates — some parameters the optimizer holds never had a gradient, so whether they should have changed was not judged.
      note: held by the optimizer, with no gradient at any step: unused.weight, unused.bias.
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (5.2 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 0.31 s per process); those steps ran with this memory freed
  [skip] 1 check not decided (why: --json): Requested optimizations that did not run
preflight advisory reports: <capture>
capture: 1 + 0 processes, 556.8 MiB peak (root), complete; stopped at --steps 10
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `preflight: POTENTIAL LEAK` and `Potential leak of GPU memory at
  case/trl-offloadactivations-growth/workload.py:84 forward: CUDA allocated bytes grew 32.0 MiB per
  step over steps 3-7`.
- `holder trl.models.activation_offloading.OffloadActivations.__init__.get_tensor_id.self.tracker[<int>][*]`:
  the same holder as `run`.
- `held by the optimizer, with no gradient at any step: unused.weight, unused.bias`: the model's unused
  branch, whose backward never runs.

### memsage preflight report: rerun on main, 2026-12-05

`memsage preflight --torch` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-05; CPython 3.12.3, PyTorch 2.9.1+cu130, NVIDIA RTX PRO 4500 Blackwell. MemSage's console output as printed; the workload's own lines are cut (`[...]`).

```text
────────────────────────────────────────────────────────────────────────────
PERSISTENT GROWTH
CUDA allocated bytes grew 32.0 MiB per step over steps 3-7

IMPACT
  growth          32.0 MiB/step     rise in allocated bytes per step, at the optimizer post-hook, steps 3-7, R² 1.00
  not freed       32.0 MiB          1 block allocated in step 8, not freed by step 9
  growth share    100%              of the 32.0 MiB growth in step 8 (not freed ÷ growth)

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      527.8 MiB         tracked peak 527.8 MiB at step 10 in backward; by category below; the peak is the
                                    highest bytes at an analysed point on this device; devices are never summed
    ACTIVATION    329.1 MiB         62% of the tracked peak
    INTERMEDIATE  64.0 MiB          12% of the tracked peak
    TEMPORARY     61.5 MiB          12% of the tracked peak
    INPUT         32.1 MiB          6% of the tracked peak
    OPTIMIZER_STATE
                  16.5 MiB          3% of the tracked peak
    PARAMETER     12.3 MiB          2% of the tracked peak
    AUTOGRAD      8.1 MiB           2% of the tracked peak
    call site     329.1 MiB         Linear.forward:134 (torch) <- main.<locals>.ModelWithUnusedBranch.forward:84 <-
                                    main:112 <- <mod; ACTIVATION; 62% of the tracked peak; copy at 527.8 MiB, 3.05e-05
                                    MiB below the peak
    call site     97.5 MiB          AddmmBackward0 ← Linear.forward:134 (torch) <-
                                    main.<locals>.ModelWithUnusedBranch.forward:85 <-; TEMPORARY 61.5 MiB + INTERMEDIATE
                                    32.0 MiB; 18% of the tracked peak
    call site     40.4 MiB          AddmmBackward0 ← Linear.forward:134 (torch) <-
                                    main.<locals>.ModelWithUnusedBranch.forward:87 <-; INTERMEDIATE 32.0 MiB + AUTOGRAD
                                    8.1 MiB; 8% of the tracked peak
    call site     32.0 MiB          main:106 <- <module>:159 <- <module>:23; INPUT; 6% of the tracked peak
    call site     12.3 MiB          main:89 <- <module>:159 <- <module>:23; PARAMETER; 2% of the tracked peak
    call site     8.3 MiB           Adam._init_group:177 (torch) <- main:118 <- <module>:159 <- <module>:23;
                                    OPTIMIZER_STATE; 2% of the tracked peak
    call site     8.3 MiB           Adam._init_group:181 (torch) <- main:118 <- <module>:159 <- <module>:23;
                                    OPTIMIZER_STATE; 2% of the tracked peak
  cuda:0 outside the step
                  149.4 MiB         tracked requested bytes, not in the step peaks; setup 149.4 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 259.3 MiB, is not setup's)
  optimizer       AdamW foreach (inferred)
                                    configuration, not what executed

POTENTIAL LEAK
  Potential leak of GPU memory at leak/trl-offloadactivations-growth/workload.py:84 forward: CUDA allocated bytes grew
  32.0 MiB per step over steps 3-7 (pid 996108)

EVIDENCE  observed
  allocation site step 1 · leak/trl-offloadactivations-growth/workload.py:84 in forward, allocated by aten::addmm
                  41.1 MiB (partial: partial from arming)
                                    3 blocks, most often 32.0 MiB (1 of them); allocated since the recording started
                                    before the first optimizer step, still live at the step-1 optimizer post-hook,
                                    process-wide; partial from arming
  holder          trl.models.activation_offloading.OffloadActivations.__init__.get_tensor_id.self.tracker[<int>][*]
                  32.0 MiB          closure; reaches 1 of 1 inspected of 1 surviving blocks
  14 more recorded entries with --verbose; 1 holder roots not recorded

NEXT
  → HTML report
    memsage report <capture> --html report.html
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch leak/trl-offloadactivations-growth/paced.py <same arguments>
GPU training evidence and analysis: <capture>/training
```

### How MemSage points to the problem

The reports show CUDA memory growing 32.0 MiB every step, created at the model's forward line and held
by `OffloadActivations`' `self.tracker`, through the closure of its `get_tensor_id` hook. A tracker of
saved tensors that keeps growing means entries are added in forward but never removed in backward,
which points to a saved tensor whose backward never runs; `preflight` lists that branch (`unused.weight`
and `unused.bias` never get a gradient). The fix is to reset the tracker at the start of each step,
which TRL 1.5.0 does in `__enter__`.
