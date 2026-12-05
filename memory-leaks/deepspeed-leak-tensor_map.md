# DeepSpeed ZeRO-3: `linear.py` keeps every gathered weight in a module-global dict

[← memory-leaks](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Memory leaks and retention |
| Application | DeepSpeed 0.18.2 (PyPI sdist) with a buggy `deepspeed/runtime/zero/linear.py` laid over it; PEFT 0.21.0 (LoRA with DoRA), transformers 5.17.0, accelerate 1.11.0, GPT-2 |
| Upstream report | No public issue. The buggy file is an earlier form of DeepSpeed's ZeRO-3 `linear.py`, taken from a private case study |
| Fix / control | Stock DeepSpeed 0.18.2 `linear.py`, which saves the tensors with `ctx.save_for_backward` |
| MemSage status | Reported |

### Summary

ZeRO-3 gathers a layer's full weights onto the GPU only while the layer runs. The buggy `linear.py`
stores every `weight` and `bias` passed to `LinearFunctionForZeroStage3.forward` in a module-global
dict, `tensor_map`, and never removes them. CUDA memory grows by about 82 MiB per optimizer step until
the run is out of memory; training gives no error until then. In the reproduction, allocated memory
grew by about 4,553 MiB between steps 5 and 60, while the stock file stayed flat.

### Root cause

In the buggy `deepspeed/runtime/zero/linear.py`:

```python
tensor_map = {}
...
ctx.save_for_backward(input, torch.tensor(weight_id), torch.tensor(bias_id))
tensor_map[weight_id] = weight   # never removed
tensor_map[bias_id] = bias
...
weight = tensor_map[weight_id.item()]   # backward looks the tensors up again
```

Stock 0.18.2 saves `input, weight, bias` with `ctx.save_for_backward` and reads them back from
`ctx.saved_tensors`, so autograd releases them after backward.

### Reproduction

- GPT-2 (`openai-community/gpt2`, revision `607a30d7`), `LoraConfig(r=8, lora_alpha=32,
  lora_dropout=0.1, use_dora=True)`, DeepSpeed ZeRO-3 with parameter and optimizer offload to CPU,
  fp16. One process on one GPU, 60 optimizer steps on random tokens of length `n_positions`, seed 42.
- Bug: the buggy `linear.py` copied over a stock DeepSpeed 0.18.2 install. Control: the stock file.
- Deviations from the original study: one process instead of two; 60 steps on random tokens instead
  of 10 epochs of wikitext. DoRA is part of the trigger.
- Hardware and runtime (reproduction, 2026-10-19): NVIDIA RTX PRO 4500 Blackwell, CPython 3.12.15,
  torch 2.9.1+cu130. The MemSage runs used CPython 3.12.8 and torch 2.9.1+cu128.

### Measured impact

Without MemSage, three 60-step launches per variant (2026-10-19):

| Variant | CUDA allocated, step 5 to 60 | Per step | `tensor_map` entries | Peak reserved |
|---|---|---|---|---|
| Bug | +4,552.6 / +4,552.6 / +4,555.3 MiB | 81-86 MiB | +12 per step, 38 to 746 | about 7.0 GB |
| Stock (control) | 0.0 / 0.0 / 0.0 MiB | 0 | absent | about 1.6 GB |

Losses match between variants (11.702 and 11.701): the leak does not change the computation. Run
longer (600 steps) under MemSage, the bug ends in a CUDA out-of-memory error at about step 314.

### Limitations

- The buggy file is laid over a current DeepSpeed release, not taken from a DeepSpeed version that
  shipped it; there is no public upstream history for it.
- One process on one GPU; random tokens.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported CUDA allocated bytes growing 82.2 MiB per step and named
the holder, the module-global dict `deepspeed.runtime.zero.linear.tensor_map[<int>]`, with every
located insertion at `linear.py:64` in `LinearFunctionForZeroStage3.forward`. `memsage preflight
--torch` reported a `POTENTIAL LEAK` of the same 82.2 MiB per step and named the holder
`tensor_map[<int>].grad` and the same insertion line.

### How it was run

One run of the bug per mode, 2026-11-25, on the case's workload with 600 optimizer steps.

| | `run --torch --no-live` | `preflight --torch` |
|---|---|---|
| MemSage build | a MemSage development build | a MemSage development build of 2026-11-25 |
| Python | CPython 3.12.8 | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 | 2.9.1+cu128 |
| Libraries | DeepSpeed 0.18.2 (buggy `linear.py`), PEFT 0.21.0, transformers 5.17.0, accelerate 1.11.0 | same |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | same |
| Length | until the CUDA out-of-memory error after step 311 | stopped after 10 optimizer steps (`preflight`'s default) |

### memsage run report

`memsage run --torch --no-live`, 2026-11-25, rendered afterwards with `memsage
report`. The program ran out of CUDA memory after step 311, so the report opens with `TARGET FAILED`.

```text
memsage · torch · overhead not measured   holder pass paused 386 ms, collector 34.1 ms CPU/s, peak RSS 82.9 MiB
────────────────────────────────────────────────────────────────────────────
TARGET FAILED
The target ended with exit status 1

IMPACT
  CUDA OOM        1                 observed 1 times; last recorded: request 198.0 MiB, free 139.9 MiB, device 0, after
                                    step 311
  CUDA verdict    persistent growth CUDA allocated bytes grew 82.2 MiB per step over steps 3-7 (before the failure)
  growth          82.2 MiB/step     rise in allocated bytes per step, at the optimizer post-hook, steps 3-7, R² 1.00
  not freed       81.0 MiB          24 blocks allocated in step 182, not freed by step 183
  growth share    98%               of the 82.6 MiB growth in step 182 (not freed ÷ growth)

CPU MEMORY
  host peak       3,153.8 MiB       highest resident memory of the training process
  DataLoader      pass              worst of 1 measured: DataLoader 2, 0 workers x unavailable prefetch x 0.0078 MiB per
                                    batch

GPU MEMORY
  GPU peak        26,948.0 MiB      highest allocated bytes observed during recorded step 311; includes the in-step
                                    maximum
  allocator peak  26,948.0 MiB      the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   30,836.0 MiB      allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak     26,948.0 MiB      cuda:0 (GPU-…) allocated, whole run; reserved 30,836.0 MiB; lower bound
                                    (reset_race_possible)
  cuda:0 peak by phase
                  26,418.7 MiB      tracked requested bytes; step 311 in backward; steady 1,470.7 MiB in backward (steps
                                    2-3), +24,948.0 MiB; startup 1,226.6 MiB in backward; 307 later steps 10% above the
                                    steady peak or in another phase; batches during step 311: 0 1x1024 int64; fetched
                                    just before it: 0 1x1024 int64; during steady step 3: 0 1x1024 int64; fetched just
                                    before it: 0 1x1024 int64; the largest of these is about the size of steady step
                                    3's; first of those steps 5: 0 1x1024 int64; fetched just before it: 0 1x1024 int64;
                                    usage layer (matched by order): live through step 3 25,168.9 MiB, held across steps
                                    0.0078 MiB, periodic transient 1,151.7 MiB; taken at 26,320.6 MiB, 98.1 MiB below
                                    the tracked peak
    ACTIVATION    13,462.5 MiB      51% of the peak
    AUTOGRAD      12,563.1 MiB      48% of the peak
    TEMPORARY     294.5 MiB         1% of the peak
    call site     12,628.6 MiB      NoGatherHandle.__init__:68 <- _no_gather_coalesced:873 <-
                                    Init._convert_to_deepspeed_param.<loca; ACTIVATION; 48% of the peak; copy at
                                    26,320.6 MiB, 98.1 MiB below the peak
    call site     12,555.0 MiB      AccumulateGrad; AUTOGRAD; 48% of the peak
    other sites   1,137.0 MiB       4% of the peak
  cuda:0 allocator at peak
                  30,836.0 MiB      reserved; read at the boundary after step 311; allocated 25,722.0 MiB, active
                                    25,722.0 MiB; pending free 0 MiB (freed, waiting for other streams); cached free
                                    5,114.0 MiB: 4,390.0 MiB in split blocks, 724.0 MiB other; outside the PyTorch
                                    allocator ~872.0 MiB (target-process NVML, sampled 0.6 s earlier)
  cuda:0 outside the allocator
                  unavailable (reserved changing)
                                    outside the allocator: not judged (reserved changing)
  cuda:0 outside the step
                  220.9 MiB         tracked requested bytes, not in the step peaks; setup 220.9 MiB; setup's call sites
                                    not known (step 1's recorded peak, 1,226.6 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 1,748 entries in 6 sequences (matched by order); step 1 -> 2 match
                                    confidence 65.7%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%); baseline partly dynamic: 6 entries, 0.01 MiB
  batches before the OOM
                  2                 last fetched: 0 1x1024 int64, then 0 1x1024 int64 (the last is the largest fetched
                                    by then)
  cuda:0 OOM request
                  196.3 MiB         step 312, backward, stream 0; segment request 198.0 MiB
  live at the OOM 26,303.4 MiB      tracked requested bytes, a lower bound; device free 139.9 MiB; pending free 0 MiB
                                    (observed since attach)
  OOM causes      supported         over the limit not established (26,499.7 MiB vs limit 32,126.9 MiB; steady peak +
                                    request 1,667.0 MiB); larger than steady supported (live 26,303.4 MiB, 17.885x the
                                    steady backward peak 1,470.7 MiB); retained growth supported (retained 25,110.0 MiB
                                    vs 81.0 MiB in the baseline's backward, threshold +147.1 MiB); fitting freed block
                                    not reused not supported (no fitting block freed since the last allocation)
  allocator after the OOM
                  30,706.0 MiB      reserved, read when the OOM was drained (context only: unwinding may already have
                                    freed memory); active 26,638.0 MiB, cached free 4,068.0 MiB (split 3,870.0 MiB)
  events before the OOM
                  4,096             the device's last allocator events; largest allocation 196.3 MiB in forward

EVIDENCE  observed
  allocation site runtime/zero/partition_parameters.py:68 __init__
                  40.5 MiB/step     12 blocks
  holder          deepspeed.runtime.zero.linear.tensor_map[<int>]
                  41.4 MiB          module global, 2,222 entries; reaches 12 of 24 inspected of 24 surviving blocks;
                                    +12.0 entries/step while watched
  insertion       deps/ds/bug/deepspeed/runtime/zero/linear.py:64 in LinearFunctionForZeroStage3.forward
                  24 insertions     of 24 located insertions
  2 more recorded entries with --verbose

INTERPRETATION  hypothesis
  deepspeed.runtime.zero.linear.tensor_map[<int>] gains entries while CUDA allocations survive. Confirm whether
  accumulation is expected before classifying this as a leak.

NEXT
  → see the steps before the failure
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  LEAK CHECK INCONCLUSIVE                                           ║
║     Evidence: no suspect found: the growth windows recorded no     ║
║               exact counts; no holder pass ran                     ║
╚════════════════════════════════════════════════════════════════════╝
  Scope         : windows record joined processes; 3 forked processes not
                  checked
  Top live site : Conv1D.forward (pytorch_utils.py:119): 228.8 MiB of 231.5 MiB
                  allocated in window 1 were live at its close (uncertain: that
                  window's live count is indeterminate: duplicate_live)
  No site       : 1,379.1 MiB allocated in window 1 by allocations no site
                  covers
Status: LEAK CHECK INCONCLUSIVE
```

Key lines:

- `CUDA verdict persistent growth CUDA allocated bytes grew 82.2 MiB per step over steps 3-7`:
  the leak's rate, before the failure.
- `holder deepspeed.runtime.zero.linear.tensor_map[<int>]`, `module global, 2,222 entries`,
  `+12.0 entries/step while watched`: the dict that keeps the gathered tensors.
- `insertion .../runtime/zero/linear.py:64 in LinearFunctionForZeroStage3.forward`,
  `24 insertions of 24 located insertions`: the line that stores them.
- `OOM causes ... retained growth supported (retained 25,110.0 MiB ...)`: the out-of-memory error is
  this retained growth. The `LEAK CHECK INCONCLUSIVE` box at the end is about host memory, not the
  CUDA finding.

### memsage preflight report

`memsage preflight --torch` on a MemSage development build of 2026-11-25. This is what `preflight`
printed when the program stopped, from the final snapshot on; the workload's own output and the
interim report printed during training are left out.

```text
memsage · torch preflight · snapshot · rank 0 · <host> · overhead not measured
────────────────────────────────────────────────────────────────────────────
PERSISTENT GROWTH
CUDA allocated bytes grew 82.2 MiB per step over steps 3-7

IMPACT
  growth          82.2 MiB/step     rise in allocated bytes per step, at the optimizer post-hook, steps 3-7, R² 1.00
  not freed       81.0 MiB          24 blocks allocated in step 8, not freed by step 9
  growth share    99%               of the 82.1 MiB growth in step 8 (not freed ÷ growth)

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      2,037.7 MiB       tracked peak 2,037.7 MiB at step 10 in backward; by category below; the peak is the
                                    highest bytes at an analysed point on this device; devices are never summed
    ACTIVATION    1,272.0 MiB       62% of the tracked peak
    INTERMEDIATE  392.6 MiB         19% of the tracked peak
    AUTOGRAD      372.6 MiB         18% of the tracked peak
    call site     438.1 MiB         NoGatherHandle.__init__:68 <- _no_gather_coalesced:873 <-
                                    Init._convert_to_deepspeed_param.<loca; ACTIVATION; 22% of the tracked peak
    call site     364.5 MiB         AccumulateGrad; AUTOGRAD; 18% of the tracked peak
    call site     216.0 MiB         NewGELUActivation.forward:66 <- GPT2MLP.forward:240 <- GPT2Block.forward:305;
                                    ACTIVATION; 11% of the tracked peak
    call site     196.3 MiB         cross_entropy:3458 (torch) <- fixed_cross_entropy:40 <- ForCausalLMLoss:70 <-
                                    GPT2LMHeadModel.fo; ACTIVATION; 10% of the tracked peak
    call site     196.3 MiB         LogSoftmaxBackward0 ← cross_entropy:3458 (torch) <- fixed_cross_entropy:40 <-
                                    ForCausalLMLoss:70; INTERMEDIATE; 10% of the tracked peak
    other sites   626.5 MiB         31% of the tracked peak
  cuda:0 outside the step
                  220.9 MiB         tracked requested bytes, not in the step peaks; setup 220.9 MiB; setup's call sites
                                    not known (step 1's recorded peak, 1,226.6 MiB, is not setup's)
  optimizer       DeepSpeedCPUAdam path unknown
                                    configuration, not what executed

EVIDENCE  observed
  allocation site step 1 · no Python frame, allocated by autograd::engine::evaluate_function:
                  torch::autograd::AccumulateGrad
                  40.5 MiB (partial: partial from arming)
                                    12 × 3.4 MiB; allocated since the recording started before the first optimizer step,
                                    still live at the step-1 optimizer post-hook, process-wide; partial from arming
  holder          deepspeed.runtime.zero.linear.tensor_map[<int>].grad
                  41.6 MiB          module global; reaches 12 of 24 inspected of 24 surviving blocks
  insertion       deps/ds/bug/deepspeed/runtime/zero/linear.py:64 in LinearFunctionForZeroStage3.forward
                  12 insertions     of 12 located insertions
  14 more recorded entries with --verbose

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
    check whether growth continues in a long run (command template): memsage run --torch workload.py <same arguments>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
No PyTorch GPU use seen in 3 processes that never imported torch (process-1330775-6dd14a88002d, process-1330870-0d22f6f1f5f9, process-1330980-d7d013932498): their sections are in each <capture>/report.txt, memsage report --verbose and --json.
Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <capture>
preflight: POTENTIAL LEAK
  Potential leak of GPU memory at runtime/zero/partition_parameters.py:68 __init__: CUDA allocated bytes grew 82.2 MiB per step over steps 3-7 (pid 1330613)
  Not checked: the model checks (LoRA setup, optimizer membership, update eligibility, phase memory, sharding, GPU sharing, requested optimizations, dead references, storage lifetimes, generation engine sleep, GPU memory outside the PyTorch allocator, parameter updates) — the loop stepped an optimizer, but no module MemSage saw owns the optimizer's parameters (for example, they are kept in a plain list); bind the model with session.bind(...).
  [skip] GPU memory outside the PyTorch allocator
      GPU memory outside the PyTorch allocator could not be judged.
      Checked over 0 steps.
      Not checked: GPU memory outside the PyTorch allocator — no model or optimizer was bound, so no step was observed.
      note: Each rank's evidence is in --json.
  [skip] 1 check not decided (why: --json): Parameters the optimizer never changed
preflight advisory reports: <capture>
capture: 1 + 6 processes, 2257.1 MiB peak (root), incomplete; stopped at --steps 10
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `preflight: POTENTIAL LEAK` and `Potential leak of GPU memory at
  runtime/zero/partition_parameters.py:68 __init__: CUDA allocated bytes grew 82.2 MiB per step over
  steps 3-7`: the verdict and the rate. `partition_parameters.py:68` is where DeepSpeed allocates the
  gathered tensor, not the line that keeps it.
- `holder deepspeed.runtime.zero.linear.tensor_map[<int>].grad`, `module global`: what keeps
  the surviving blocks alive.
- `insertion .../runtime/zero/linear.py:64 in LinearFunctionForZeroStage3.forward`,
  `12 insertions of 12 located insertions`: the line that adds them to the dict.

### memsage preflight report: rerun on main, 2026-12-05

`memsage preflight --torch` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-05; CPython 3.12.8, PyTorch 2.9.1+cu128, NVIDIA RTX PRO 4500 Blackwell. MemSage's console output as printed; the workload's own lines are cut (`[...]`).

```text
[...]
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
────────────────────────────────────────────────────────────────────────────
PERSISTENT GROWTH
CUDA allocated bytes grew 82.2 MiB per step over steps 3-7

IMPACT
  growth          82.2 MiB/step     rise in allocated bytes per step, at the optimizer post-hook, steps 3-7, R² 1.00
  not freed       81.0 MiB          24 blocks allocated in step 8, not freed by step 9
  growth share    99%               of the 82.1 MiB growth in step 8 (not freed ÷ growth)

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      2,037.7 MiB       tracked peak 2,037.7 MiB at step 10 in backward; by category below; the peak is the
                                    highest bytes at an analysed point on this device; devices are never summed
    ACTIVATION    1,272.0 MiB       62% of the tracked peak
    INTERMEDIATE  392.6 MiB         19% of the tracked peak
    AUTOGRAD      372.6 MiB         18% of the tracked peak
    call site     438.1 MiB         NoGatherHandle.__init__:68 <- _no_gather_coalesced:873 <-
                                    Init._convert_to_deepspeed_param.<loca; ACTIVATION; 22% of the tracked peak
    call site     364.5 MiB         AccumulateGrad; AUTOGRAD; 18% of the tracked peak
    call site     216.0 MiB         NewGELUActivation.forward:66 <- GPT2MLP.forward:240 <- GPT2Block.forward:305;
                                    ACTIVATION; 11% of the tracked peak
    call site     196.3 MiB         cross_entropy:3458 (torch) <- fixed_cross_entropy:40 <- ForCausalLMLoss:70 <-
                                    GPT2LMHeadModel.fo; ACTIVATION; 10% of the tracked peak
    call site     196.3 MiB         LogSoftmaxBackward0 ← cross_entropy:3458 (torch) <- fixed_cross_entropy:40 <-
                                    ForCausalLMLoss:70; INTERMEDIATE; 10% of the tracked peak
    call site     196.3 MiB         NllLossBackward0 ← cross_entropy:3458 (torch) <- fixed_cross_entropy:40 <-
                                    ForCausalLMLoss:70 <-; INTERMEDIATE; 10% of the tracked peak
    call site     72.0 MiB          Conv1D.forward:119 <- GPT2MLP.forward:239 <- GPT2Block.forward:305; ACTIVATION; 4%
                                    of the tracked peak
    call site     54.2 MiB          LinearFunctionForZeroStage3.forward:71 <- zero3_linear_wrap:127 <-
                                    DoraLinearLayer.forward:155; ACTIVATION; 3% of the tracked peak
    call site     54.0 MiB          DoraLinearVariant.forward:248 <- Linear.forward:1104 <- GPT2Attention.forward:185;
                                    ACTIVATION; 3% of the tracked peak
    call site     54.0 MiB          LinearFunctionForZeroStage3.forward:71 <- zero3_linear_wrap:127 <-
                                    DoraLinearLayer.forward:163; ACTIVATION; 3% of the tracked peak
    other sites   196.0 MiB         10% of the tracked peak
  cuda:0 outside the step
                  220.9 MiB         tracked requested bytes, not in the step peaks; setup 220.9 MiB; setup's call sites
                                    not known (step 1's recorded peak, 1,226.6 MiB, is not setup's)
  optimizer       DeepSpeedCPUAdam path unknown
                                    configuration, not what executed

POTENTIAL LEAK
  Potential leak of GPU memory at runtime/zero/partition_parameters.py:68 __init__: CUDA allocated bytes grew 82.2 MiB
  per step over steps 3-7 (pid 968906)

EVIDENCE  observed
  allocation site step 1 · no Python frame, allocated by autograd::engine::evaluate_function:
                  torch::autograd::AccumulateGrad
                  40.5 MiB (partial: partial from arming)
                                    12 × 3.4 MiB; allocated since the recording started before the first optimizer step,
                                    still live at the step-1 optimizer post-hook, process-wide; partial from arming
  holder          deepspeed.runtime.zero.linear.tensor_map[<int>].grad
                  41.6 MiB          module global; reaches 12 of 24 inspected of 24 surviving blocks
  insertion       <external>/linear.py:64 in LinearFunctionForZeroStage3.forward
                  12 insertions     of 12 located insertions
  14 more recorded entries with --verbose

NEXT
  → HTML report
    memsage report <capture> --html report.html
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch leak/deepspeed-leak-tensor_map/workload.py <same arguments>
GPU training evidence and analysis: <capture>/training
```

### How MemSage points to the problem

Both reports show CUDA memory growing by the same 82.2 MiB every step and name the object holding it:
the module-global dict `deepspeed.runtime.zero.linear.tensor_map`, keyed by integer, with the weights
(and, in `preflight`, their `.grad`) as values, filled at `linear.py:64` in the autograd function's
forward. A global dict that gains entries every step and is never cleared is the root cause, and
opening `linear.py` shows the entries are only needed to find the tensors again in backward. The fix
follows directly: keep the tensors with `ctx.save_for_backward`, as stock DeepSpeed does, so autograd
frees them after backward.
