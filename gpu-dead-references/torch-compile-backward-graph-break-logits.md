# PyTorch: `loss.backward()` inside a compiled function keeps the logits alive

[← gpu-dead-references](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU memory held by dead references |
| Application | PyTorch 2.14.1+cu130 (`torch.compile` / Dynamo) |
| Upstream report | [pytorch/pytorch#122512](https://github.com/pytorch/pytorch/issues/122512), open since 2024-03-22 (reported on torch 2.2.0) |
| Fix / control | No fix. [PR #122658](https://github.com/pytorch/pytorch/pull/122658) (landed as `09cb42ce`) deletes Dynamo's `graph_out_N` after a graph break; its author says in the issue that it does not solve this. The control is the reporter's own comparison: `loss.backward()` outside the compiled function |
| MemSage status | Reported |

### Summary

When a `torch.compile`d function runs the forward, the loss and `loss.backward()`, and the model's
forward ends in a graph break, Dynamo resumes the compiled code after the break in a generated
function. That function receives the logits as an argument and keeps them until it returns, so
through the whole backward. `del logits` in the user's code cannot reach it. Here the bug holds
128.0 MiB more than the control during backward (169.0 against 41.0 MiB above the resting allocation),
but on torch 2.14.1 the whole-run peak differs by only 16.4 MiB (1,000.2 against 983.9 MiB).

### Root cause

A maintainer's explanation in the issue: Dynamo graph-breaks at `.backward()`, and the code after the
break still holds `logits`. In the reproduction, the generated resume function
`torch_dynamo_resume_in_fused_forward_and_loss_and_backward_at_127` receives the model call's result,
the bf16 logits, as `___stack1` and holds it until it returns. A holder probe during backward found
`___stack1` holding a bf16 [8, 2048, 4096] tensor with the break, no frame holding one without it, and
the user's `logits` holding it in eager mode.

On torch 2.14.1 the compiled loss saves the bf16 logits for its own backward (the reporter's torch 2.2
saved the fp32 log-softmax instead), so both variants hold the logits at the run's peak, inside that
backward. The extra 128 MiB is held only after it, through the rest of the backward.

### Reproduction

- The reporter's two functions, verbatim apart from bf16 autocast: `fused_forward_and_loss_and_backward`
  (bug, backward inside the compiled function) and `fused_forward_and_loss` compiled with
  `loss.backward()` after it returns (control).
- The reporter's model was not published; it is rebuilt from the shapes in the reporter's
  `TORCH_LOGS=aot_graphs` attachments: vocabulary 4096, hidden 512, 2 layers, 4 heads of 128, parallel
  attention and SwiGLU MLP, untied 4096 x 512 head; batch 8 of 2048 tokens; AdamW; 8 steps.
- Deviations: no rotary embeddings, SDPA attention, affine LayerNorm; one explicit
  `torch._dynamo.graph_break()` after the head instead of the reporter's many breaks (it matches the
  reporter's last break, the one that leaves the logits in the resume frame); eager AdamW; torch 2.14.1
  on an RTX PRO 4500 instead of 2.2.0 on an A40.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.14.1+cu130, Triton 3.8.0,
  CPython 3.12.15.

### Measured impact

Measured without MemSage; identical in every launch (3 per variant).

| | Bug | Control |
|---|---|---|
| Peak allocated | 1,048,812,544 B (1,000.2 MiB) | 1,031,642,624 B (983.9 MiB) |
| Peak reserved | 1,044 MiB | 1,108 MiB |
| Held at the head's weight gradient (steps 2-8) | 169.0 MiB | 41.0 MiB |
| Allocated after every step from step 2 | 198,873,088 B | 198,873,088 B |

The held difference, 128.0 MiB, is the bf16 logits (8 x 2048 x 4096 x 2 B).

Four-step triage runs (peak allocated): in eager mode `del logits` saves exactly 134,217,728 B, as in
the report; compiled without a graph break in the model, nothing is held (857.6 MiB fused, 858.5 MiB
separate); compiled with the break, `del logits` moved the peak by 0.5 MiB (999.4 to 999.9 MiB).

### Limitations

- The model is a reconstruction from logged shapes and the graph break is explicit; whether the
  reporter's own graph break still occurs on torch 2.14.1 is unknown.
- On torch 2.14.1 the hold costs only 16.4 MiB of the whole-run peak at these shapes; the evidence
  for the bug is the hold during backward, not the peak.
- The control is the reporter's comparison, not a fixed PyTorch.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` warns that 128.0 MiB is held by `torch.compile`'s resume
frame after a graph break (`___stack1`), not by the user's code, through backward of step 2. It names
the call where the break surfaces (`scenario.py:127`, `logits = model.forward(input_ids)`), says that
`del` cannot free it, and gives the remedy: call `loss.backward()` outside the compiled function, or
remove the graph break. `memsage run --torch` measures the peak exactly (1,000.2 MiB, in backward) and
shows a 128.0 MiB call site in the resume function; by design it does not judge whether a reference is
dead.

### How it was run

`memsage preflight --torch` on the bug, one launch on 2026-11-23, run directly on the workload, not
through the case's controller; it stopped at step 5 of 8, so the workload's own checks did not run.
`memsage run --torch` on the bug, one launch on 2026-11-22, through the case's runtime.

| | `preflight`, 2026-11-23 | `run`, 2026-11-22 |
|---|---|---|
| MemSage build | a MemSage development build | a MemSage development build |
| Python | CPython 3.12.8 | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 | 2.14.1+cu130 |
| Libraries | Triton 3.8.0 | Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### memsage run report

`memsage run --torch` on the bug, 2026-11-22. The full rendered report; Dynamo's
warnings printed before it are left out.

```text
memsage · torch · overhead not measured   collector 11.5 ms CPU/s, peak RSS 54.1 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (no target process sample)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       1,817.2 MiB       highest resident memory of the training process
  /dev/shm        0.059 MiB         1 files this job maps or holds; mount 0% of 31,175.4 MiB used

GPU MEMORY
  GPU peak        1,000.2 MiB       highest allocated bytes observed during recorded step 2; includes the in-step
                                    maximum
  allocator peak  1,000.2 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   1,044.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  994.8 MiB         tracked requested bytes; step 2 in backward; steady 994.8 MiB in backward (steps
                                    2-3), 0 MiB; startup 961.8 MiB in backward; usage layer unavailable (baseline not
                                    yet active)
    ACTIVATION    681.1 MiB         68% of the peak
    INTERMEDIATE  128.0 MiB         13% of the peak
    OPTIMIZER_STATE
                  81.0 MiB          8% of the peak
    PARAMETER     40.5 MiB          4% of the peak
    AUTOGRAD      32.0 MiB          3% of the peak
    TEMPORARY     16.0 MiB          2% of the peak
    GRADIENT      16.0 MiB          2% of the peak
    call site     195.2 MiB         forward:82 <- forward:101 <- build_model.<locals>.Model.forward:98; ACTIVATION; 20%
                                    of the peak; from B's peak, built from step 2
    call site     181.5 MiB         forward:86 <- forward:101 <- build_model.<locals>.Model.forward:98; ACTIVATION; 18%
                                    of the peak
    call site     164.1 MiB         forward:102 <- build_model.<locals>.Model.forward:98 <-
                                    run.<locals>.fused_forward_and_loss_and_; ACTIVATION; 16% of the peak
    call site     128.0 MiB         torch_dynamo_resume_in_fused_forward_and_loss_and_backward_at_127:128; INTERMEDIATE;
                                    13% of the peak
    call site     90.8 MiB          forward:87 <- forward:101 <- build_model.<locals>.Model.forward:98; ACTIVATION; 9%
                                    of the peak
    other sites   235.3 MiB         24% of the peak
  cuda:0 allocator at peak
                  1,044.0 MiB       reserved; read at the boundary after step 2; allocated 230.7 MiB, active 230.7 MiB;
                                    pending free 0 MiB (freed, waiting for other streams); cached free 813.3 MiB: 285.3
                                    MiB in split blocks, 528.0 MiB other; outside the allocator unavailable (no target
                                    process sample)
  cuda:0 outside the allocator
                  unavailable (no target process sample)
                                    outside the allocator: not judged (no target process sample)
  cuda:0 outside the step
                  40.8 MiB          tracked requested bytes, not in the step peaks; setup 40.8 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 961.8 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 186 entries in 3 sequences (matched by order); step 1 -> 2 match
                                    confidence 54.4%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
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

- `GPU peak 1,000.2 MiB ... during recorded step 2`, `step 2 in backward`. The per-phase total
  (994.8 MiB) is 0.5% below it (allocator block rounding).
- `call site 128.0 MiB torch_dynamo_resume_in_fused_forward_and_loss_and_backward_at_127:128;
  INTERMEDIATE`: the logits, in the frame Dynamo generates to resume after the break.
- `NO SUSTAINED GROWTH`, no finding.

### memsage preflight report

`memsage preflight --torch` on the bug, 2026-11-23. The full rendered output;
Dynamo's warnings are cut (`[...]`).

```text
preflight: recording until the target exits, 5 optimizer steps, or 600 s without one (--steps N --seconds M waits longer)
[...]
GPU preflight process-1141721-f1f76da497bc: measured 
  Allocation sites (fixed window, process-wide allocator births):
    allocation sites measured for 5 steps; of the 5 kept in the record: 4 covered, 1 partial from arming, 0 not covered; 3 shown, 2 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
    note: coverage assumes memsage's allocator-history settings stayed in place between boundaries
    note: another thread allocating during a snapshot can move a block to the next step
    Step 1 (allocated since the recording started before the first optimizer step, still live at the step-1 optimizer post-hook, process-wide; partial from arming): 81.3 MiB in 36 blocks
      81.0 MiB  32 blocks, most often 2 KiB (12 of them)  gpu-leak/torch-compile-backward-graph-break-logits/scenario.py:153 in run, allocated by aten::zeros_like
      320 KiB  4 blocks, most often 64 KiB (3 of them)  gpu-leak/torch-compile-backward-graph-break-logits/scenario.py:153 in run, allocated by aten::empty
    Step 2 (allocated since the step-1 post-hook, still live at the step-2 optimizer post-hook, process-wide; covered): 40.5 MiB in 17 blocks
      11.0 MiB  2 × 5.5 MiB  in generated code, allocated by autograd::engine::evaluate_function: CompiledFunctionBackward
        generated code (as read at step 2): buf3 = empty_strided_cuda((2816, 512), (512, 1), torch.float32); written by aten._to_copy (source node: convert_element_type_9)
      8.0 MiB  1 × 8.0 MiB  in generated code, allocated by autograd::engine::evaluate_function: CompiledFunctionBackward
        generated code (as read at step 2): buf3 = empty_strided_cuda((4096, 512), (512, 1), torch.float32); written by aten._to_copy (source node: convert_element_type_9)
      8.0 MiB  1 × 8.0 MiB  in generated code, allocated by autograd::engine::evaluate_function: CompiledFunctionBackward
        generated code (as read at step 2): buf0 = empty_strided_cuda((4096, 512), (512, 1), torch.float32); written by aten.embedding_dense_backward (source node: ge, lt, bitwise_and, ne, bitwise_and_1, unsqueeze, full_default, _unsafe_masked_index_put_accumulate)
      6.0 MiB  2 × 3.0 MiB  in generated code, allocated by autograd::engine::evaluate_function: CompiledFunctionBackward
        generated code (as read at step 2): buf3 = empty_strided_cuda((1536, 512), (512, 1), torch.float32); written by aten._to_copy (source node: convert_element_type_9)
      7.5 MiB  11 blocks in 5 more sites
    Step 3 (allocated since the step-2 post-hook, still live at the step-3 optimizer post-hook, process-wide; covered): 40.5 MiB in 17 blocks
      11.0 MiB  2 × 5.5 MiB  in generated code, allocated by autograd::engine::evaluate_function: CompiledFunctionBackward
        generated code (as read at step 3): buf3 = empty_strided_cuda((2816, 512), (512, 1), torch.float32); written by aten._to_copy (source node: convert_element_type_9)
      8.0 MiB  1 × 8.0 MiB  in generated code, allocated by autograd::engine::evaluate_function: CompiledFunctionBackward
        generated code (as read at step 3): buf3 = empty_strided_cuda((4096, 512), (512, 1), torch.float32); written by aten._to_copy (source node: convert_element_type_9)
      8.0 MiB  1 × 8.0 MiB  in generated code, allocated by autograd::engine::evaluate_function: CompiledFunctionBackward
        generated code (as read at step 3): buf0 = empty_strided_cuda((4096, 512), (512, 1), torch.float32); written by aten.embedding_dense_backward (source node: ge, lt, bitwise_and, ne, bitwise_and_1, unsqueeze, full_default, _unsafe_masked_index_put_accumulate)
      6.0 MiB  2 × 3.0 MiB  in generated code, allocated by autograd::engine::evaluate_function: CompiledFunctionBackward
        generated code (as read at step 3): buf3 = empty_strided_cuda((1536, 512), (512, 1), torch.float32); written by aten._to_copy (source node: convert_element_type_9)
      7.5 MiB  11 blocks in 5 more sites
    Allocation sites, not holders: where the bytes were allocated, not what keeps them alive.
  GPU 0: peak 1,107,796,024 B; final 237,289,476 B
  4 more step comparisons in analysis.json (analysis.increments)
  Process native aggregate (all devices, not per device): CUDA allocations=1,409, frees=1,340, dropped=0, unmatched=0, incomplete=0; spool drops 0; budget exhausted False
  Live storage cut: not_collected
    Full inventory: <capture>
  Limitation: Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
  Details: <capture>
  (reported while the target was still training; the final report is written when it exits)
memsage/retention.py:1045: UserWarning: Accessing the data pointer of FakeTensor is deprecated and will error in PyTorch 2.5. This is almost definitely a bug in your code and will cause undefined behavior with subsystems like torch.compile. Please wrap calls to tensor.data_ptr() in an opaque custom op; If all else fails, you can guard accesses to tensor.data_ptr() on isinstance(tensor, FakeTensor). (Triggered internally at /__w/pytorch/pytorch/c10/core/StorageImpl.cpp:46.)
  ptr = obj.untyped_storage().data_ptr()
memsage · torch preflight · snapshot · process-1141721-f1f76da497bc · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      1,056.5 MiB       tracked peak 1,056.5 MiB at step 2 in backward; by category below, from B's peak,
                                    built from step 2; the peak is the highest bytes at an analysed point on this
                                    device; devices are never summed
    ACTIVATION    647.6 MiB         61% of the tracked peak
    INTERMEDIATE  180.3 MiB         17% of the tracked peak
    OPTIMIZER_STATE
                  81.0 MiB          8% of the tracked peak
    TEMPORARY     64.0 MiB          6% of the tracked peak
    PARAMETER     40.5 MiB          4% of the tracked peak
    AUTOGRAD      32.0 MiB          3% of the tracked peak
    GRADIENT      10.8 MiB          1% of the tracked peak
    call site     176.0 MiB         Runner.call:145 <-
                                    build_model.<locals>.Layer.torch_dynamo_resume_in_forward_at_85:86 <- build_m;
                                    ACTIVATION; 17% of the tracked peak; from B's peak, built from step 2
    call site     152.0 MiB         torch_dynamo_resume_in_forward_at_86:86; INTERMEDIATE 88.0 MiB + TEMPORARY 64.0 MiB;
                                    14% of the tracked peak
    call site     128.0 MiB         Runner.call:145 <-
                                    build_model.<locals>.Model.torch_dynamo_resume_in_forward_at_99:102 <- build_;
                                    ACTIVATION; 12% of the tracked peak
    call site     96.0 MiB          Runner.call:145 <-
                                    build_model.<locals>.Layer.torch_dynamo_resume_in_forward_at_80:82 <- build_m;
                                    ACTIVATION; 9% of the tracked peak
    call site     44.0 MiB          torch_dynamo_resume_in_forward_at_86:87 <-
                                    build_model.<locals>.Layer.torch_dynamo_resume_in_for; ACTIVATION; 4% of the tracked
                                    peak
    other sites   460.5 MiB         44% of the tracked peak
  cuda:0 outside the step
                  40.8 MiB          tracked requested bytes, not in the step peaks; setup 40.8 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 961.8 MiB, is not setup's)

EVIDENCE  observed
  allocation site step 1 · gpu-leak/torch-compile-backward-graph-break-logits/scenario.py:153 in run, allocated by
                  aten::zeros_like
                  81.0 MiB (partial: partial from arming)
                                    32 blocks, most often 2 KiB (12 of them); allocated since the recording started
                                    before the first optimizer step, still live at the step-1 optimizer post-hook,
                                    process-wide; partial from arming
  9 more recorded entries with --verbose

COVERAGE
  allocation sites measured for 5 steps; of the 5 kept in the record: 4 covered, 1 partial from arming, 0 not covered; 3
  shown, 2 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
  lineage not collected (peak copies, copy checks, view pins, live storages); add --gpu-capture

NEXT
  → inspect the capture's detail
    memsage report <capture> --verbose
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <capture>
preflight: WARN
  Model bound automatically: Model and AdamW (custom loop; found by the optimizer's parameters, since no call of the model was seen outside compiled code).
  [warn] GPU memory held only by dead Python references
      128.0 MiB is held by torch.compile's resume frame after a graph break, not by your code, held through backward of step 2, and by nothing else at its end (this call's peak 1,056.5 MiB):
  ___stack1 (128.0 MiB)  in torch_dynamo_resume_in_fused_forward_and_loss_and_backward_at_127, passed in by Dynamo at the graph break at scenario.py:127 (`logits = model.forward(input_ids)`)
      Checked over 5 steps (1 min 53 s).
      -> `del` cannot free it: torch.compile's generated resume function holds it, not a name in your code, until the compiled function returns. Call loss.backward() outside the compiled function, or remove the graph break at scenario.py:127. TORCH_LOGS=graph_breaks shows why the function breaks.
  [pass] GPU memory outside the PyTorch allocator
      No growth in GPU memory the ledger observed outside the PyTorch allocator (families: context, host, linear; 1 device(s) over 1 rank(s); IPC imports and VMM imports not judged: no such call observed), as of step 5.
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 0.0 MiB (0 communicators in the registry), libcublas.so.13 16.3 MiB.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 5 steps (1 min 53 s).
      note: IPC imports were not judged: no IPC call was observed in a process with a step window (workers that never bind, such as torch.multiprocessing children, are not observed).
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (1 min 53 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 1.18 s per process); those steps ran with this memory freed
preflight advisory reports: <capture>
capture: 1 + 0 processes, 686.8 MiB peak (root), complete; stopped at --steps 5
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `[warn] GPU memory held only by dead Python references`: `128.0 MiB is held by torch.compile's resume
  frame after a graph break, not by your code, held through backward of step 2`.
- `___stack1 (128.0 MiB)  in torch_dynamo_resume_in_fused_forward_and_loss_and_backward_at_127, passed in
  by Dynamo at the graph break at scenario.py:127`: the holder and the call where the break surfaces.
- ``-> `del` cannot free it ... Call loss.backward() outside the compiled function, or remove the graph
  break at scenario.py:127. TORCH_LOGS=graph_breaks shows why the function breaks.``
- `Model bound automatically: Model and AdamW (custom loop; found by the optimizer's parameters, since no
  call of the model was seen outside compiled code)`: why the check could run at all here.

### memsage preflight report: rerun on main, 2026-12-05

`memsage preflight --torch` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-05; CPython 3.12.8, PyTorch 2.14.1+cu130, NVIDIA RTX PRO 4500 Blackwell. MemSage's console output as printed; the workload's own lines are cut (`[...]`). The two "Delayed free" lines inside Inductor's generated code are new; they are not part of the bug and are being checked.

```text
[...]
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
preflight: WARN
  Model bound automatically: Model and AdamW (custom loop; found by the optimizer's parameters, since no call of the model was seen outside compiled code).
  [warn] GPU memory held only by dead Python references
      128.0 MiB is held by torch.compile's resume frame after a graph break, not by your code, held through backward of step 2, and by nothing else at its end (this call's peak 1,056.5 MiB):
  ___stack1 (128.0 MiB)  in torch_dynamo_resume_in_fused_forward_and_loss_and_backward_at_127, passed in by Dynamo at the graph break at scenario.py:127 (`logits = model.forward(input_ids)`)
      Checked over 5 steps (1 min 15 s).
      -> `del` cannot free it: torch.compile's generated resume function holds it, not a name in your code, until the compiled function returns. Call loss.backward() outside the compiled function, or remove the graph break at scenario.py:127. TORCH_LOGS=graph_breaks shows why the function breaks.
  Delayed free at cnhtmcy6a6uzjmsu3jrrvsha3x6676cc6b5vzs24watv3c3sqic4.py:179 (Runner.call): `primals_3` holds 32.0 MiB
  in 1 Tensor on cuda:0, 3% of the 1.0 GiB peak of tracked CUDA bytes on cuda:0; Runner.call does not read it after line
  178 but keeps it until line 184 deletes it (pid 937212)
  Delayed free at cnhtmcy6a6uzjmsu3jrrvsha3x6676cc6b5vzs24watv3c3sqic4.py:179 (Runner.call): `tangents_1` holds 32.0 MiB
  in 1 Tensor on cuda:0, 3% of the 1.0 GiB peak of tracked CUDA bytes on cuda:0; Runner.call does not read it after line
  178 but keeps it until line 186 deletes it (pid 937212)
  [pass] GPU memory outside the PyTorch allocator
      No growth in GPU memory the ledger observed outside the PyTorch allocator (families: context, host, linear; 1 device(s) over 1 rank(s); IPC imports and VMM imports not judged: no such call observed), as of step 5.
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 0.0 MiB (0 communicators in the registry), libcublas.so.13 16.3 MiB.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 5 steps (1 min 15 s).
      note: IPC imports were not judged: no IPC call was observed in a process with a step window (workers that never bind, such as torch.multiprocessing children, are not observed).
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (1 min 15 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 1.29 s per process); those steps ran with this memory freed
preflight advisory reports: <capture>
```

### memsage preflight report: rerun on main after memsage-core #1291, 2026-12-06

`memsage preflight --torch --seconds 900` on the bug, one run, with MemSage built from memsage-core `main` at `1c4f3f254` and run on 2026-12-06; CPython 3.12.8, PyTorch 2.14.1+cu130, NVIDIA RTX PRO 4500 Blackwell, driver 595.112.07. The finding is the same. On `549bcb17a` (above), MemSage's own per-module hooks were traced by Dynamo and split the compiled model into more graphs, which kept more memory alive while backward ran: 969,121,280 B were allocated at the head's gradient in steps 2-8, and the workload's own check that steps 2-8 keep the same allocation failed. On `1c4f3f254` those hooks stay out of compiled code: 376,423,936 B at the head's gradient, 328,192 B above the run without MemSage measured for memsage-core#1291 (MemSage's own learning-signal buffers), and all of the workload's checks pass. As on `549bcb17a`, PyTorch still warns once each that Dynamo cannot trace the builtins `posix.getpid`, `_thread.get_ident` and `time.perf_counter_ns`, raised from MemSage's own wrappers of PyTorch's backward entry points (memsage-core#1350); those lines are cut below (`[...]`). The one "Delayed free" line is inside Inductor's generated code (`Runner.call`) and is not part of the bug.

```text
[...]
preflight: WARN
  Model bound automatically: Model and AdamW (custom loop; found by the optimizer's parameters, since no call of the model was seen outside compiled code).
  [warn] GPU memory held only by dead Python references
      128.0 MiB is held by torch.compile's resume frame after a graph break, not by your code, held through backward of step 2, and by nothing else at its end (this call's peak 995.2 MiB):
  ___stack1 (128.0 MiB)  in torch_dynamo_resume_in_fused_forward_and_loss_and_backward_at_127, passed in by Dynamo at the graph break at scenario.py:127 (`logits = model.forward(input_ids)`)
      Checked over 8 steps, to process exit (19.7 s).
      -> `del` cannot free it: torch.compile's generated resume function holds it, not a name in your code, until the compiled function returns. Call loss.backward() outside the compiled function, or remove the graph break at scenario.py:127. TORCH_LOGS=graph_breaks shows why the function breaks.
  Delayed free at cm2vkk3d25ixxrt3qqtecymcqiiqibfv4hwteb2b2cedwc4qvqvg.py:1070 (Runner.call): `mul_6` holds 32.0 MiB in
  1 Tensor on cuda:0, 3% of the 995.2 MiB peak of tracked CUDA bytes on cuda:0; Runner.call does not read it after line
  1069 but keeps it until line 1074 deletes it (pid 1826490)
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 8 (rank 0): libcublas.so.13 16.3 MiB; not growing.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 8 steps, to process exit (19.7 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
  [pass] GPU memory freed only by garbage collection
      No measured garbage collection freed GPU memory (floor 1.0 MiB); not every step of every process was measured.
      Checked over 8 steps, to process exit (19.7 s).
      Not checked: GPU memory freed by garbage collection — the window did not end at a step, so MemSage ran no garbage collection there.
      note: MemSage ran a garbage collection at every step boundary of the window (8 in all, 1.81 s per process); those steps ran with this memory freed
preflight advisory reports: <capture>
```

### memsage preflight report: rerun on main after memsage-core #1352, 2026-12-06

The same command on the bug, one run, with MemSage built from memsage-core `main` at `ae7ecf5c3`, after memsage-core#1352: MemSage's wrappers of `torch.autograd.backward` and `torch.autograd.grad`, and its hooks on the autograd entry points, are now marked `torch.compiler.disable`, so Dynamo skips them when `loss.backward()` is called inside a compiled function. The three Dynamo warnings above are gone: the only line before the report is the workload's own result. The dead-reference finding is the same, at the same 995.2 MiB peak, the report's other lines name the same things (a 32.0 MiB delayed free in Inductor's generated code, 16.3 MiB in cuBLAS outside the allocator), and all of the workload's checks pass, with 376,423,936 B at the head's gradient in steps 2-8 as before. Same environment as the rerun above.

```text
preflight: WARN
  Model bound automatically: Model and AdamW (custom loop; found by the optimizer's parameters, since no call of the model was seen outside compiled code).
  [warn] GPU memory held only by dead Python references
      128.0 MiB is held by torch.compile's resume frame after a graph break, not by your code, held through backward of step 2, and by nothing else at its end (this call's peak 995.2 MiB):
  ___stack1 (128.0 MiB)  in torch_dynamo_resume_in_fused_forward_and_loss_and_backward_at_127, passed in by Dynamo at the graph break at scenario.py:127 (`logits = model.forward(input_ids)`)
      Checked over 8 steps, to process exit (15.9 s).
      -> `del` cannot free it: torch.compile's generated resume function holds it, not a name in your code, until the compiled function returns. Call loss.backward() outside the compiled function, or remove the graph break at scenario.py:127. TORCH_LOGS=graph_breaks shows why the function breaks.
  Delayed free at cvggwatdmlocjm6anvr4a4eyzbyi2n5onnpoc4vu7cvjv6fz4jhy.py:1071 (Runner.call): `mul_6` holds 32.0 MiB in
  1 Tensor on cuda:0, 3% of the 995.2 MiB peak of tracked CUDA bytes on cuda:0; Runner.call does not read it after line
  1069 but keeps it until line 1074 deletes it (pid 1944624)
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 8 (rank 0): libcublas.so.13 16.3 MiB; not growing.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 8 steps, to process exit (15.9 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
  [pass] GPU memory freed only by garbage collection
      No measured garbage collection freed GPU memory (floor 1.0 MiB); not every step of every process was measured.
      Checked over 8 steps, to process exit (15.9 s).
      Not checked: GPU memory freed by garbage collection — the window did not end at a step, so MemSage ran no garbage collection there.
      note: MemSage ran a garbage collection at every step boundary of the window (8 in all, 1.36 s per process); those steps ran with this memory freed
preflight advisory reports: <capture>
```

### How MemSage points to the problem

The warning says outright that the memory is held by `torch.compile`'s generated resume frame, not by
any name in the user's code, and names the line where the graph break surfaces. That explains why
`del logits` does not help, which is what the upstream reporter observed, and it gives the two fixes
that work: move `loss.backward()` out of the compiled function (the reporter's own comparison, which
holds nothing) or remove the graph break, with `TORCH_LOGS=graph_breaks` to find its cause. It names
the call where the break surfaces, not the `graph_break()` inside the model's forward
(`scenario.py:104`). The run report shows the same 128.0 MiB as a call site in the resume function.
