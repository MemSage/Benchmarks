# PyTorch: FlexAttention's backward, called with a precomputed `joint_graph`, still silently runs the dense fallback inside `torch.compile`

[← new-bugs](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Known bug that its fix did not cover, re-reported by us (configuration: a requested optimization silently not applied) |
| Application | PyTorch 2.14.1+cu130, 2.15.0+cu132 (the newest release) and the 2026-12-04 nightly 2.17.0.dev20261204+cu132 (`torch.compile`, FlexAttention); also 2.12.0 |
| Upstream report | [pytorch/pytorch#208385](https://github.com/pytorch/pytorch/issues/208385), open, filed by us; labelled `triaged`, `has workaround` and `release triage`, no comment yet. It follows up [pytorch/pytorch#177869](https://github.com/pytorch/pytorch/issues/177869), closed 2026-03-27 by a fix for another call form |
| Fix / control | No fix for this call form. The control is the call form that [pytorch PR #178357](https://github.com/pytorch/pytorch/pull/178357) made traceable, on the same torch: a different call, not a fixed PyTorch |
| MemSage status | Detected on the nightly (bug and control on one build); Reported on 2.14.1 (bug only) |

The full history, the original report's angle and MemSage's earlier false pass are on the
[configuration page of the same bug](../configuration/pytorch-flex-backward-dense-fallback.md). This
page is the new upstream report.

### Summary

pytorch#177869 reported that calling the FlexAttention backward operator, `flex_attention_backward`,
inside `torch.compile`, as ring attention does, graph-breaks and runs `sdpa_dense_backward`, which
materializes the full float32 score matrix. PR #178357 closed it by making one call form traceable:
`score_mod` as `fw_graph`, no `joint_graph`. The form the reporter used, with `fw_graph` and
`joint_graph` precomputed by `create_fw_bw_graph`, still breaks the graph on 2.14.1, 2.15.0 and the
nightly and runs the dense kernel, with no error and no warning; the loss is the same as with the
fused kernel. In the reproduction each attention backward peaks at 1552.4 MiB above its inputs
(1616.4 MiB for the first), against 16.25 MiB (68.25 MiB for the first) in the traceable form. At the
shape in pytorch#177869, `(1, 24, 8192, 8192)`, the score matrix alone is about 6.4 GB, and longer
sequences run out of memory.

### How MemSage found it

The case of pytorch#177869 runs the reporter's form on torch 2.14.1, which contains PR #178357. Its
probes found that the fix's form compiles there and on 2.12.0, but the reporter's form still breaks
the graph and runs the dense kernel. MemSage's optimization-path check (B13) warns on it on 2.14.1
(an earlier MemSage build had passed it). On 2026-12-06 we re-ran both forms on 2.15.0 and on the
nightly: the fallback is still there, still silent. As pytorch#177869 was closed, we reported
it as a new issue.

### Root cause

Dynamo cannot turn the precomputed `fw_graph` / `joint_graph` arguments into graph inputs. It
graph-breaks ("failed to handle argument for FlexAttentionBackward HOP"), and outside the compiled
graph the operator runs its `CompositeExplicitAutograd` kernel, `sdpa_dense_backward`. With
`torch.compile(fullgraph=True)` the same call raises `torch._dynamo.exc.Unsupported: failed to handle
argument for FlexAttentionBackward HOP ... Missing Dynamo support for FlexAttentionBackward HOP
argument`, so the break is those arguments. The forward has a guard for this case: `flex_attention`
called outside `torch.compile` warns that it "will use an unfused implementation that materializes the
full scores matrix". The backward has none when it falls back after a graph break.

The two forms, as in pytorch#208385's repro:

```python
# Form A (as in #177869): fw_graph / joint_graph precomputed with create_fw_bw_graph.
fw_graph, joint_graph = create_fw_bw_graph(score_mod, examples, ())

@torch.compile
def backward_a(q, k, v, out, lse, grad_out, grad_lse, fw_graph, joint_graph, mask, scale):
    return flex_attention_backward(q, k, v, out, lse, grad_out, grad_lse, fw_graph, joint_graph,
                                   mask, scale, {}, (), ())

# Form B (the form #178357 made traceable): score_mod as fw_graph, no joint_graph.
@torch.compile
def backward_b(q, k, v, out, lse, grad_out, mask, scale):
    return flex_attention_backward(q, k, v, out, lse, grad_out, None, score_mod, None,
                                   mask, scale, {}, (), ())
```

The issue asks, in order of preference, for a warning when `flex_attention_backward` runs
`sdpa_dense_backward` from a compiled region after a graph break, as the forward warns, so that the
silent memory cliff becomes visible; or for the precomputed-`joint_graph` form to be made traceable,
or rejected with a clear error that points to the #178357 form. If that form is simply not supported,
a note in the docs or in the error would be enough.

### Reproduction

- The issue's standalone repro: one compiled backward of each form, `B, H, S, D = 1, 8, 4096, 64`,
  bf16, causal block mask; it prints the peak above the inputs and Dynamo's graph-break count.
- The case's workload, as on the configuration page: a two-layer attention model (8 heads x 64,
  sequence 4096, batch 1), AdamW, 8 steps, attention backward through the operator in one of the two
  forms; 16 attention backwards per run.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), driver 595.112.07. The version runs
  without MemSage on CPython 3.12.8; the repro and the runs under MemSage on the nightly on CPython
  3.14.10 (triton 3.9.0).

### Measured impact

Without MemSage, the case's workload, one run of each form per torch, 2026-12-06. "First / others" is
the peak above the inputs of the first of the 16 attention backwards and of the other 15. "Graph
breaks" is all of Dynamo's graph breaks in the run, the FlexAttentionBackward one in parentheses.

| torch | Form | Graph breaks (FlexAttentionBackward) | Dense backward calls | Peak per attention backward, first / others | Step time (steps 2-8) | Loss at step 8 |
|---|---|---|---|---|---|---|
| 2.14.1+cu130 | A (reporter's) | 10 (1) | 16 of 16 | 1616.4 / 1552.4 MiB | 14.6-15.8 ms | 4.8691 |
| 2.14.1+cu130 | B (PR #178357's) | 0 | 0 | 68.25 / 16.25 MiB | 4.4-5.4 ms | 4.8691 |
| 2.15.0+cu132 (newest release) | A | 9 (1) | 16 of 16 | 1616.4 / 1552.4 MiB | 14.5-15.8 ms | 4.8691 |
| 2.15.0+cu132 | B | 0 | 0 | 68.25 / 16.25 MiB | 4.3-6.1 ms | 4.8691 |
| 2.17.0.dev20261204+cu132 (nightly) | A | 8 (1) | 16 of 16 | 1616.4 / 1552.4 MiB | 14.5-15.6 ms | 4.8691 |
| 2.17.0.dev20261204+cu132 | B | 0 | 0 | 68.25 / 16.25 MiB | 4.3-5.6 ms | 4.8691 |

The float32 score matrix is 512 MiB at this shape. The total of graph breaks falls from release to
release, but the FlexAttentionBackward break and the dense fallback remain, and form A's steps take
about three times as long. The issue's standalone repro on the nightly: form A 1548.2 MiB above the
inputs with 7 graph breaks, one of them "failed to handle argument for FlexAttentionBackward HOP";
form B 12.1 MiB with none; the largest difference in dq, dk and dv between them 0.00390625 (bf16
rounding). Earlier probes found the same on 2.12.0.

### Limitations

- The operator is private API (`torch._higher_order_ops.flex_attention.flex_attention_backward`);
  calling it directly is what ring attention does, but upstream has said it is not blessed.
- One shape (8 heads x 4096 tokens), one GPU model, one run per form and torch; the version runs are
  outside the case's harness. The case does not reach an OOM.
- No fixed PyTorch exists for form A; the control is a different call.
- Under MemSage the nightly is an unvalidated torch: the GPU allocation trace was off in every launch.

## Part 2: MemSage report

### Verdict

**Detected on the nightly; Reported on 2.14.1.** On torch 2.17.0.dev20261204+cu132, `memsage
preflight --torch --steps 5`, one launch per arm on one build, warns on the bug in its
optimization-path check (B13): "flex_attention ran its unfused implementation, which materializes the
full score matrix; its unfused backward ran in 10 calls", with measured coverage over 5 steps. On the
control, run the same way, B13 passes with measured coverage: "No flex_attention call ran the unfused
implementation." No other check warned in either launch, so the control has no finding about the bug.
The control's report as a whole is INCONCLUSIVE, "No process has a usable GPU training capture":
MemSage treats this torch as unvalidated, so its GPU allocation trace was off in every launch. B13
does not use that trace. Under the status terms of these pages the control is clean, because B13, the
check that reports this bug, passed with measured coverage. The case's own assessor is stricter: it
requires the whole report to pass, so it marks the control `incomplete`. On torch
2.14.1 the same MemSage commit warned on the bug in the same words (10 unfused backward calls); the
control was not run on that build, so there it is Reported. B13 counts the graph breaks but does not
tie them to the fallback ("whether that caused the unfused calls is not established").

### How it was run

`memsage preflight --torch --steps 5 [--seconds 1800] --output DIR --command -- PYTHON -s workload.py
--form {reporter,fixed} --steps 8 --monitored`, then `memsage report DIR`, 2026-12-06, MemSage built
from memsage-core main `7d1c9638a` against each torch. For the nightly the build needed a local
one-line CMake change that raised MemSage's Torch C++ standard to C++20 (torch 2.15 and later declare
it in a way that commit did not read; MemSage itself was fixed on 2026-12-07, after these runs).

- Bug: the first launch reached no optimizer step within preflight's 600 s no-step guard (the first
  compile) and judged nothing. It was rerun with `--seconds 1800`, which only raises that limit, and
  ran its 5 steps, the first 396 s.
- Control: the first launch ended with a segmentation fault (exit 139) after 10 s, before any step;
  the crash did not recur on the rerun, and its cause is not known. The rerun, with the default limit,
  ran its 5 steps, the first 125 s.
- On 2.14.1 (CPython 3.14.4, triton 3.8.0), one bug launch: 6 steps, the first 581 s, almost all of it
  the first compile.

| | |
|---|---|
| Python | CPython 3.14.10 (nightly); CPython 3.14.4 (2.14.1) |
| PyTorch | 2.17.0.dev20261204+cu132, triton 3.9.0; 2.14.1+cu130, triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.112.07 |

### memsage preflight report

Nightly, bug (`--seconds 1800`), the preflight section:

```text
preflight: WARN
  [warn] Requested optimizations that did not run
      flex_attention ran its unfused implementation, which materializes the full score matrix; its unfused backward ran in 10 calls. In the measured steps Dynamo left 6 frame(s) uncompiled (Attempt to trace generator) and counted 7 graph break(s); whether that caused the unfused calls is not established.
      Checked over 5 steps (5 microsteps, 6 min 37 s).
      -> flex_attention is fused only inside compiled code. Check that the function calling it is compiled and stays compiled: Dynamo stops compiling a function after too many recompilations (varying shapes), and a graph break at the call leaves the operator running its unfused implementation even inside a compiled function. TORCH_LOGS=recompiles,graph_breaks shows which.
      note: torch 2.17.0.dev20261204+cu132 was observed, but the check was tested with torch 2.14.
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (5 microsteps, 6 min 37 s).
```

Nightly, control, the preflight section:

```text
preflight: INCONCLUSIVE
  No process has a usable GPU training capture.
  [pass] Requested optimizations that did not run
      No flex_attention call ran the unfused implementation.
      Checked over 5 steps (5 microsteps, 2 min 6 s).
      note: torch 2.17.0.dev20261204+cu132 was observed, but the check was tested with torch 2.14.
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (5 microsteps, 2 min 6 s).
```

Both reports go on with "capture unavailable: No GPU training capture
(training_capture_manifest_missing)". The 2.14.1 bug report is quoted on the
[configuration page](../configuration/pytorch-flex-backward-dense-fallback.md#memsage-preflight-report);
its warning is the same, with 8 graph breaks counted.

Key lines:

- `[warn] Requested optimizations that did not run`: `flex_attention ran its unfused implementation,
  which materializes the full score matrix; its unfused backward ran in 10 calls`, over 5 measured
  steps (2 layers x 5 steps).
- `counted 7 graph break(s); whether that caused the unfused calls is not established`: MemSage sees
  the graph breaks but does not claim the link; the run without MemSage shows it is the
  FlexAttentionBackward break.
- Control: `No flex_attention call ran the unfused implementation.`, measured over the same 5 steps.
- `No process has a usable GPU training capture.` and `the check was tested with torch 2.14`: the
  limits of the run on an unvalidated torch; the first is why the control's report is INCONCLUSIVE.

### How MemSage points to the problem

The warning names the optimization that was requested and did not run, the fused FlexAttention
kernel; what ran instead, the unfused implementation that materializes the full score matrix; and
how often, in the backward only. Its remedy names the two ways a compiled call loses the fused
kernel, a graph break at the call or too many recompilations, and `TORCH_LOGS=recompiles,graph_breaks`
to tell which. MemSage does not establish which one it is; Dynamo's graph-break counters, read
without MemSage, show the FlexAttentionBackward break on the precomputed `fw_graph` / `joint_graph`
arguments. Since PyTorch warns only for the forward's fallback, this warning is the one
signal of the backward's: the gap the upstream report asks PyTorch to close.
