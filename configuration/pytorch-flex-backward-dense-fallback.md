# PyTorch: a compiled FlexAttention backward silently runs the dense fallback

[← configuration](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Configuration (a requested setting silently not applied) |
| Application | PyTorch 2.14.1 (cu130), triton 3.8.0 |
| Upstream report | [pytorch/pytorch#177869](https://github.com/pytorch/pytorch/issues/177869), closed 2026-03-27 by PR #178357, which makes another call form traceable. The reporter's form still falls back on 2.12.0, 2.14.1, 2.15.0 (the newest release) and the 2026-12-04 nightly; nothing on the issue says so yet, and no new report has been filed |
| Fix / control | No fix for the reporter's call form. The control is the call form that [pytorch PR #178357](https://github.com/pytorch/pytorch/pull/178357) (`0cd7fb61`, 2026-03-26, in v2.12.0 and v2.13.0) made traceable, on the same torch: a different call, not a fixed PyTorch |
| MemSage status | Reported (one bug launch; the control was not run on that build) |

### Summary

A ring-attention style model calls the FlexAttention backward operator directly inside
`torch.compile`. The call graph-breaks, and the operator runs its unfused Python kernel
`sdpa_dense_backward`, which materializes the full float32 score matrix. Nothing fails and no
warning is printed: the loss is the same as with the fused kernel. Each attention backward needs
1552.4 MiB above its inputs, against 16.25 MiB for the traceable call form (3 of 3 runs each, twice).
At the reporter's shape, `(1, 24, 8192, 8192)`, the score matrix alone is about 6.4 GB, and longer
sequences run out of memory.

### Root cause

Dynamo cannot turn the `fw_graph` / `joint_graph` produced by `create_fw_bw_graph`, or the
`mask_mod` function inside `block_mask.as_tuple()`, into graph inputs. It graph-breaks ("failed to
handle argument for FlexAttentionBackward HOP"), and the operator falls back to its
`CompositeExplicitAutograd` kernel, `sdpa_dense_backward`. PR #178357 makes one call form traceable
(`fw_graph=score_mod`, `joint_graph=None`, `grad_logsumexp=None`). The reporter's form, with a
precomputed `joint_graph`, still falls back on torch 2.12.0, 2.14.1, 2.15.0 and the 2026-12-04
nightly, so the silent dense fallback depends on the call form, not on the torch version.

```python
# bug: the reporter's form
fw_graph, joint_graph = create_fw_bw_graph(score_mod, examples, ())
@torch.compile
def compiled_backward(q, k, v, out, lse, grad_out, grad_lse, fw_graph, joint_graph,
                      block_mask, scale, kernel_options, score_buffers, mask_buffers):
    return flex_attention_backward(q, k, v, out, lse, grad_out, grad_lse, fw_graph,
                                   joint_graph, block_mask, scale, kernel_options,
                                   score_buffers, mask_buffers)

# control: the form of pytorch PR #178357
@torch.compile
def backward(q, k, v, out, lse, grad_out):
    return flex_attention_backward(q, k, v, out, lse, grad_out, None, score_mod, None,
                                   mask_tuple, scale, {}, (), ())
```

### Reproduction

- A two-layer attention model (8 heads x 64, hidden 512, vocabulary 256, random init, seed 0),
  sequence 4096, batch 1, AdamW, 8 steps on CUDA. Attention is an `autograd.Function`: forward
  through the compiled public `flex_attention` (`return_lse=True`), backward through the operator
  called directly in one of the two forms above.
- Deviations from the report: a tiny model and sequence 4096 instead of the reporter's ring
  attention at 8192 on H20 GPUs; torch 2.14.1 instead of 2.9.1.
- Environment: NVIDIA RTX PRO 4500 Blackwell (32 GB), CPython 3.14.4, torch 2.14.1+cu130, triton 3.8.0.

### Measured impact

Without MemSage, two sets of 3 runs of each form (6 per form). Every run of a form gave the counts in
its row; counts are per run (8 steps x 2 layers). "Graph breaks" is all of Dynamo's graph breaks in the run, with the
FlexAttentionBackward one in parentheses:

| Form | Graph breaks (FlexAttentionBackward) | Dense backward calls | Peak per attention backward | Step time (steps 2-3) |
|---|---|---|---|---|
| reporter's (bug) | 10 (1) | 16 of 16 | 1552.4 MiB | 14.6-15.9 ms |
| PR #178357's (control) | 0 | 0 | 16.25 MiB | 4.4-5.2 ms |

On the newest PyTorch release (2.15.0) and a nightly, with 2.14.1 again as a reference, one run of each
form on 2026-12-06, the same workload without MemSage, on CPython 3.12.8 for every row (the case's
runs in the table above used CPython 3.14.4):

| torch | Form | Graph breaks (FlexAttentionBackward) | Dense backward calls | Peak per attention backward | Loss at step 8 |
|---|---|---|---|---|---|
| 2.14.1+cu130 | reporter's | 10 (1) | 16 of 16 | 1552.4 MiB | 4.8691 |
| 2.14.1+cu130 | PR #178357's | 0 | 0 | 16.25 MiB | 4.8691 |
| 2.15.0+cu132 (newest release) | reporter's | 9 (1) | 16 of 16 | 1552.4 MiB | 4.8691 |
| 2.15.0+cu132 | PR #178357's | 0 | 0 | 16.25 MiB | 4.8691 |
| 2.17.0.dev20261204+cu132 (nightly, `c9373e99f2`) | reporter's | 8 (1) | 16 of 16 | 1552.4 MiB | 4.8691 |
| 2.17.0.dev20261204+cu132 | PR #178357's | 0 | 0 | 16.25 MiB | 4.8691 |

The total graph-break count falls from release to release, but the FlexAttentionBackward break and
the dense fallback remain.

## Part 2: MemSage report

### Verdict

**Reported.** With MemSage built from main on 2026-12-06, the optimization-path check (B13) of
`memsage preflight --torch` warns on the bug: "flex_attention ran its unfused implementation, which
materializes the full score matrix; its unfused backward ran in 10 calls", with measured coverage.
The control was not run on that build. On an earlier build (2026-11-13) B13 passed the bug with
measured coverage, a false pass; that was fixed before this run.

### How it was run

`memsage preflight --torch --steps 5 --output DIR --command -- PYTHON -s workload.py --form reporter
--steps 8 --monitored`, the workload binding model and optimizer itself, then `memsage report`.

| | |
|---|---|
| MemSage | built from memsage-core `main` at `7d1c9638a` (2026-12-06), GPU analysis built in |
| Python | CPython 3.14.4 |
| PyTorch | 2.14.1 (cu130), triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell |

### memsage run report

Not run for this case.

### memsage preflight report

2026-12-06, one bug launch. Under MemSage the first training step took 581 s, almost all of it the
first compile; the other five took 29-52 ms. The first compile was not timed without MemSage, so how
much of the 581 s is MemSage's own cost is not known. The headline and the `[warn]` check as printed (excerpt):

```text
preflight: WARN
  [warn] Requested optimizations that did not run
      flex_attention ran its unfused implementation, which materializes the full score matrix; its unfused backward ran in 10 calls. In the measured steps Dynamo left 6 frame(s) uncompiled (Attempt to trace generator) and counted 8 graph break(s); whether that caused the unfused calls is not established.
      Checked over 5 steps (5 microsteps, 9 min 42 s).
      -> flex_attention is fused only inside compiled code. Check that the function calling it is compiled and stays compiled: Dynamo stops compiling a function after too many recompilations (varying shapes), and a graph break at the call leaves the operator running its unfused implementation even inside a compiled function. TORCH_LOGS=recompiles,graph_breaks shows which.
```

No other check warned.

### How MemSage points to the problem

The warning names the requested optimization that did not run (the fused FlexAttention kernel),
what ran instead (the unfused implementation, which materializes the full score matrix) and how
often (10 unfused backward calls in the 5 measured steps). It also reports the graph breaks Dynamo
counted in those steps, without claiming they caused the fallback. Its remedy points at the two
ways a compiled call loses the fused kernel, a graph break at the call or too many recompilations,
and at `TORCH_LOGS=recompiles,graph_breaks` to tell which. MemSage does not establish which one it
is: it counts 8 graph breaks but says their link to the unfused calls is not established. The
measurement without MemSage (Part 1) shows it is the FlexAttentionBackward graph break.
