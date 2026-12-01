# PyTorch: two checkpointed passes in one compiled graph multiply the backward peak

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.14.1+cu130, Triton 3.8.0 (issue reported on 2.9.1 and 2.13.0) |
| Upstream report | [pytorch/pytorch#193193](https://github.com/pytorch/pytorch/issues/193193), open, no fix |
| Fix / control | No fix. Controls: the issue's workaround, `torch._dynamo.graph_break()` between the two passes, and eager mode |
| MemSage status | Reported |

### Summary

A stack of blocks, each under non-reentrant `torch.utils.checkpoint`, runs twice in one training step
(once without and once with cross-attention context, the contrastive-plus-caption structure). When
`torch.compile` puts both passes in one graph, the compiled backward holds a recompute working set
several blocks deep instead of about one block. The peak is 15,305 MiB against 6,464 MiB in eager
mode and 5,567 MiB with a graph break between the passes. Nothing is retained: memory saved for
backward stays at or below eager's, and the excess exists only inside backward.

### Root cause

The issue reports the excess as transient, inside the compiled backward, with `empty_strided_cuda` in
the generated backward as the out-of-memory site. Either traversal alone compiles normally. The cause
inside AOTAutograd or Inductor is not established, by the issue or by this verification. A graph
break between the passes removes the bug, so any tool that makes Dynamo break the graph hides it.

### Reproduction

- The issue's own script, unchanged: 12 pre-norm blocks (RMSNorm, SDPA, gated attention, qk-norm,
  SwiGLU) with a cross-attention sublayer on every second block, each block under
  `checkpoint(blk, x, context, use_reentrant=False)`; bf16 autocast, AdamW, B=512, L=128, D=512;
  8 optimizer steps.
- Bug: both passes in one compiled graph. Control: the same plus a graph break between the passes.
  Eager: no compile.
- The workload checks Dynamo's graph-break and graph counts (bug 0 / 1, control 1 / 2, eager 0 / 0).
- Hardware: NVIDIA RTX PRO 4500 Blackwell (32 GB). Runtime: CPython 3.12.15, torch 2.14.1+cu130,
  triton 3.8.0.

### Measured impact

Without MemSage, identical in every launch:

| | bug | graph-break control | eager |
|---|---|---|---|
| peak allocated | 16,048,335,872 B (15,305 MiB) | 5,837,727,744 B (5,567 MiB) | 6,778,302,464 B (6,464 MiB) |
| peak reserved | 16,512 MiB | 6,296 MiB | 6,738 MiB |
| saved for backward | 2,898 MiB | 2,707 MiB | 3,217 MiB |
| step time | about 603 ms | about 609 ms | about 1,052 ms |

### Limitations

- One shape (B=512, L=128, D=512, depth 12), one dtype, one host, one torch version.
- The controls are a workaround and eager mode, not a fixed PyTorch.
- The verification shows the peak is transient backward memory; it does not show that it is a
  multi-block recompute working set.
- Timings are approximate (shared machine).
- The issue's script has no license statement.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported the exact GPU peak, 15,304.9 MiB, in backward, with
14,063.5 MiB (92%) of it TEMPORARY, at the blocks' own lines (`forward:62`, 4,950.0 MiB, and
`forward:51`, 2,434.0 MiB) reached from both passes. It does not say that the memory is
recomputation, and it gives no warning that the peak is too high; the excess shows by comparison
with the controls.

### How it was run

`memsage run --torch` on the bug program, one launch, 2026-11-25. The controls were not rerun; their
MemSage figures below are from the 2026-11-03 record.

| | |
|---|---|
| MemSage build | MemSage build `30fe9325` (1.0.0), MemScope analysis and deep provider |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

Earlier record (2026-11-03): `memsage run --torch`, MemSage build `0ac10780` (1.0.0) built with a
workaround compiler flag (`-fno-optimize-sibling-calls`) because the stock build of that date captured
nothing on this workload; driver 615.71.09.

### What MemSage reported on the bug

- GPU peak 15,304.9 MiB, exact, in backward of step 2.
- TEMPORARY 14,063.5 MiB, 92% of the peak.
- Largest sites: `forward:62` (the SwiGLU input projection) 4,950.0 MiB and `forward:51` (the
  attention) 2,434.0 MiB, via the `checkpoint` call and both passes.
- Memory left after each step is flat; no growth.

Rendered excerpt (2026-11-03 record; the 2026-11-25 run gave the same peak, share and sites):

```text
NO SUSTAINED GROWTH
No sustained CUDA growth over steps 3-8
  GPU peak        15,304.9 MiB      highest allocated bytes observed during recorded step 2
  cuda:0 peak by phase
                  15,297.9 MiB      tracked requested bytes; step 2 in backward
    TEMPORARY     14,063.5 MiB      92% of the peak; largest: forward:62 <- _pass:85
                                    <- forward:95 4,950.0 MiB, forward:51 <- _pass:85 <- forward:92 2,434.0 MiB,
                                    forward:51 <- _pass:85 <- forward:92 1,988.0 MiB
```

Lines 92 and 95 of the script are the two passes, 85 the `checkpoint` call, 51 and 62 the attention
and SwiGLU projection in `Block.forward`.

### How MemSage points to the problem

The report shows that the backward peak is 92% TEMPORARY memory, allocated at the blocks' own attention and MLP lines and reached through the `checkpoint` call from both passes. Transient backward memory at forward lines under `checkpoint` is the signature of recomputation, and the two passes appearing in the same peak point at the compiled graph that joins them. That leads to the issue's workaround: a graph break between the passes, which in the control drops TEMPORARY to 35% and the peak to 5,567 MiB.

### Control

Not rerun on 2026-11-25. In the 2026-11-03 record, every monitored launch matched its workload's peak:

| | bug | graph-break control | eager |
|---|---|---|---|
| peak step and phase | step 2, backward | step 2, backward | step 2, backward |
| TEMPORARY at the peak | 14,063.5 MiB, 92% | 1,944.3 MiB, 35% | none |
| largest category | TEMPORARY | ACTIVATION | ACTIVATION |

### What the report does and does not say

- It gives the exact peak, places it in backward and shows it is transient TEMPORARY memory at the
  blocks' lines, from both passes.
- It does not say the memory is a recompute working set, or that it is abnormal; the verdict is about
  growth (`NO SUSTAINED GROWTH`) and names no finding.
- The peak is marked a lower bound (`reset_race_possible`); it equalled the workload's value in every
  launch.
- `memsage preflight --torch` could not run this workload on the 2026-11-03 build (no optimizer step
  arrived before its 600 s guard; no GPU peak). It was not run on 2026-11-25.
- On the 2026-11-03 build, 7 of 15 monitored captures failed to finalize; their evidence matched.

### Verification record

| Date | Mode | Launches | Outcome |
|---|---|---|---|
| 2026-11-25 | `memsage run --torch`, bug | 1 | exact peak in backward, 92% TEMPORARY at the blocks' lines |
| 2026-11-03 | no MemSage, 3 variants | 3 x 3 | 9/9 reproduced, identical bytes |
| 2026-11-03 | `memsage run --torch`, bug | 9 | same evidence 9/9; capture finalized 5/9 |
| 2026-11-03 | `memsage run --torch`, control | 3 | same evidence 3/3; finalized 2/3 |
| 2026-11-03 | `memsage run --torch`, eager | 3 | same evidence 3/3; finalized 1/3 |
| 2026-11-03 | `memsage preflight --torch`, bug | 1 | no steps after 731 s, no GPU peak |
