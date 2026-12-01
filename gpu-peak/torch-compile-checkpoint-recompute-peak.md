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
`forward:51`, 2,434.0 and 2,126.0 MiB) reached from both passes. It does not say that the memory is
recomputation, and it gives no warning that the peak is too high. `memsage preflight --torch` could
not run this workload on an earlier build.

### How it was run

`memsage run --torch` on the bug program, one launch, 2026-11-25.

| | |
|---|---|
| MemSage build | MemSage build `30fe9325` (1.0.0), MemScope analysis and deep provider |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

`memsage preflight --torch` was run once, on 2026-11-03, MemSage build `0ac10780` (1.0.0) built with a
workaround compiler flag (`-fno-optimize-sibling-calls`), driver 615.71.09; it was not run on
2026-11-25.

### memsage run report

`memsage run --torch` on the bug program, one launch, 2026-11-25, MemSage build `30fe9325`. The text
below is `memsage report` on that capture. Lines 92 and 95 of the script are the two passes, 85 the
`checkpoint` call, 51 and 62 the attention and the SwiGLU input projection in `Block.forward`.

```text
memsage · torch · overhead not measured   collector 11.7 ms CPU/s, peak RSS 78.9 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (reserved changing)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       2,016.6 MiB       highest resident memory of the training process
  /dev/shm        0 MiB             1 files this job maps or holds (1 unlinked, size unknown); mount 0% of 31,175.4 MiB
                                    used

GPU MEMORY
  GPU peak        15,304.9 MiB      highest allocated bytes observed during recorded step 2; includes the in-step
                                    maximum
  allocator peak  15,304.9 MiB      the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   16,512.0 MiB      allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak     15,304.9 MiB      cuda:0 (GPU-…) allocated, whole run; reserved 16,512.0 MiB; lower bound
                                    (reset_race_possible)
  cuda:0 peak by phase
                  15,297.9 MiB      tracked requested bytes; step 2 in backward; steady 15,297.9 MiB in backward (steps
                                    2-3), 0 MiB; startup 14,983.7 MiB in backward; batches during step 2 unknown (no
                                    batch from a DataLoader was seen); usage layer unavailable (baseline not yet active)
    TEMPORARY     14,063.5 MiB      92% of the peak
    ACTIVATION    530.0 MiB         3% of the peak
    OPTIMIZER_STATE
                  314.2 MiB         2% of the peak
    INPUT         178.0 MiB         1% of the peak
    PARAMETER     157.1 MiB         1% of the peak
    call site     4,950.0 MiB       forward:62 <- _pass:85 <- forward:95; TEMPORARY; 32% of the peak; from B's peak,
                                    built from step 2
    call site     2,434.0 MiB       forward:51 <- _pass:85 <- forward:95; TEMPORARY; 16% of the peak
    call site     2,126.0 MiB       forward:51 <- _pass:85 <- forward:92; TEMPORARY; 14% of the peak
    call site     1,920.0 MiB       forward:49 <- _pass:85 <- forward:92; TEMPORARY; 13% of the peak
    call site     819.0 MiB         forward:59 <- _pass:85 <- forward:95; TEMPORARY; 5% of the peak
    other sites   3,048.9 MiB       20% of the peak
  cuda:0 allocator at peak
                  16,512.0 MiB      reserved; read at the boundary after step 2; allocated 874.4 MiB, active 874.4 MiB;
                                    pending free 0 MiB (freed, waiting for other streams); cached free 15,637.6 MiB:
                                    561.6 MiB in split blocks, 15,076.0 MiB other; outside the PyTorch allocator ~136.0
                                    MiB (target-process NVML, sampled 0.1 s earlier)
  cuda:0 outside the allocator
                  unavailable (reserved changing)
                                    outside the allocator: not judged (reserved changing)
  cuda:0 outside the step
                  335.1 MiB         tracked requested bytes, not in the step peaks; setup 335.1 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 14,983.7 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 1,796 entries in 3 sequences (matched by order); step 1 -> 2 match
                                    confidence 35.3%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>
```

Key lines:

- `GPU peak 15,304.9 MiB` and `step 2 in backward`: the exact peak and its phase.
- `TEMPORARY 14,063.5 MiB 92% of the peak`: the peak is transient backward memory, not retained.
- `call site 4,950.0 MiB forward:62 <- _pass:85 <- forward:95` and `forward:51 <- _pass:85 <-
  forward:95` / `<- forward:92`: forward lines of the blocks, reached through the `checkpoint` call,
  from both passes (92 and 95) in the same backward peak.
- `NO SUSTAINED GROWTH`: nothing accumulates across steps.

### memsage preflight report

`memsage preflight --training --steps 8` on the bug program, one launch, 2026-11-03, build `0ac10780`.
Excerpt as recorded; the full report was not kept:

```text
inconclusive(no_steps): no optimizer step for 600 s; UNAVAILABLE capture unavailable; no GPU peak; no workload result
```

Key lines:

- `inconclusive(no_steps)` after 731 s, exit 0: no optimizer step reached preflight before its 600 s
  no-step guard, so it gave no GPU peak and says nothing about this bug.

### How MemSage points to the problem

The run report shows that the backward peak is 92% TEMPORARY memory, allocated at the blocks' own
attention and MLP lines and reached through the `checkpoint` call from both passes. Transient backward
memory at forward lines under `checkpoint` is the signature of recomputation, and the two passes
appearing in the same peak point at the compiled graph that joins them. That leads to the issue's
workaround: a graph break between the passes, which drops the peak to 5,567 MiB.
