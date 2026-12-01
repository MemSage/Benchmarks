# PyTorch: `activation_memory_budget = 0.05` raises the compiled backward peak 4x over 0.15

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | PyTorch 2.14.1+cu130, Triton 3.8.0, transformers 5.22.2 (issue reported on torch 2.14.0, transformers 5.17.0) |
| Upstream report | [pytorch/pytorch#197838](https://github.com/pytorch/pytorch/issues/197838), open; no fix |
| Fix / control | No fix. The control is the report's comparison point, budget 0.15, the lowest peak of its sweep |
| MemSage status | Reported |

### Summary

Under `torch.compile`, `torch._functorch.config.activation_memory_budget` asks the partitioner to save
at most that share of the activations and recompute the rest. On a small Llama, lowering the budget
from 0.15 to 0.05 raises the backward peak about 4x: the whole-run peak is 1,350.2 MiB against
521.3 MiB, and the incremental peak above the resident level 1,144,089,088 B against 274,902,016 B
(4.16x). Nothing is retained: the recomputed tensors are freed during backward.

### Root cause

As traced by two commenters on the issue: at 0.05 the knapsack saves no tensor of the residual path
(the MLP `down_proj` outputs), so the backward recomputes a long chain of layers up front, and their
recomputed gate, SiLU and up-projection intermediates are live together until each layer's backward.
At 0.15 every layer saves its `down_proj` output and the chain never forms.

### Reproduction

- The reporter's reproducer: `LlamaModel(LlamaConfig(hidden_size=256, intermediate_size=688,
  num_hidden_layers=32, num_attention_heads=8, num_key_value_heads=8, vocab_size=1000,
  use_cache=False))`, random weights, `torch.compile(backend="aot_eager", dynamic=False)`,
  `last_hidden_state.sum().backward()` on a (2, 1024) input.
- Bug: budget 0.05. Control: budget 0.15. One process per budget, 8 steps.
- Deviations: an SGD step after each backward; 8 steps in one process instead of a warmup plus five
  measured steps; the whole-run peak instead of the incremental one (every step from step 2 starts at
  the same 271,682,560 B, so the two differ by that constant); newer torch and transformers. Only
  `aot_eager` is covered, not the report's inductor row.
- Hardware: NVIDIA RTX PRO 4500 Blackwell (32 GB). Runtime: CPython 3.12.15.

### Measured impact

Without MemSage, identical in every launch:

| | bug (0.05) | control (0.15) |
|---|---|---|
| peak allocated | 1,415,771,648 B (1,350.2 MiB) | 546,584,576 B (521.3 MiB) |
| peak reserved | 1,635,778,560 B (1,560.0 MiB) | 692,060,160 B (660.0 MiB) |
| allocated at every step boundary from step 2 | 271,682,560 B | 271,682,560 B |
| incremental peak (the report's metric) | 1,144,089,088 B | 274,902,016 B |

The reporter measured 1,144.1 against 274.8 MB on torch 2.14.0.

### Limitations

- One small synthetic model, one backend (`aot_eager`), one host, one torch version.
- The control is the report's comparison point, not a fix.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported the exact GPU peak, 1,350.2 MiB, in backward, and named
its largest sites as recomputed activations (`recomputed layers.*.mlp`, 172.0 MiB each). It gives no
warning that the peak is too high; the 2.6x excess over budget 0.15 shows by comparison with the
control.

### How it was run

`memsage run --torch` on the bug program, one launch, 2026-11-25. The control was not rerun.

| | |
|---|---|
| MemSage build | MemSage build `30fe9325` (1.0.0), MemScope analysis and deep provider |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0, transformers 5.22.2 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

Earlier record (2026-11-10): `memsage run --torch`, MemSage build `95c86a8d` (1.0.0), stock build with
MemScope analysis, driver 615.71.09.

### What MemSage reported on the bug

- GPU peak 1,350.2 MiB, exact, in backward (step 2).
- Largest sites at the peak named as recomputed MLP layers, `recomputed layers.*.mlp`, 172.0 MiB each.
- Memory left after each step is flat; no growth.

On the earlier build (2026-11-10) the same peak and phase were reported, but 1,105,998,956 B (78%) of
the peak had no call site ("no call site (not captured budget)"), and the only named site was
`OpOverload.__call__:916` with 81,481,728 B.

### How MemSage points to the problem

The report places the peak in backward and labels its largest sites as recomputed MLP layers (`recomputed layers.*.mlp`, 172.0 MiB each). Many recomputed layers alive at once in a compiled backward point at the partitioner's save-versus-recompute choice, which `activation_memory_budget` controls. Raising the budget (0.15 in the control) makes the partitioner save the residual path and brings the peak down to 521.3 MiB.

### Control

Not rerun on 2026-11-25. In the 2026-11-10 record, budget 0.15 gave a peak equal to its workload's,
521.3 MiB (phase row 545,896,056 B), also in backward of step 2, 3/3 launches. The phase does not
separate the variants; the peak bytes do.

### What the report does and does not say

- It gives the exact peak in backward and identifies the memory at it as recomputed MLP activations.
- It does not say that the budget setting causes the extra recomputation, or that the peak is
  abnormal; the verdict is about growth (`NO SUSTAINED GROWTH`) and names no finding.

### Verification record

| Date | Mode | Launches | Outcome |
|---|---|---|---|
| 2026-11-25 | `memsage run --torch`, bug | 1 | exact peak in backward; sites named as recomputed MLP layers |
| 2026-11-10 | no MemSage, bug and control | 3 + 3 | 6/6 reproduced, identical peak bytes |
| 2026-11-10 | `memsage run --torch`, bug | 3 | exact peak in backward 3/3, capture complete |
| 2026-11-10 | `memsage run --torch`, control | 3 | exact peak in backward 3/3, capture complete |
