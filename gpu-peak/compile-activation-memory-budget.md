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
warning that the peak is too high.

### How it was run

`memsage run --torch` on the bug program, one launch, 2026-11-25.

| | |
|---|---|
| MemSage build | MemSage build `30fe9325` (1.0.0), MemScope analysis and deep provider |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0, transformers 5.22.2 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

`memsage run --torch` on the bug program, one launch, 2026-11-25, MemSage build `30fe9325`. The
text below is `memsage report` on that capture.

```text
memsage · torch · overhead not measured   collector 14.9 ms CPU/s, peak RSS 78.6 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (reserved changing)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       2,072.5 MiB       highest resident memory of the training process
  /dev/shm        0 MiB             1 files this job maps or holds (1 unlinked, size unknown); mount 0% of 31,175.4 MiB
                                    used

GPU MEMORY
  GPU peak        1,350.2 MiB       highest allocated bytes observed during recorded step 2; includes the in-step
                                    maximum
  allocator peak  1,350.2 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   1,560.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  1,347.7 MiB       tracked requested bytes; step 2 in backward; steady 1,347.7 MiB in backward (steps
                                    2-3), 0 MiB; startup 1,250.1 MiB in backward; batches during step 2 unknown (no
                                    batch from a DataLoader was seen); usage layer unavailable (baseline not yet active)
    TEMPORARY     1,034.9 MiB       77% of the peak
    GRADIENT      97.5 MiB          7% of the peak
    PARAMETER     97.5 MiB          7% of the peak
    ACTIVATION    85.6 MiB          6% of the peak
    AUTOGRAD      32.0 MiB          2% of the peak
    call site     172.0 MiB         recomputed layers.*.mlp mul ← forward:164 <- forward:311 <- __call__:111; TEMPORARY;
                                    13% of the peak; from B's peak, built from step 2
    call site     172.0 MiB         recomputed layers.*.mlp.act_fn silu ← forward:103 <- forward:164 <- forward:311;
                                    TEMPORARY; 13% of the peak
    call site     172.0 MiB         recomputed layers.*.mlp.gate_proj mm ← forward:164 <- forward:311 <- __call__:111;
                                    TEMPORARY; 13% of the peak
    call site     172.0 MiB         recomputed layers.*.mlp.up_proj mm ← forward:164 <- forward:311 <- __call__:111;
                                    TEMPORARY; 13% of the peak
    call site     97.5 MiB          PreTrainedModel.cuda:3649 <- run:62 <- run:71; PARAMETER; 7% of the peak
    other sites   562.1 MiB         42% of the peak
  cuda:0 allocator at peak
                  1,560.0 MiB       reserved; read at the boundary after step 2; allocated 259.1 MiB, active 259.1 MiB;
                                    pending free 0 MiB (freed, waiting for other streams); cached free 1,300.9 MiB: 14.9
                                    MiB in split blocks, 1,286.0 MiB other; outside the PyTorch allocator ~252.0 MiB
                                    (target-process NVML, sampled 0.2 s earlier)
  cuda:0 outside the allocator
                  unavailable (reserved changing)
                                    outside the allocator: not judged (reserved changing)
  cuda:0 outside the step
                  97.6 MiB          tracked requested bytes, not in the step peaks; setup 97.6 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 1,250.1 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 5,408 entries in 2 sequences (matched by order); step 1 -> 2 match
                                    confidence 98.7%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>
```

Key lines:

- `GPU peak 1,350.2 MiB` and `step 2 in backward`: the exact peak and its phase.
- `TEMPORARY 1,034.9 MiB 77% of the peak`: the peak is transient backward memory.
- The four `call site 172.0 MiB recomputed layers.*.mlp ...` lines (`mul`, `act_fn silu`,
  `gate_proj mm`, `up_proj mm`): the largest sites are activations recomputed in the compiled
  backward.

### memsage preflight report

Not run for this case.

### How MemSage points to the problem

The report places the peak in backward and labels its largest sites as recomputed MLP layers
(`recomputed layers.*.mlp`, 172.0 MiB each). Many recomputed layers alive at once in a compiled
backward point at the partitioner's save-versus-recompute choice, which `activation_memory_budget`
controls. Raising the budget (0.15) makes the partitioner save the residual path and brings the peak
down to 521.3 MiB.
