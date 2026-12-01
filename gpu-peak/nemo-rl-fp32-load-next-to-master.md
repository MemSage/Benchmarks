# NeMo-RL: an fp32 model load next to AdamW doubles parameter and optimizer-state memory

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | NeMo-RL automodel backend (load-dtype pattern emulated), transformers 5.22.2, PyTorch 2.14.1+cu130 |
| Upstream report | [NVIDIA-NeMo/RL#2865](https://github.com/NVIDIA-NeMo/RL/issues/2865), open; no fix merged |
| Fix / control | None merged; candidate PRs NeMo-RL #3156 and #2888 change only the fp32-master-weights path, not plain AdamW. The control is the report's "modified to bf16 load" column |
| MemSage status | Reported |

### Summary

NeMo-RL's automodel backend hard-codes the model load dtype to fp32 and computes in bf16. With a plain
`torch.optim.AdamW`, the parameters, their gradients and both AdamW states are then fp32, each twice
its bf16 size, and the whole training step sits on top of that. On Qwen2.5-0.5B the peak is
14,082.1 MiB against 9,832.5 MiB with a bf16 load (ratio 1.43). This reproduction covers only the
plain-AdamW half of the report, not its TE `FusedAdam` master-weights claim.

### Root cause

The load dtype is fixed at fp32 in `nemo_rl/models/automodel/setup.py`, while compute runs in bf16.
Every parameter, gradient and AdamW state is therefore stored in fp32. Of the 4,249.6 MiB peak
difference, 2,964,197,376 B are the doubled parameters and states; the rest is the fp32 gradients
(+988,065,536 B) and autocast's bf16 weight copies. On the plain-AdamW path a bf16 load is not a safe
fix: small updates underflow in bf16 storage, which is why NeMo-RL keeps fp32 there.

### Reproduction

- `Qwen/Qwen2.5-0.5B` built from its config (random weights), trained for 8 steps on one fixed batch of
  2 x 1024 tokens with `labels = input_ids`, `torch.optim.AdamW(lr=1e-5)` (CUDA `foreach` default).
- Bug: fp32 load, bf16 compute under `torch.autocast`. Control: bf16 load, bf16 compute.
- Deviations: one GPU, no FSDP2, no NeMo-RL and no GRPO; the fp32-parameter, bf16-compute pattern is
  emulated with `torch.autocast`; a 0.5B model instead of the report's. The TE `FusedAdam` half is not
  covered (its TransformerEngine package was not built).
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB); torch 2.14.1+cu130, Triton 3.8.0,
  transformers 5.22.2, CPython 3.12.15.

### Measured impact

Measured without MemSage; identical peak bytes in every launch (3 per variant).

| | Bug (fp32 load) | Control (bf16 load) |
|---|---|---|
| Peak allocated | 14,766,137,856 B (14,082.1 MiB) | 10,310,074,368 B (9,832.5 MiB) |
| Peak reserved | 15,533,604,864 B (14,814.0 MiB) | 11,058,282,496 B (10,546.0 MiB) |
| Parameters | 1,976,131,072 B fp32 | 988,065,536 B bf16 |
| AdamW states | 3,952,262,144 B fp32 | 1,976,131,072 B bf16 |
| Allocated between steps 3-8 | 6,700,359,680 B | 3,710,205,440 B |
| Loss after 8 steps | 9.9021 | 11.6195 |

A contributor on the issue measured 9.310 against 4.697 GiB on an RTX 4090 with the same parameter and
state sizes.

### Limitations

- Only the plain-AdamW half of the report.
- The control is the report's comparison, not a fix: on this path the fp32 load is intended, and the
  bf16 control's loss falls more slowly.
- A random-weight 0.5B model, one GPU, one host, one torch version.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` measured the exact peak, 14,082.1 MiB, placed it in backward, and
listed as its largest sites the fp32 parameters and both Adam states, 1,884.6 MiB each: the three
tensors the fp32 load doubles. It does not show the load dtype and gives no warning about the peak;
the doubling is established against the bf16-load control (9,832.5 MiB).

### How it was run

`memsage run --torch` on the bug, one launch, 2026-11-25. An earlier verification on 2026-11-10 with an
older build ran the bug and the control three times each.

| | 2026-11-25 run | 2026-11-10 run |
|---|---|---|
| MemSage build | `30fe9325` (1.0.0, MemScope analysis and deep provider) | `95c86a8d` (1.0.0, MemScope analysis) |
| Python | CPython 3.12.15 | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 | 2.14.1+cu130 |
| Libraries | transformers 5.22.2, Triton 3.8.0 | the same |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | the same model |

### What MemSage reported on the bug

2026-11-25 (build `30fe9325`): exact peak 14,082.1 MiB in backward; the fp32 parameters and both Adam
states, 1,884.6 MiB each, are its largest sites. It also printed `POTENTIAL MEMORY LEAK DETECTED` for
host memory at `Linear.__init__` (model construction), which is not this bug.

The 2026-11-10 rendered report (build `95c86a8d`), where both Adam states were one site at the
`optimizer.step()` line (`run:75`, 3,769.2 MiB, exactly the two fp32 states):

```text
NO SUSTAINED GROWTH
No sustained CUDA growth over steps 3-8
  GPU peak        14,082.1 MiB      highest allocated bytes observed during recorded step 3; includes the in-step
                                    maximum
  cuda:0 peak by phase
                  13,991.4 MiB      tracked requested bytes; step 2 in backward; steady 13,991.4 MiB in backward (steps
                                    2-3), 0 MiB; startup 10,190.3 MiB in backward; usage layer unavailable (baseline not
                                    yet active)
    call site     3,769.2 MiB       run:75 <- run:71 <- main:115; 27% of the peak; from B's peak, built from step 2
    call site     2,134.5 MiB       Qwen2MLP.forward:46 <- Qwen2DecoderLayer.forward:288 <-
                                    GradientCheckpointingLayer.__call__:111; 15% of the peak
    call site     1,187.0 MiB       fixed_cross_entropy:42 <- ForCausalLMLoss:72 <- Qwen2ForCausalLM.forward:460; 8% of
                                    the peak
    call site     856.7 MiB         Qwen2ForCausalLM.forward:456 <- can_return_tuple.<locals>.wrapper:943 <- run:68; 6%
                                    of the peak
    other sites   6,044.1 MiB       43% of the peak
```

### How MemSage points to the problem

The report lists the parameters and each Adam state as separate 1,884.6 MiB sites. For a 0.5B-parameter
model that size is 4 bytes per element, so a user can see that weights and optimizer states are held
in fp32 while the model computes in bf16. That leads to the load dtype chosen when the model is built,
and to the trade-off the issue discusses: load in bf16, or keep fp32 only where master weights need it.

### Control

Not rerun on 2026-11-25. On 2026-11-10 (build `95c86a8d`, 3 launches) MemSage reported the control's
peak exactly, 9,832.5 MiB, also in backward of step 2 (steady 9,750.7 MiB); its largest site was
`Qwen2MLP.forward:46`, 1,434,451,968 B (14%). Neither report names a finding; both carry
`NO SUSTAINED GROWTH`.

### What the report does and does not say

- It shows the exact peak and that the parameters and Adam states are its largest holders.
- It does not show their dtype, or say that a bf16 load would halve them.
- Both variants peak in backward; the amplification shows by comparing the two reports.

### Verification record

| Date | Build | Launches | Outcome |
|---|---|---|---|
| 2026-11-10 | `95c86a8d` | bug and control without MemSage, 3 each | 6/6 reproduced, identical peak bytes |
| 2026-11-10 | `95c86a8d` | bug under `run --torch` x3 | 3/3 exact peak in backward, all 8 steps captured |
| 2026-11-10 | `95c86a8d` | control under `run --torch` x3 | 3/3 exact peak in backward, all 8 steps captured |
| 2026-11-25 | `30fe9325` | bug under `run --torch` x1 | exact peak in backward; parameters and Adam states named |
