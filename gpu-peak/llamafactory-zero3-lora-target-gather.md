# LlamaFactory: Qwen3.5 MoE LoRA on `q_proj,v_proj` under ZeRO-3 keeps every frozen layer's gathered experts

[← gpu-peak](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU peak memory |
| Application | LlamaFactory (gradient-checkpointing function at `dffd958e`), transformers 5.22.2, peft 0.21.2, DeepSpeed 0.19.9 (ZeRO-3), PyTorch 2.14.1+cu130 |
| Upstream report | [hiyouga/LlamaFactory#10591](https://github.com/hiyouga/LlamaFactory/issues/10591), open; no fix PR |
| Fix / control | No fix. The control is the workaround a LlamaFactory collaborator gave on the issue: add the linear-attention projections to `lora_target`, so every layer is trainable and checkpointed |
| MemSage status | Reported |

### Summary

LlamaFactory checkpoints only the decoder layers that have a trainable parameter. With LoRA on
`q_proj,v_proj`, only Qwen3.5's full-attention layers are trainable, so the linear-attention layers
run without checkpointing and with gradients enabled. Autograd then saves their ZeRO-3-gathered MoE
expert weights for backward, and DeepSpeed's release after forward frees nothing. In the
reproduction the peak is 6,244.4 MiB against 4,566.3 MiB with the workaround (1,678.1 MiB more, inside
the step). The upstream report is an out-of-memory error on Qwen3.5-122B-A10B on 8 A100.

### Root cause

Qwen3.5 interleaves three linear-attention layers with one full-attention layer. LoRA on
`q_proj,v_proj` reaches only the full-attention layers, and LlamaFactory's
`get_custom_gradient_checkpointing_func` checkpoints only layers with trainable parameters. In the
un-checkpointed linear-attention layers, the MoE experts multiply by the packed 3-D expert weights,
and autograd saves those weights (views of the ZeRO-3-gathered storage) for the input gradient.
DeepSpeed's release after forward (`param.data = empty`) then frees nothing, and each layer's gathered
experts stay on the GPU until its backward. A saved-tensor hook counted 2,304 MiB of gathered expert
storage saved in the first forward (12 layers x 192 MiB), and 0 in the control.

### Reproduction

- Model: `Qwen3_5MoeForCausalLM`, scaled down, random bf16 weights: hidden 1024, 16 layers in the
  stock `lllf` x 4 pattern, 64 experts, top-8, `moe_intermediate_size` 512, a 512 shared expert,
  vocabulary 32000; 192 MiB of expert weights per layer.
- Set up as LlamaFactory does: MoE block as a ZeRO-3 leaf module, reentrant gradient checkpointing
  through LlamaFactory's function (used unchanged), `enable_input_require_grads()`, LoRA r 8,
  alpha 16. ZeRO-3 bf16 with pinned `offload_param: cpu`. DeepSpeed's engine with torch AdamW,
  1 x 1024 random tokens per step, 8 steps.
- Bug: `lora_target` `q_proj,v_proj` (layers 3, 7, 11, 15 trainable). Control: also
  `in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj` (every layer trainable).
- Deviations: a scaled-down model; world size 1 with CPU parameter offload so every gather is a real
  GPU allocation (a 2-rank run without offload agreed: 8,130.1 vs 6,350.5 MiB); LlamaFactory's trainer
  is not run, only its checkpointing function and setup calls; newer library versions than reported.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB); transformers 5.22.2, peft 0.21.2,
  DeepSpeed 0.19.9, torch 2.14.1+cu130, Triton 3.8.0, CPython 3.12.15.

### Measured impact

Measured without MemSage; identical bytes in every launch (3 per variant).

| | Bug (`q_proj,v_proj`) | Control (workaround) |
|---|---|---|
| Peak allocated | 6,547,765,248 B (6,244.4 MiB) | 4,788,146,688 B (4,566.3 MiB) |
| Peak reserved | 6,542 MiB | 4,606 MiB |
| Allocated at start of steps 2-8 | 1,072,777,216 B (1,023.1 MiB) | 1,088,736,256 B (1,038.3 MiB) |
| Gathered expert storage saved in first forward | 2,415,919,104 B (2,304 MiB) | 0 |

The peak difference is 1,759,618,560 B (1,678.1 MiB). Between steps the control holds 15.2 MiB more,
its extra adapters and their optimizer states.

### Limitations

- One scaled-down model, world size 1 with parameter offload, one host, one version of each library.
- The control is a workaround that trains more parameters, not a fix; losses differ slightly from
  step 2 on.
- The runs were on a shared machine with other jobs on the GPU.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` measured the exact peak, 6,244.4 MiB, placed it in backward, and
named the gathered experts as its largest call site: `NoGatherCoalescedHandle.__init__:105`,
2,769.0 MiB, 44% of the peak, the place where ZeRO-3 gathers of offloaded parameters allocate their
full GPU tensors. It raises no finding (`NO SUSTAINED GROWTH`) and gives no warning about the peak.

### How it was run

`memsage run --torch` on the bug, one launch, 2026-11-25, then `memsage report` on the capture.
`memsage preflight` was not run. An earlier verification on 2026-11-10 (build `95c86a8d`, three
launches) gave the same peak in backward, with the same gather split into two sites, 1,963.5 and
805.5 MiB.

| | |
|---|---|
| MemSage build | `30fe9325` (1.0.0, MemScope analysis) |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | transformers 5.22.2, peft 0.21.2, DeepSpeed 0.19.9, Triton 3.8.0 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 |

### memsage run report

`memsage run --torch` on build `30fe9325`, launched 2026-11-25; the text is `memsage report --color never <capture>` on that capture (paths shortened).

```text
memsage · torch · overhead not measured   collector 15.5 ms CPU/s, peak RSS 79.1 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (reserved changing)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       6,650.3 MiB       highest resident memory of the training process

GPU MEMORY
  GPU peak        6,244.4 MiB       highest allocated bytes observed during recorded step 2; includes the in-step
                                    maximum
  allocator peak  6,244.4 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   6,542.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  6,241.1 MiB       tracked requested bytes; step 2 in backward; steady 6,241.1 MiB in backward (steps
                                    2-3), 0 MiB; startup 5,518.2 MiB in backward; batches during step 2 unknown (no
                                    batch from a DataLoader was seen); usage layer unavailable (baseline not yet active)
    ACTIVATION    5,148.8 MiB       82% of the peak
    INPUT         808.7 MiB         13% of the peak
    INTERMEDIATE  250.0 MiB         4% of the peak
    call site     2,769.0 MiB       NoGatherCoalescedHandle.__init__:105 <- _no_gather_coalesced:914 <-
                                    Init._convert_to_deepspeed_p; ACTIVATION 1,963.5 MiB + INPUT 805.5 MiB; 44% of the
                                    peak; from B's peak, built from step 2
    call site     953.7 MiB         DeepSpeedZeroOptimizer_Stage3._setup_for_real_optimizer:782 <-
                                    DeepSpeedZeroOptimizer_Stage3.__i; ACTIVATION; 15% of the peak
    call site     320.0 MiB         NoGatherHandle.__init__:74 <- _no_gather_coalesced:913 <-
                                    Init._convert_to_deepspeed_param.<loca; ACTIVATION; 5% of the peak
    call site     192.0 MiB         grouped_mm:7168 (torch) <- _grouped_mm:347 <- _grouped_linear:383 <-
                                    grouped_mm_experts_forward:; ACTIVATION; 3% of the peak
    call site     192.0 MiB         grouped_mm:7168 (torch) <- _grouped_mm:347 <- _grouped_linear:383 <-
                                    grouped_mm_experts_forward:; ACTIVATION; 3% of the peak
    other sites   1,814.4 MiB       29% of the peak
  cuda:0 allocator at peak
                  6,542.0 MiB       reserved; read at the boundary after step 2; allocated 1,024.5 MiB, active 1,024.5
                                    MiB; pending free 0 MiB (freed, waiting for other streams); cached free 5,517.5 MiB:
                                    159.5 MiB in split blocks, 5,358.0 MiB other; outside the PyTorch allocator ~72.0
                                    MiB (target-process NVML, sampled 0.5 s earlier)
  cuda:0 outside the allocator
                  unavailable (reserved changing)
                                    outside the allocator: not judged (reserved changing)
  cuda:0 outside the step
                  5,357.5 MiB       tracked requested bytes, not in the step peaks; setup 5,357.5 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 5,518.2 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 11,715 entries in 4 sequences (matched by order); step 1 -> 2 match
                                    confidence 59.3%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
                                    confidence 100%); baseline partly dynamic: 6 entries, 0.014 MiB

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch <your training command>
```

Key lines:

- `GPU peak        6,244.4 MiB`: the exact peak.
- `step 2 in backward`: the peak is in backward, when the frozen experts gathered in forward should already be released.
- `call site     2,769.0 MiB       NoGatherCoalescedHandle.__init__:105 <- _no_gather_coalesced:914`: the gathered MoE experts, 44% of the peak.
- `call site     320.0 MiB         NoGatherHandle.__init__:74 <- _no_gather_coalesced:913`: further gathered parameters at the same peak.

### memsage preflight report

Not run for this case.

### How MemSage points to the problem

The report shows that the backward peak is dominated by ZeRO-3 gathers of the MoE experts
(`NoGatherCoalescedHandle.__init__`, 2,769.0 MiB), memory that should be released after each layer's
forward. A user sees that gathered frozen weights survive into backward, which leads to the layers
that are not checkpointed (those without LoRA adapters) and to the workaround of adding their
projections to `lora_target`.
