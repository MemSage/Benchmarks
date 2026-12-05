# verl: collected micro-batch outputs keep the autograd graph

[← gpu-dead-references](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU memory held by dead references |
| Application | verl at `bb3d9b43` (the fix's first parent), FSDP engine (`verl/workers/engine/fsdp/transformer_impl.py`), with transformers 4.56.1 and peft 0.17.1 |
| Upstream report | [verl-project/verl#6698](https://github.com/verl-project/verl/issues/6698), fixed by [PR #6699](https://github.com/verl-project/verl/pull/6699) (`dbbf0853`, merged 2026-06-12; in v0.9.0, not in v0.8.0) |
| Fix / control | The same tree with PR #6699's change: the collected outputs are detached |
| MemSage status | Reported |

### Summary

verl's FSDP engine runs one actor update as many micro-batches and keeps every micro-batch's output
until the batch ends. At the buggy commit those outputs' `log_probs` are still attached to autograd,
so each one keeps its graph alive. With LoRA and activation checkpointing each graph keeps the embedding
output and a same-size buffer from backward: +256 MiB per micro-batch in the reproduction, a step-3
peak of 5,714.0 MiB against 4,946.0 MiB with the fix (4 micro-batches). The issue reports about
0.27 GiB per micro-batch, from 24.8 to 64 GiB and then out of memory, and 16.2 GiB flat after the fix.

### Root cause

```python
# verl/workers/engine/fsdp/transformer_impl.py at bb3d9b43 (abridged)
for micro_batch in micro_batches:
    loss, meta_info = self.forward_step(...)   # meta_info["model_output"]["log_probs"].grad_fn is set
    loss.backward()
    output_lst.append(meta_info)
return postprocess_batch_func(output_lst=output_lst, ...)
```

The values in `output_lst` are read again; the graph behind them is not. With LoRA the embedding output
requires grad, so each retained graph holds two `[tokens, hidden]` bf16 tensors. They are freed only
when the batch's outputs are, so the memory is bounded by the batch. Unlike a plain dead variable, the
name is still used, so the remedy is `detach()`, not `del`.

### Reproduction

- verl's own `FSDPEngineWithLMHead.train_batch` (FSDP2, world size 1, `sft_loss`) on a random-weight
  Qwen3: 2 layers, hidden 4096, LoRA r=8 on all linear layers, verl's default non-reentrant
  checkpointing. Each batch is 4 micro-batches of 16,384 tokens (the issue's hidden size and maximum
  packed length).
- Bug: verl at `bb3d9b43`. Control: the same tree with PR #6699's change, which reproduces the fix
  commit's file.
- Deviations: 2 layers and an 8,192-token vocabulary instead of Qwen3-8B; 4 micro-batches instead of
  about 400; SFT instead of GRPO loss; SDPA instead of flash attention; one process; torch 2.9.1
  instead of 2.8.0.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.9.1+cu128, transformers 4.56.1,
  peft 0.17.1, CPython 3.12.8.

### Measured impact

Measured without MemSage; 3 launches per arm with identical memory readings (losses differ slightly
after step 1).

| | Bug | Control (PR #6699) |
|---|---|---|
| Allocated before micro-batches 1-4, step 3 | 541.8, 801.4, 1,057.4, 1,313.5 MiB | 541.8, 801.4, 801.4, 801.5 MiB |
| Peak, step 3 | 5,714.0 MiB | 4,946.0 MiB |

Each micro-batch after the second adds 256 MiB in the bug and nothing with the fix; the peaks differ by
3 x 256 = 768 MiB. The 259.6 MiB rise before micro-batch 2 is on both arms (read from the code as the
loop's own `loss` keeping the previous graph; not tested) and is not counted as the bug.

### Limitations

- A 2-layer model with 4 micro-batches, one process, one host; the issue's scale (about 400
  micro-batches on Qwen3-8B) is not run.
- SFT loss and SDPA instead of the issue's GRPO and flash attention.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch`'s late-release check warns that 768.0 MiB in six 128.0 MiB
storages, last used in backward, stayed allocated across step 2's peak (5,714.0 MiB); that is exactly
the retained memory. It names what holds them: the autograd graph of
`output_lst[2]['model_output']['log_probs']` in `FSDPEngine.forward_backward_batch`. Builds before
holder naming reported the same 768.0 MiB with "holder unknown". `memsage run --torch` measures the
peak (5,714.0 MiB) but does not point to this memory: its growth evidence names three sampled sites
that are not the retention.

### How it was run

`memsage preflight --torch --steps 3` and `memsage run --torch` on the bug, one launch each, on
2026-11-25, run directly on the workload with verl's buggy tree.

| | `preflight` | `run` |
|---|---|---|
| MemSage build | a 2026-11-25 development build that adds holder naming | a MemSage development build |
| Python | CPython 3.12.8 | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 | 2.9.1+cu128 |
| Libraries | transformers 4.56.1; peft 0.17.1; verl `bb3d9b43` | the same |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB | the same |

### memsage run report

`memsage run --torch` on the bug, 2026-11-25. The full rendered report; verl's own
log lines printed before it are left out, and the long file paths in the suspects are shortened.

```text
memsage · torch · overhead not measured   collector 17.1 ms CPU/s, peak RSS 82.5 MiB
────────────────────────────────────────────────────────────────────────────
NOT EVALUATED
CUDA growth not evaluated: too few steps for a full window

CPU MEMORY
  host peak       3,137.0 MiB       highest resident memory of the training process

GPU MEMORY
  GPU peak        5,714.0 MiB       highest allocated bytes observed during recorded step 1; includes the in-step
                                    maximum
  allocator peak  5,714.0 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   6,620.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak     5,714.0 MiB       cuda:0 (GPU-…) allocated, whole run; reserved 6,620.0 MiB; lower bound
                                    (reset_race_possible)
  cuda:0 peak by phase
                  5,707.0 MiB       tracked requested bytes; step 1 in backward; steady 5,714.0 MiB in backward (steps
                                    2-3), -7.0 MiB; startup 5,707.0 MiB in backward; batches during step 1 unknown (no
                                    batch from a DataLoader was seen)
    ACTIVATION    3,230.0 MiB       57% of the peak
    INTERMEDIATE  801.3 MiB         14% of the peak
    TEMPORARY     768.0 MiB         13% of the peak
    AUTOGRAD      523.6 MiB         9% of the peak
    INPUT         384.1 MiB         7% of the peak
    call site     768.0 MiB         ~PowBackward0 ← Linear.forward:771 <- Qwen3Attention.forward:229 <-
                                    deprecate_kwarg.<locals>.wra; TEMPORARY; 13% of the peak; from step 1's startup peak
    call site     642.0 MiB         sdpa_attention_forward:83 <- Qwen3Attention.forward:216 <-
                                    deprecate_kwarg.<locals>.wrapper.<loc; ACTIVATION; 11% of the peak
    call site     512.0 MiB         ToCopyBackward0 ← Qwen3RMSNorm.forward:61 <- Qwen3Model.forward:421 <-
                                    check_model_inputs.<local; AUTOGRAD; 9% of the peak
    call site     512.0 MiB         embedding:2542 (torch) <- Qwen3Model.forward:371 <-
                                    check_model_inputs.<locals>.wrapper:1064 <- ; INPUT 384.0 MiB + ACTIVATION 128.0
                                    MiB; 9% of the peak
    call site     451.5 MiB         FSDPParam._init_sharded_param:371 (torch) <- apply_fsdp2:581 <-
                                    FSDPEngine._build_fsdp_module:42; ACTIVATION; 8% of the peak
    other sites   2,821.5 MiB       49% of the peak
  cuda:0 allocator at peak
                  6,612.0 MiB       reserved; read at the boundary after step 1; allocated 1,568.3 MiB, active 1,568.3
                                    MiB; pending free 0 MiB (freed, waiting for other streams); cached free 5,043.7 MiB:
                                    321.7 MiB in split blocks, 4,722.0 MiB other; outside the PyTorch allocator ~870.0
                                    MiB (target-process NVML, sampled 0.1 s later)
  cuda:0 outside the allocator
                  unavailable (reserved changing)
                                    outside the allocator: not judged (reserved changing)
  cuda:0 outside the step
                  2,489.9 MiB       tracked requested bytes, not in the step peaks; setup 2,489.9 MiB (until the first
                                    training signal; includes step 1's forward); load 515.5 MiB at step 1; setup's call
                                    sites not known (step 1's recorded peak, 5,707.0 MiB, is not setup's)
  GPU peak baseline
                  built             built at step 2: 396,826 entries in 14 sequences (matched by order); step 1 -> 2
                                    match confidence 96.6%; step 2 -> 3 match confidence 100.0%; validated at step 3
                                    (match confidence 100%)

NEXT
  → inspect holder entries and per-step detail
    memsage report --verbose <capture>
    machine-readable: memsage report --json <capture>
    verify with a bounded diagnostic run (command template): memsage preflight --torch workload.py <same arguments>

=== MemSage growth and object evidence ===
╔════════════════════════════════════════════════════════════════════╗
║  ⚠  POTENTIAL MEMORY LEAK DETECTED (3 suspects)                    ║
║     Evidence: potential leak at Qwen3RotaryEmbedding.forward       ║
║               (transformers/models/qwen3/modeling_qwen3.py:327)    ║
║               (allocated without the GIL, sampled)                 ║
╚════════════════════════════════════════════════════════════════════╝
Suspect #1  [GROWING SITE]  Qwen3RotaryEmbedding.forward (transformers/models/qwen3/modeling_qwen3.py:327) (allocated without the GIL, sampled)
  Evidence      : potential leak at Qwen3RotaryEmbedding.forward
                  (transformers/models/qwen3/modeling_qwen3.py:327) (allocated
                  without the GIL, sampled); in 1 growth window
  Window 1      : about 77.0 MiB not freed of about 82.0 MiB allocated,
                  estimated from 46 samples; retention not measured (cut:
                  deadline)
  Native stack  : libcublas.so.12+0x54f682 <- libcublas.so.12+0x5391cf <-
                  libcublas.so.12+0x553cac <- libcublas.so.12+0x5554e9 (2 of 5
                  unwound samples)
  Native stack  : libcublas.so.12+0x53a1e0 <- libcublas.so.12+0x546e08 <-
                  libcublas.so.12+0x59d2e9 <- libcublas.so.12+0x53a10f (1 of 5
                  unwound samples)
  Native stack  : libcublas.so.12+0x53a17e <- libcublas.so.12+0x546e08 <-
                  libcublas.so.12+0x59d2e9 <- libcublas.so.12+0x53a10f (1 of 5
                  unwound samples)
  Native stack  : libcublas.so.12+0x54fbeb <- libcublas.so.12+0x5391cf <-
                  libcublas.so.12+0x553cac <- libcublas.so.12+0x5554e9 (1 of 5
                  unwound samples)
Suspect #2  [GROWING SITE]  expand_as_nested (verl/utils/torch_functional.py:1002) (allocated without the GIL, sampled)
  Evidence      : potential leak at expand_as_nested
                  (verl/utils/torch_functional.py:1002) (allocated without the
                  GIL, sampled); in 1 growth window
  Window 1      : about 52.8 MiB not freed of about 52.8 MiB allocated,
                  estimated from 67 samples; retention not measured (cut:
                  deadline)
  Native stack  : libcuda.so.595.99.02+0x29957f <- libcuda.so.595.99.02+0x260fb5
                  <- libcuda.so.595.99.02+0x2bfe8b <-
                  libcuda.so.595.99.02+0x2c0c76 (8 of 11 unwound samples)
  Native stack  : libcuda.so.595.99.02+0x4d0326 <- libcuda.so.595.99.02+0x4b2419
                  <- libcuda.so.595.99.02+0x4c30ec <-
                  libcuda.so.595.99.02+0x2991d6 (1 of 11 unwound samples)
  Native stack  : libcuda.so.595.99.02+0x25e202 <- libcuda.so.595.99.02+0x2bfdec
                  <- libcuda.so.595.99.02+0x2c0c76 <-
                  libcuda.so.595.99.02+0x3244e2 (1 of 11 unwound samples)
  Native stack  : libcuda.so.595.99.02+0x3b6151 <- libcuda.so.595.99.02+0x3b75d9
                  <- libcuda.so.595.99.02+0x3d8c69 <-
                  libcuda.so.595.99.02+0x3da384 (1 of 11 unwound samples)
Suspect #3  [GROWING SITE]  jagged_from_list (torch/nested/_internal/nested_tensor.py:509)
  Evidence      : potential leak at jagged_from_list
                  (torch/nested/_internal/nested_tensor.py:509); in 1 growth
                  window
  Window 1      : 33.9 MiB not freed of 33.9 MiB allocated; retention not
                  measured (cut: deadline)
  Native stack  : libcuda.so.595.99.02+0x25e202 <- libcuda.so.595.99.02+0x2bfdec
                  <- libcuda.so.595.99.02+0x2c0c76 <-
                  libcuda.so.595.99.02+0x3244e2 (largest allocation)
Status: POTENTIAL MEMORY LEAK DETECTED (3 suspects)
```

Key lines:

- `GPU peak 5,714.0 MiB`, with the phase row `steady 5,714.0 MiB in backward (steps 2-3)`: the bug's
  peak, the same as measured without MemSage.
- `call site 512.0 MiB embedding:2542 (torch) <- Qwen3Model.forward:371 ...; INPUT 384.0 MiB +
  ACTIVATION 128.0 MiB`: the embedding outputs, some of which the retained graphs keep; run mode does
  not say which.
- `NOT EVALUATED` for CUDA growth (too few steps), and `POTENTIAL MEMORY LEAK DETECTED (3 suspects)`
  from sampled native allocations (rotary embedding, nested-tensor helpers); none of the three is the
  retained graph, and their retention was not measured (`cut: deadline`).

### memsage preflight report

`memsage preflight --torch --steps 3` on the bug, the 2026-11-25 holder-naming build. The rendered
report from the end of the output; about 16,400 lines of PyTorch's "Deallocating Tensor that still has
live PyObject references" warnings and verl's log lines before it are cut (`[...]`).

```text
preflight: recording until the target exits, 3 optimizer steps, or 600 s without one (--steps N --seconds M waits longer)
[...]
GPU preflight process-1226747-246037e9f199: unavailable segmented_spool_uncertified
  Detailed GPU capture not analysed: it met Python-dispatch tensor subclasses, such as FSDP2's DTensor (312 optimizer-parameter records omitted)
  Process native aggregate (all devices, not per device): CUDA allocations=1,190,279, frees=1,190,139, dropped=0, unmatched=0, incomplete=0; spool drops 0; budget exhausted False
  Live storage cut: not_collected
    Full inventory: <capture>/training/process-1226747-246037e9f199/live-storage.json
  Details: <capture>/training/process-1226747-246037e9f199/analysis.json
  (reported while the target was still training; the final report is written when it exits)
memsage · torch preflight · snapshot · rank 0 · <host> · overhead not measured
────────────────────────────────────────────────────────────────────────────
UNAVAILABLE  capture unavailable
GPU peak recorded; its detailed capture was not analysed (segmented_spool_uncertified)

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      5,707.0 MiB       tracked peak 5,707.0 MiB at step 1 in backward; peak categories unavailable (the
                                    build passed its deadline); the highest tracked step peak: the detailed capture was
                                    not analysed; devices are never summed
  cuda:0 outside the step
                  2,489.9 MiB       tracked requested bytes, not in the step peaks; setup 2,489.9 MiB (until the first
                                    training signal; includes step 1's forward); load 515.5 MiB at step 1
  optimizer       AdamW foreach (inferred)
                                    configuration, not what executed
  FSDP2 policy    param_dtype bfloat16, reduce_dtype bfloat16, mesh 1 (fsdp)
                                    3 units

COVERAGE
  Detailed GPU capture not analysed: it met Python-dispatch tensor subclasses, such as FSDP2's DTensor (312
  optimizer-parameter records omitted)
  step changes unavailable (unavailable: segmented_spool_uncertified)
  allocation sites partial (trace_ring_full)
  allocator history stayed on until the capture ended, without further sites
  allocation sites measured for 1 steps; of the 1 kept in the record: 0 covered, 1 partial from arming, 0 not covered; 0
  shown, 0 of 16 MiB or more not shown (display limit 3), 1 below 16 MiB, 0 dropped from the record (64-step cap); no
  recorded step portion retained 16 MiB or more

NEXT
  → inspect the capture's detail
    memsage report <capture> --verbose
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch workload.py <same arguments>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <capture>/training
preflight: WARN
  Model bound automatically: FSDPPeftModelForCausalLM and AdamW (custom loop).
  [warn] GPU memory held only by dead Python references
      384.0 MiB is held only by locals the code does not read again, forward of step 3, at 2,762.7 MiB (514.0 MiB below the forward peak, 3,276.7 MiB):
  query_states (128.0 MiB)  in transformers: modeling_qwen3.py:229 in Qwen3Attention.forward, held until the function returns; held inside transformers, reached from transformer_impl.py:1272 in FSDPEngineWithLMHead.forward_step
    last read or written by scaled_dot_product_attention in forward of step 3
  key_states (128.0 MiB)  in transformers: modeling_qwen3.py:229 in Qwen3Attention.forward, held until the function returns; held inside transformers, reached from transformer_impl.py:1272 in FSDPEngineWithLMHead.forward_step
    last read or written by scaled_dot_product_attention in forward of step 3
  value_states (128.0 MiB)  in transformers: modeling_qwen3.py:229 in Qwen3Attention.forward, held until the function returns; held inside transformers, reached from transformer_impl.py:1272 in FSDPEngineWithLMHead.forward_step
    last read or written by scaled_dot_product_attention in forward of step 3
  batch_num_tokens (0.0 MiB)  transformer_impl.py:643 in FSDPEngine.forward_backward_batch, held until the function returns
    last read or written by item outside forward, backward and the optimizer step of step 3
  loss (0.0 MiB)  transformer_impl.py:643 in FSDPEngine.forward_backward_batch, reassigned at line 643
    last read or written by item outside forward, backward and the optimizer step of step 3
      Checked over 3 steps (3 min 45 s).
      -> Delete the name after its last use (`del name`), or narrow its scope, for example by taking the loss inside a helper so the model's outputs die with it; the bytes then go back to the CUDA caching allocator before the peak. A lower point can move the peak to another moment, so the saving is an upper bound.
  [warn] GPU memory held across the step's peak after its last use
      768.0 MiB of GPU memory stayed allocated across the peak of step 2 (5,714.0 MiB) after its last observed use:
  128.0 MiB, last used by detach in backward of step 2; its release was requested outside forward, backward and the optimizer step of step 3; held by the autograd graph of output_lst[2]['model_output']['log_probs'] (transformer_impl.py, in FSDPEngine.forward_backward_batch); allocated by aten::_to_copy (3 times)
  128.0 MiB, last used by aten::add in backward of step 2; its release was requested outside forward, backward and the optimizer step of step 3; held by the autograd graph of output_lst[2]['model_output']['log_probs'] (transformer_impl.py, in FSDPEngine.forward_backward_batch); allocated at modeling_qwen3.py:371 in forward (aten::resize_) (3 times)
      Checked over 3 steps (3 min 45 s).
      -> Release the tensor once it has been used for the last time: `del` the name that keeps it, let it go out of scope before the peak (for example by taking the loss inside a helper), or set it to None. MemSage's dead references check (B14) names the name when it can. The last use is the last one observed in eager PyTorch operations; a use inside a custom CUDA kernel is not seen, so check it before freeing earlier. Where an output's autograd graph keeps it, freeing the output is not needed: store its detach(), and drop other references to the graph (such as the loss), if no later backward needs the graph.
  [warn] GPU memory freed only by garbage collection
      A garbage collection during the window freed 128.2 MiB of GPU memory on cuda:0 (rank 0).
      No allocation sites for this memory (rank 0): it was freed outside this check's own collections, the only ones it records sites in.
      Collections during the window freed up to 128.2 MiB at once (generation 0).
      Checked over 3 steps (3 min 45 s).
      -> Such memory is usually held by reference cycles, which Python frees late: it stays allocated until the collector runs, which can be many steps later. Look for a kept exception (sys.exc_info(), a stored exception), a hook or closure that refers back to its module, a cache that points to its owner, or a finalizer that releases GPU memory.
      note: MemSage ran a garbage collection at every step boundary of the window (3 in all, 0.49 s per process); those steps ran with this memory freed
  [pass] Requested optimizations that did not run
      Attention ran a fused backend: aten::_scaled_dot_product_efficient_attention (16 calls). The forward's products ran on bfloat16: aten::mm (344 calls). Checkpointing recomputed in backward: aten::linear (672 calls), aten::as_strided (576 calls), aten::transpose (464 calls), aten::view (400 calls).
      Checked over 3 steps (3 min 45 s).
      note: torch 2.9.1+cu128 was observed, but the check was tested with torch 2.14.
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 3 (rank 0): NCCL 388.0 MiB, libcublas.so.12 16.3 MiB.
      Where it was allocated:
        NCCL 384.0 MiB in 192 allocations at initChannel (channel.cc:42, 45, 56) <- setupChannel (init.cc:602) <- initTransportsRank (init.cc:1151)
        NCCL 4.0 MiB in 2 allocations at devCommSetup (init.cc:447, 449) <- initTransportsRank (init.cc:1255) <- ncclCommInitRankFunc (init.cc:1449)
        libcublas.so.12 16.3 MiB in 6 allocations (no symbols)
      Checked over 3 steps (3 min 45 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
      note: rank 0: 1 NCCL communicator with one rank holds 388.0 MiB of device memory on cuda:0 in a world of one rank, as of step 3: NCCL releases up to 2.32 give every one-rank communicator this cost; one with NVIDIA/nccl 75cf8f6f makes it cheap
  [skip] 1 check not decided (why: --json): Parameters the optimizer never changed
preflight advisory reports: <capture>
capture: 1 + 0 processes, 1874.5 MiB peak (root), complete; stopped at --steps 3
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `[warn] GPU memory held across the step's peak after its last use`: `768.0 MiB of GPU memory stayed
  allocated across the peak of step 2 (5,714.0 MiB) after its last observed use`.
- The two rows, 128.0 MiB `(3 times)` each, `allocated by aten::_to_copy` and `allocated at
  modeling_qwen3.py:371 in forward`: six storages, last used in backward.
- `held by the autograd graph of output_lst[2]['model_output']['log_probs'] (transformer_impl.py, in
  FSDPEngine.forward_backward_batch)`: the holder.
- The remedy's last sentence: `Where an output's autograd graph keeps it, ... store its detach()`.
- The dead-reference warning above it (transformers' `query_states`, `key_states`, `value_states` and two
  tiny locals) is other memory, not this bug; it does not name `output_lst`, which is read again.

### memsage preflight report: rerun on main, 2026-12-05

`memsage preflight --torch --steps 3` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-05; CPython 3.12.8, PyTorch 2.9.1+cu128, NVIDIA RTX PRO 4500 Blackwell. MemSage's console output as printed; the workload's own lines are cut (`[...]`). New since the run above: the warning that FSDP2 holds 288.0 MiB of parameters twice (a shard group of size 1), and the late-release warning now also counts storages freed within the same backward. Neither is the case's bug; both are being checked.

```text
[...]
preflight: WARN
  Model bound automatically: FSDPPeftModelForCausalLM and AdamW (custom loop).
  [warn] GPU memory held only by dead Python references
      384.0 MiB is held only by locals the code does not read again, forward of step 3, at 2,762.7 MiB (514.0 MiB below the forward peak, 3,276.7 MiB):
  query_states (128.0 MiB)  in transformers: modeling_qwen3.py:229 in Qwen3Attention.forward, held until the function returns; held inside transformers, reached from transformer_impl.py:1272 in FSDPEngineWithLMHead.forward_step
    last read or written by scaled_dot_product_attention in forward of step 3
  key_states (128.0 MiB)  in transformers: modeling_qwen3.py:229 in Qwen3Attention.forward, held until the function returns; held inside transformers, reached from transformer_impl.py:1272 in FSDPEngineWithLMHead.forward_step
    last read or written by scaled_dot_product_attention in forward of step 3
  value_states (128.0 MiB)  in transformers: modeling_qwen3.py:229 in Qwen3Attention.forward, held until the function returns; held inside transformers, reached from transformer_impl.py:1272 in FSDPEngineWithLMHead.forward_step
    last read or written by scaled_dot_product_attention in forward of step 3
  batch_num_tokens (0.0 MiB)  transformer_impl.py:643 in FSDPEngine.forward_backward_batch, held until the function returns
    last read or written by item outside forward, backward and the optimizer step of step 3
  loss (0.0 MiB)  transformer_impl.py:643 in FSDPEngine.forward_backward_batch, reassigned at line 643
    last read or written by isfinite in backward of step 3
      Checked over 3 steps (6 min 11 s).
      -> Delete the name after its last use (`del name`), or narrow its scope, for example by taking the loss inside a helper so the model's outputs die with it; the bytes then go back to the CUDA caching allocator before the peak. A lower point can move the peak to another moment, so the saving is an upper bound.
  [warn] GPU memory held across a peak after its last use
      992.0 MiB of GPU memory stayed allocated across the peak of step 2 (5,714.0 MiB) after its last observed use:
  128.0 MiB, last used by aten::add in the forward recomputed in backward of step 2; its release was requested in backward of step 2; holder unknown (not searched for after its last use); allocated at modeling_qwen3.py:276 in forward (aten::add) (2 times)
  128.0 MiB, last used by detach in backward of step 2; its release was requested outside forward, backward and the optimizer step of step 3; held by the autograd graph of output_lst[2]['model_output']['log_probs'] (transformer_impl.py, in FSDPEngine.forward_backward_batch); allocated by aten::_to_copy (3 times)
  128.0 MiB, last used by aten::add in the forward recomputed in backward of step 2; its release was requested outside forward, backward and the optimizer step of step 3; held by the autograd graph of output_lst[2]['model_output']['log_probs'] (transformer_impl.py, in FSDPEngine.forward_backward_batch); allocated at modeling_qwen3.py:371 in forward (aten::resize_) (3 times)
  and 1 more
      Checked over 3 steps (6 min 11 s).
      -> Release the tensor once it has been used for the last time: `del` the name that keeps it, let it go out of scope before the peak (for example by taking the loss inside a helper), or set it to None. MemSage's dead references check (B14) names the name when it can. The last use is the last one observed in eager PyTorch operations; a use inside a custom CUDA kernel is not seen, so check it before freeing earlier. Where an output's autograd graph keeps it, freeing the output is not needed: store its detach(), and drop other references to the graph (such as the loss), if no later backward needs the graph. Where no holder is named and the last use was in backward: an output stored with its autograd graph (a loss, logits or log-probabilities appended to a list) can keep it. If no later backward needs the graph, store its detach() and drop other references to the graph, such as the loss. Where several storages of one kind were last used in backward and released later, not by autograd, something else kept them until then: the program's own hook, callback or a variable still referring to them, or a sharding library (FSDP, DeepSpeed ZeRO-3) whose reduce buffers, casts or gathered parameters stay allocated after their last use until a backward hook, a callback at the end of backward or its step frees them. MemSage does not see which. For a library's, check its settings that keep them (a separate reduce dtype, resharding, a limit on live parameters) and whether a newer release frees them after use. A retained autograd graph keeps its saved tensors the same way.
  [warn] FSDP2 parameters held twice by an unshard copy
      288.0 MiB of FSDP2 parameters held twice at the end of `base_model.model.model.layers.0`'s forward (every group unsharded at that moment, not only that module's): 13 parameters whose shard is already the whole parameter (a shard group of size 1), copied by FSDP's unshard into a new buffer with the same dtype and device (`base_model.model.model.embed_tokens.weight`, 64.0 MiB; `base_model.model.model.layers.0.self_attn.q_proj.base_layer.weight`, 32.0 MiB; `base_model.model.model.layers.0.self_attn.k_proj.base_layer.weight`, 32.0 MiB; …). A group that FSDP reshards after forward is copied again for its backward.
      -> FSDP2 copies a shard at every unshard even when the shard is the whole parameter (PyTorch issue #201858). With one rank, run the model unwrapped, or with `DistributedDataParallel` in place of `replicate()`. Under `fully_shard`, a shard group of size 1 does not shard: shard over more ranks, or drop the wrapper on that dimension.
  [pass] Requested optimizations that did not run
      Attention ran a fused backend: aten::_scaled_dot_product_efficient_attention (16 calls). The forward's products ran on bfloat16: aten::mm (344 calls). Checkpointing recomputed in backward: aten::linear (672 calls), aten::as_strided (576 calls), aten::transpose (464 calls), aten::view (400 calls).
      Checked over 3 steps (6 min 11 s).
      note: torch 2.9.1+cu128 was observed, but the check was tested with torch 2.14.
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 3 (rank 0): NCCL 388.0 MiB, libcublas.so.12 16.3 MiB.
      Where it was allocated:
        NCCL 384.0 MiB in 192 allocations at initChannel (channel.cc:42, 45, 56) <- setupChannel (init.cc:602) <- initTransportsRank (init.cc:1151)
        NCCL 4.0 MiB in 2 allocations at devCommSetup (init.cc:447, 449) <- initTransportsRank (init.cc:1255) <- ncclCommInitRankFunc (init.cc:1449)
        libcublas.so.12 16.3 MiB in 6 allocations (no symbols)
      Checked over 3 steps (6 min 11 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
      note: rank 0: 1 NCCL communicator with one rank holds 388.0 MiB of device memory on cuda:0 in a world of one rank, as of step 3: NCCL releases up to 2.32 give every one-rank communicator this cost; one with NVIDIA/nccl 75cf8f6f makes it cheap
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 3 steps (6 min 11 s).
      note: MemSage ran a garbage collection at every step boundary of the window (3 in all, 0.73 s per process); those steps ran with this memory freed
      note: 4 of the program's own collections reached 1.0 MiB only with other threads' frees, which are not counted (260.1 MiB freed by other threads over the collections measured per thread)
  [skip] 1 check not decided (why: --json): Losses, gradients and parameter updates with no learning signal
preflight advisory reports: <capture>
```

### How MemSage points to the problem

The late-release warning tells the user that 768 MiB in six equal storages, made by the embedding and a
copy and last used in backward, is still allocated at the next step's peak, which is the signature of
retained autograd graphs. It names the path that keeps them, `output_lst[2]['model_output']['log_probs']`
in `forward_backward_batch`, and its remedy says to store the output's `detach()`. Since the values are
read but their graph is not, that is upstream's fix (PR #6699). The run report does not lead there.
