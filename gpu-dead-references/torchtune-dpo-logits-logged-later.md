# torchtune DPO: the recipe keeps its policy logits for logging only

[← gpu-dead-references](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | GPU memory held by dead references |
| Application | torchtune at `898670f0` (the parent of #1243's merge), `recipes/lora_dpo_single_device.py` |
| Upstream report | [pytorch/torchtune#1243](https://github.com/pytorch/torchtune/pull/1243), merged 2024-07-30 as `0fbc991f`, fixed; follows [#1046](https://github.com/pytorch/torchtune/pull/1046) and [#1235](https://github.com/pytorch/torchtune/pull/1235) |
| Fix / control | The recipe at #1243: take the logits' means right after the policy forward, then `del` the two locals |
| MemSage status | Reported |

### Summary

torchtune's single-device LoRA DPO recipe keeps `policy_chosen_logits` and `policy_rejected_logits`
(two views of one logits storage) only to log their means after backward and the optimizer step. They
are live until that logging point, and dead from there until the next step's policy forward rebinds
them. In the reproduction the peak is 3,576.1 MiB against 3,076.1 MiB with #1243, and the bug keeps
500.0 MiB more between steps. The memory is bounded (one batch's logits), not growing. A second dead
reference, `_` holding the previous step's reference logits, is left in place by #1243.

### Root cause

```python
(
    policy_chosen_log_probs,
    policy_rejected_log_probs,
    policy_chosen_logits,
    policy_rejected_logits,
) = self.concatenated_forward(self._model, batch)
with torch.no_grad(), disable_adapter(self._model):
    (reference_chosen_log_probs, reference_rejected_log_probs, _, _) = self.concatenated_forward(self._model, batch)
...
loss.backward()
...
    if self.global_step % self._log_every_n_steps == 0:
        log_dict = {
            ...
            "logits/rejected": policy_rejected_logits.detach().mean().cpu(),
            "logits/chosen": policy_chosen_logits.detach().mean().cpu(),
        }
```

Autograd does not need the logits (`log_softmax` saves its output). The two locals keep the
524,288,000 B storage alive through the reference forward, the loss and backward (live: a later line
reads them), and then, after the logging point, through the next policy forward (dead: nothing reads
them before they are rebound). #1243 moves the read earlier and deletes the names.

### Reproduction

- `LoRADPORecipeSingleDevice.train()` at `898670f0` (bug) and at `0fbc991f` (control), unchanged apart
  from indentation, with the recipe's own `concatenated_forward`, `get_batch_log_probs`, `LoRALinear`,
  `disable_adapter` and `DPOLoss` from the same commit.
- Model: transformers' `LlamaForCausalLM` from a config (vocabulary 32,000, hidden 1024, 8 layers,
  16 heads, intermediate 2752, random weights, bf16), LoRA rank 8 on `q_proj` and `v_proj`, activation
  checkpointing on. 9 batches of 8 x 1024 random tokens; `DPOLoss` beta 0.1; AdamW at lr 5e-4.
- Deviations: an HF Llama of about 167 M parameters instead of `lora_llama2_7b`; bf16 logits instead of
  upstream's fp32 (upstream's storage is twice this size, the lifetimes are the same); random tokens;
  gradient accumulation 1 and `log_every_n_steps: 2` instead of 16 and 1; current torch and
  transformers; torchtune itself not installed.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.14.1+cu130, transformers
  5.22.2, Triton 3.8.0, CPython 3.12.15.

### Measured impact

Measured without MemSage; identical bytes in every launch (3 per variant).

| | Bug | Control (#1243) |
|---|---|---|
| Peak allocated | 3,749,804,032 B (3,576.1 MiB) | 3,225,517,056 B (3,076.1 MiB) |
| Peak requested, first reached | 3,748,263,986 B, step 2, reference forward | 3,223,975,990 B, step 2, reference forward |
| Requested high-water during step 2's policy forward | 3,224,414,330 B | 2,700,126,334 B |
| Allocated at the end of every step | 1,484,298,240 B | 960,011,264 B |

The peak difference is 524,286,976 B (500.0 MiB), the policy logits storage. The control's
between-step memory still includes the reference logits held by `_`.

### Limitations

- One model shape, one sequence length, one host, one torch version; bf16 logits.
- Only the recipe's loop and helpers are upstream code; the accumulation and logging intervals differ
  from the config.
- The `_` dead reference is inferred from the code and the site bytes; its saving was not measured.
- The logged DPO loss is not bitwise reproducible across launches; the memory is.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` names `policy_chosen_logits` (500.0 MiB) and `_` (500.0 MiB,
the previous step's reference logits) as dead references held through step 2's forward. `memsage run
--torch` measures the peak exactly (3,576.1 MiB, in step 2's forward) and shows the lm_head output as
its largest call site; by design it does not judge whether a reference is dead.

### How it was run

`memsage preflight --torch` (default window, 5 steps) on the bug, one launch, 2026-11-22.
`memsage run --torch` on the bug the same day: the first launch lost its capture (an intermittent
MemSage issue) and was rerun 3 times, each with the same exact peak; the report below is the first
rerun. Both through the case's runtime.

| | |
|---|---|
| MemSage build | a MemSage development build |
| Python | CPython 3.12.15 |
| PyTorch | 2.14.1+cu130 |
| Libraries | Triton 3.8.0; transformers 5.22.2; torchtune `898670f0` (recipe lines only) |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB |

### memsage run report

`memsage run --torch` on the bug, 2026-11-22 (first of the 3 reruns). The full
rendered report; the recipe's progress bar printed before it is left out.

```text
memsage · torch · overhead not measured   collector 9.7 ms CPU/s, peak RSS 53.9 MiB
────────────────────────────────────────────────────────────────────────────
NO SUSTAINED GROWTH  outside-allocator memory not judged (no target process sample)
No sustained CUDA growth over steps 3-8

CPU MEMORY
  host peak       2,286.2 MiB       highest resident memory of the training process
  /dev/shm        0 MiB             1 files this job maps or holds (1 unlinked, size unknown); mount 0% of 31,175.4 MiB
                                    used

GPU MEMORY
  GPU peak        3,576.1 MiB       highest allocated bytes observed during recorded step 2; includes the in-step
                                    maximum
  allocator peak  3,576.1 MiB       the allocator's own peak, not tied to a step; summed over devices, which may peak at
                                    different moments; whole run
  reserved peak   3,692.0 MiB       allocator-reserved bytes, whole run; not added to allocated
  cuda:0 peak by phase
                  3,574.6 MiB       tracked requested bytes; step 2 in forward; steady 3,574.6 MiB in forward (steps
                                    2-3), 0 MiB; startup 3,009.4 MiB in backward; peak moved 1 times, last backward ->
                                    forward at step 2; usage layer unavailable (baseline not yet active)
    ACTIVATION    2,175.6 MiB       61% of the peak
    TEMPORARY     999.2 MiB         28% of the peak
    PARAMETER     318.5 MiB         9% of the peak
    AUTOGRAD      48.0 MiB          1% of the peak
    call site     1,500.0 MiB       Linear.forward:134 (torch) <- LlamaForCausalLM.forward:468 <-
                                    can_return_tuple.<locals>.wrapper:; ACTIVATION; 42% of the peak; from B's peak,
                                    built from step 2
    call site     999.0 MiB         build.<locals>.Recipe.get_batch_log_probs:201 <-
                                    build.<locals>.Recipe.concatenated_forward:169 ; TEMPORARY; 28% of the peak
    call site     499.5 MiB         build.<locals>.Recipe.get_batch_log_probs:201 <-
                                    build.<locals>.Recipe.concatenated_forward:169 ; ACTIVATION; 14% of the peak
    call site     318.5 MiB         PreTrainedModel.to:3710 <- run:498 <- run:71; PARAMETER; 9% of the peak
    call site     112.0 MiB         LlamaDecoderLayer.forward:312 <- GradientCheckpointingLayer.__call__:110 <-
                                    LlamaModel.forward:3; ACTIVATION; 3% of the peak
    other sites   145.6 MiB         4% of the peak
  cuda:0 allocator at peak
                  3,692.0 MiB       reserved; read at the boundary after step 2; allocated 1,416.0 MiB, active 1,416.0
                                    MiB; pending free 0 MiB (freed, waiting for other streams); cached free 2,276.0 MiB:
                                    60.0 MiB in split blocks, 2,216.0 MiB other; outside the allocator unavailable (no
                                    target process sample)
  cuda:0 outside the allocator
                  unavailable (no target process sample)
                                    outside the allocator: not judged (no target process sample)
  cuda:0 outside the step
                  3,009.6 MiB       tracked requested bytes, not in the step peaks; setup 3,009.6 MiB (until the first
                                    training signal; includes step 1's forward)
    ACTIVATION    1,675.6 MiB       56% of setup's peak
    TEMPORARY     999.2 MiB         33% of setup's peak
    PARAMETER     318.5 MiB         11% of setup's peak
    call site     1,000.0 MiB       Linear.forward:134 (torch) <- LlamaForCausalLM.forward:468 <-
                                    can_return_tuple.<locals>.wrapper:; ACTIVATION; 33% of setup's peak; from step 1's
                                    startup record (setup's peak)
    call site     999.0 MiB         build.<locals>.Recipe.get_batch_log_probs:201 <-
                                    build.<locals>.Recipe.concatenated_forward:169 ; TEMPORARY; 33% of setup's peak
    call site     499.5 MiB         build.<locals>.Recipe.get_batch_log_probs:201 <-
                                    build.<locals>.Recipe.concatenated_forward:169 ; ACTIVATION; 17% of setup's peak
    call site     318.5 MiB         PreTrainedModel.to:3710 <- run:498 <- run:71; PARAMETER; 11% of setup's peak
    call site     112.0 MiB         LlamaDecoderLayer.forward:312 <- GradientCheckpointingLayer.__call__:110 <-
                                    LlamaModel.forward:3; ACTIVATION; 4% of setup's peak
    other sites   80.6 MiB          3% of setup's peak
  GPU peak baseline
                  built             built at step 2: 1,998 entries in 3 sequences (matched by order); step 1 -> 2 match
                                    confidence 87.4%; step 2 -> 3 match confidence 100.0%; validated at step 3 (match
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

- `GPU peak 3,576.1 MiB ... during recorded step 2`, and `step 2 in forward; ... peak moved 1 times,
  last backward -> forward at step 2`: the peak is in the next forward, where the previous step's logits
  should already be gone.
- `call site 1,500.0 MiB Linear.forward:134 (torch) <- LlamaForCausalLM.forward:468`: the lm_head
  output holds three 500 MiB logits storages at the peak; run mode does not split the site by holder.
- `NO SUSTAINED GROWTH`, no finding.

### memsage preflight report

`memsage preflight --torch` on the bug, 2026-11-22. The full rendered output; the
recipe's progress bar and warning are cut (`[...]`).

```text
preflight: recording until the target exits, 5 optimizer steps, or 600 s without one (--steps N --seconds M waits longer)
MemSage WARNING: Correcting symbol for malloc from 0x421760 to 0x73f9ea2ad730
MemSage WARNING: Correcting symbol for free from 0x421c00 to 0x73f9ea2ade10
[...]
GPU preflight process-1753666-8a962ea01add: measured 
  Allocation sites (fixed window, process-wide allocator births):
    allocation sites measured for 5 steps; of the 5 kept in the record: 4 covered, 1 partial from arming, 0 not covered; 3 shown, 2 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
    note: coverage assumes memsage's allocator-history settings stayed in place between boundaries
    note: another thread allocating during a snapshot can move a block to the next step
    Step 1 (allocated since the recording started before the first optimizer step, still live at the step-1 optimizer post-hook, process-wide; partial from arming): 1,097.5 MiB in 109 blocks
      1,000.0 MiB  2 × 500.0 MiB  transformers/models/llama/modeling_llama.py:468 in forward
      32.0 MiB  1 × 32.0 MiB  gpu-leak/torchtune-dpo-logits-logged-later/scenario.py:102 in forward
      16.0 MiB  1 × 16.0 MiB  transformers/models/llama/modeling_llama.py:370 in forward
      1.0 MiB  64 × 16 KiB  gpu-leak/torchtune-dpo-logits-logged-later/scenario.py:266 in train
      68 B  7 blocks in 6 more sites
      48.5 MiB  34 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Step 2 (allocated since the step-1 post-hook, still live at the step-2 optimizer post-hook, process-wide; covered): 1,032.9 MiB in 47 blocks
      1,000.0 MiB  2 × 500.0 MiB  transformers/models/llama/modeling_llama.py:468 in forward
      16.0 MiB  1 × 16.0 MiB  transformers/models/llama/modeling_llama.py:370 in forward
      448 KiB  4 blocks, most often 64 KiB (3 of them)  gpu-leak/torchtune-dpo-logits-logged-later/scenario.py:266 in train
      32 B  2 × 16 B  gpu-leak/torchtune-dpo-logits-logged-later/scenario.py:204 in get_batch_log_probs
      36 B  5 blocks in 5 more sites
      16.5 MiB  33 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Step 3 (allocated since the step-2 post-hook, still live at the step-3 optimizer post-hook, process-wide; covered): 1,032.5 MiB in 43 blocks
      1,000.0 MiB  2 × 500.0 MiB  transformers/models/llama/modeling_llama.py:468 in forward
      16.0 MiB  1 × 16.0 MiB  transformers/models/llama/modeling_llama.py:370 in forward
      32 B  2 × 16 B  gpu-leak/torchtune-dpo-logits-logged-later/scenario.py:204 in get_batch_log_probs
      16 B  1 × 16 B  gpu-leak/torchtune-dpo-logits-logged-later/scenario.py:257 in train
      20 B  4 blocks in 4 more sites
      16.5 MiB  33 blocks allocated without a Python frame (backward or native threads; C++ stacks are not recorded in a fixed window)
    Allocation sites, not holders: where the bytes were allocated, not what keeps them alive.
  GPU 0: peak 3,748,722,738 B; final 1,484,818,628 B
  4 more step comparisons in analysis.json (analysis.increments)
  Process native aggregate (all devices, not per device): CUDA allocations=9,125, frees=8,907, dropped=0, unmatched=0, incomplete=0; spool drops 0; budget exhausted False
  Live storage cut: not_collected
    Full inventory: <capture>/training/process-1753666-8a962ea01add/live-storage.json
  Limitation: Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
  Details: <capture>/training/process-1753666-8a962ea01add/analysis.json
  (reported while the target was still training; the final report is written when it exits)
memsage · torch preflight · snapshot · process-1753666-8a962ea01add · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      3,575.1 MiB       tracked peak 3,574.6 MiB at step 2 in forward; by category below, from B's peak,
                                    built from step 2; the peak is the highest bytes at an analysed point on this
                                    device; devices are never summed
    ACTIVATION    2,175.6 MiB       61% of the tracked peak
    TEMPORARY     999.2 MiB         28% of the tracked peak
    PARAMETER     318.5 MiB         9% of the tracked peak
    AUTOGRAD      48.0 MiB          1% of the tracked peak
    call site     1,500.0 MiB       Linear.forward:134 (torch) <- LlamaForCausalLM.forward:468 <-
                                    can_return_tuple.<locals>.wrapper:; ACTIVATION; 42% of the tracked peak; from B's
                                    peak, built from step 2
    call site     999.0 MiB         build.<locals>.Recipe.get_batch_log_probs:201 <-
                                    build.<locals>.Recipe.concatenated_forward:169 ; TEMPORARY; 28% of the tracked peak
    call site     499.5 MiB         build.<locals>.Recipe.get_batch_log_probs:201 <-
                                    build.<locals>.Recipe.concatenated_forward:169 ; ACTIVATION; 14% of the tracked peak
    call site     318.5 MiB         PreTrainedModel.to:3710 <- run:498 <- run:71; PARAMETER; 9% of the tracked peak
    call site     112.0 MiB         LlamaDecoderLayer.forward:312 <- GradientCheckpointingLayer.__call__:110 <-
                                    LlamaModel.forward:3; ACTIVATION; 3% of the tracked peak
    other sites   145.6 MiB         4% of the tracked peak
  cuda:0 outside the step
                  3,009.6 MiB       tracked requested bytes, not in the step peaks; setup 3,009.6 MiB (until the first
                                    training signal; includes step 1's forward)
    ACTIVATION    1,675.6 MiB       56% of setup's peak
    TEMPORARY     999.2 MiB         33% of setup's peak
    PARAMETER     318.5 MiB         11% of setup's peak
    call site     1,000.0 MiB       Linear.forward:134 (torch) <- LlamaForCausalLM.forward:468 <-
                                    can_return_tuple.<locals>.wrapper:; ACTIVATION; 33% of setup's peak; from step 1's
                                    startup record (setup's peak)
    call site     999.0 MiB         build.<locals>.Recipe.get_batch_log_probs:201 <-
                                    build.<locals>.Recipe.concatenated_forward:169 ; TEMPORARY; 33% of setup's peak
    call site     499.5 MiB         build.<locals>.Recipe.get_batch_log_probs:201 <-
                                    build.<locals>.Recipe.concatenated_forward:169 ; ACTIVATION; 17% of setup's peak
    call site     318.5 MiB         PreTrainedModel.to:3710 <- run:498 <- run:71; PARAMETER; 11% of setup's peak
    call site     112.0 MiB         LlamaDecoderLayer.forward:312 <- GradientCheckpointingLayer.__call__:110 <-
                                    LlamaModel.forward:3; ACTIVATION; 4% of setup's peak
    other sites   80.6 MiB          3% of setup's peak

EVIDENCE  observed
  allocation site step 1 · transformers/models/llama/modeling_llama.py:468 in forward
                  1,000.0 MiB (partial: partial from arming)
                                    2 × 500.0 MiB; allocated since the recording started before the first optimizer
                                    step, still live at the step-1 optimizer post-hook, process-wide; partial from
                                    arming
  11 more recorded entries with --verbose

COVERAGE
  allocation sites measured for 5 steps; of the 5 kept in the record: 4 covered, 1 partial from arming, 0 not covered; 3
  shown, 2 of 16 MiB or more not shown (display limit 3), 0 below 16 MiB, 0 dropped from the record (64-step cap)
  lineage not collected (peak copies, copy checks, view pins, live storages); add --gpu-capture

NEXT
  → inspect the capture's detail
    memsage report <capture> --verbose
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch workload.py <same arguments>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
Initial module state snapshots were not captured; parameters materialized after registration may be under-attributed.
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <capture>/training
preflight: WARN
  Model bound automatically: LogitsModel and AdamW (custom loop).
  [warn] GPU memory held only by dead Python references
      1,000.0 MiB is held only by locals the code does not read again, held through the forward call of step 2 (this call's peak 2,091.9 MiB):
  _ (500.0 MiB)  scenario.py:238 in build.<locals>.ParentRecipe.train, reassigned at line 245
  policy_chosen_logits (500.0 MiB)  scenario.py:238 in build.<locals>.ParentRecipe.train, reassigned at line 236
  policy_chosen_log_probs (0.0 MiB)  scenario.py:238 in build.<locals>.ParentRecipe.train, reassigned at line 234
  reward_accuracies (0.0 MiB)  scenario.py:238 in build.<locals>.ParentRecipe.train, reassigned at line 257
  chosen_rewards (0.0 MiB)  scenario.py:238 in build.<locals>.ParentRecipe.train, reassigned at line 250
  rejected_rewards (0.0 MiB)  scenario.py:238 in build.<locals>.ParentRecipe.train, reassigned at line 250
  loss (0.0 MiB)  scenario.py:238 in build.<locals>.ParentRecipe.train, reassigned at line 250
      Checked over 5 steps (10.3 s).
      -> Delete the name after its last use (`del name`), or narrow its scope, for example by taking the loss inside a helper so the model's outputs die with it; the bytes then go back to the CUDA caching allocator before the peak. A lower point can move the peak to another moment, so the saving is an upper bound.
  [skip] GPU memory outside the PyTorch allocator
      GPU memory outside the PyTorch allocator could not be judged.
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 0.0 MiB (0 communicators in the registry; survival not judged: the ledger could not hook a family of driver calls, so it was not judged; NCCL was in use before MemSage activated, so a communicator initialization's outcome (live, or pending until its NCCL group ends) may be misread; this MemSage build does not track NCCL communicators' lifetimes, so communicator survival was not judged; a library loaded since the last check had not yet had its routes to ncclCommDestroy or ncclCommAbort checked, so communicator survival was not judged at that step), PyTorch other 0.0 MiB, libcublas.so.13 16.3 MiB.
      Checked over 5 steps (10.4 s).
      Not checked: GPU memory outside the PyTorch allocator — the ledger could not hook a family of driver calls, so it was not judged.
      Not checked: GPU memory outside the PyTorch allocator — NCCL was in use before MemSage activated, so a communicator initialization's outcome (live, or pending until its NCCL group ends) may be misread.
      Not checked: GPU memory outside the PyTorch allocator — this MemSage build does not track NCCL communicators' lifetimes, so communicator survival was not judged.
      Not checked: GPU memory outside the PyTorch allocator — a library loaded since the last check had not yet had its routes to ncclCommDestroy or ncclCommAbort checked, so communicator survival was not judged at that step.
      note: Each rank's evidence is in --json.
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (10.4 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 1.69 s per process); those steps ran with this memory freed
preflight advisory reports: <capture>
capture: 1 + 0 processes, 1314.2 MiB peak (root), complete; stopped at --steps 5
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `[warn] GPU memory held only by dead Python references`: `1,000.0 MiB is held only by locals the code
  does not read again, held through the forward call of step 2 (this call's peak 2,091.9 MiB)`.
- `policy_chosen_logits (500.0 MiB)  scenario.py:238 in build.<locals>.ParentRecipe.train`: the policy
  logits that the loop keeps only to log metrics after the optimizer step.
- `_ (500.0 MiB)` at the same line: the previous step's reference logits, a second dead reference in
  the same loop.
- ``-> Delete the name after its last use (`del name`)``: the fix (upstream's #1243 reads the metrics
  early and deletes the names).

### memsage preflight report: rerun on main, 2026-12-05

`memsage preflight --torch` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-05; CPython 3.12.15, PyTorch 2.14.1+cu130, NVIDIA RTX PRO 4500 Blackwell. MemSage's console output as printed; the workload's own lines are cut (`[...]`). New since the run above: the warning "GPU memory held across a peak after its last use", which points at the same tensor as the dead-reference warning.

```text
[...]
preflight: WARN
  Model bound automatically: LogitsModel and AdamW (custom loop).
  [warn] GPU memory held only by dead Python references
      1,000.0 MiB is held only by locals the code does not read again, held through the forward call of step 3 (this call's peak 2,092.4 MiB):
  policy_chosen_logits (500.0 MiB)  scenario.py:238 in build.<locals>.ParentRecipe.train, reassigned at line 236
    last read or written by mean outside forward, backward and the optimizer step of step 3
  _ (500.0 MiB)  scenario.py:238 in build.<locals>.ParentRecipe.train, reassigned at line 245
    last read or written by log_softmax outside forward, backward and the optimizer step of step 2
  reward_accuracies (0.0 MiB)  scenario.py:238 in build.<locals>.ParentRecipe.train, reassigned at line 257
    last read or written by mean outside forward, backward and the optimizer step of step 3
  policy_chosen_log_probs (0.0 MiB)  scenario.py:238 in build.<locals>.ParentRecipe.train, reassigned at line 234
    last read or written by mean outside forward, backward and the optimizer step of step 3
  chosen_rewards (0.0 MiB)  scenario.py:238 in build.<locals>.ParentRecipe.train, reassigned at line 250
    last read or written by sub outside forward, backward and the optimizer step of step 3
  rejected_rewards (0.0 MiB)  scenario.py:238 in build.<locals>.ParentRecipe.train, reassigned at line 250
    last read or written by sub outside forward, backward and the optimizer step of step 3
  loss (0.0 MiB)  scenario.py:238 in build.<locals>.ParentRecipe.train, reassigned at line 250
    last read or written by isfinite in backward of step 2
      Checked over 5 steps (11.6 s).
      -> Delete the name after its last use (`del name`), or narrow its scope, for example by taking the loss inside a helper so the model's outputs die with it; the bytes then go back to the CUDA caching allocator before the peak. A lower point can move the peak to another moment, so the saving is an upper bound.
  [warn] GPU memory held across a peak after its last use
      1,000.0 MiB of GPU memory stayed allocated across the peak of step 3 (3,575.1 MiB) after its last observed use:
  500.0 MiB, last used by aten::log_softmax outside forward, backward and the optimizer step of step 2; its release was requested outside forward, backward and the optimizer step of step 3; held only by _, scenario.py:261 in build.<locals>.ParentRecipe.train (dead references, B14); not saved for backward; allocated at modeling_llama.py:468 in forward (aten::mm) (4 times)
      Checked over 5 steps (11.7 s).
      -> Release the tensor once it has been used for the last time: `del` the name that keeps it, let it go out of scope before the peak (for example by taking the loss inside a helper), or set it to None. MemSage's dead references check (B14) names the name when it can. The last use is the last one observed in eager PyTorch operations; a use inside a custom CUDA kernel is not seen, so check it before freeing earlier.
  [pass] GPU memory outside the PyTorch allocator
      No growth in GPU memory the ledger observed outside the PyTorch allocator (families: context, host, linear; 1 device(s) over 1 rank(s); IPC imports and VMM imports not judged: no such call observed), as of step 5.
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 0.0 MiB (0 communicators in the registry), libcublas.so.13 16.3 MiB.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 5 steps (11.7 s).
      note: IPC imports were not judged: no IPC call was observed in a process with a step window (workers that never bind, such as torch.multiprocessing children, are not observed).
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (11.7 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 0.69 s per process); those steps ran with this memory freed
preflight advisory reports: <capture>
```

### How MemSage points to the problem

The `preflight` warning names `policy_chosen_logits` (500.0 MiB) as held, unread, through the next
step's forward. A user who looks for the variable's last read finds the logging block after the
optimizer step, which is the cause; upstream's fix (#1243) moves that read up and deletes the names.
The same warning also names `_`, the previous reference logits, which points to a second dead reference
in the same loop. The run report shows only that the peak moved into the forward and that the lm_head
site is large there.
