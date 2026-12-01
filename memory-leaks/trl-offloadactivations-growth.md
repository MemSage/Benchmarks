# TRL `OffloadActivations`: stale tracker entries leak CUDA memory every step

[← memory-leaks](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Memory leaks and retention |
| Application | TRL 1.4.0 (`trl/models/activation_offloading.py`), with PyTorch 2.9.1 and transformers 5.8.0 |
| Upstream report | Fix [huggingface/trl#5730](https://github.com/huggingface/trl/pull/5730) (merge `5da60783`); independent report [axolotl#3638](https://github.com/axolotl-ai-cloud/axolotl/issues/3638); fixed |
| Fix / control | TRL 1.5.0, the first release with #5730 (its `activation_offloading.py` equals 1.4.0's plus the fix) |
| MemSage status | Reported |

### Summary

`OffloadActivations` records every tensor autograd saves in `self.tracker` and removes the entry when
backward unpacks it; its per-step reset runs only once the tracker is empty. A saved tensor whose
backward never runs (a graph branch that does not reach the loss) is never unpacked, so from then on
the tracker is never reset and grows every step. Entries that TRL kept on the GPU stay allocated. In
the reproduction, allocated CUDA memory grows by exactly 32 MiB per step (110 -> 1,998 MiB by step 60)
on 1.4.0 and stays flat on 1.5.0. In the axolotl report, `max_allocated` grew from 24 to 260 GiB.

### Root cause

In TRL 1.4.0, `pack_tensor` resets its per-step state only on the first forward call, and
`is_first_forward_call` becomes true again only when `unpack_tensor_*` has emptied the tracker:

```python
# pack_tensor
if self.is_first_forward_call:
    if len(self.tracker) != 0:
        raise ValueError("Backward pass should have cleared tracker of all tensors")
    ...
    self.storage_to_tensor_id = {}
```

An entry that is never unpacked keeps `tracker` and `storage_to_tensor_id` growing. Offloaded tensors
leave a CPU copy; deduplicated storages (the same storage saved twice in one forward), tensors under
`min_offload_size` and parameters are kept on the GPU. The fix clears the tracker, the storage map,
the ids, flags and stashes in `__enter__`.

### Reproduction

- Model, fp32, seed 0: `trunk = Linear(1024, 1024)` gives `h`; `used(h)` feeds `lm_head` and a
  cross-entropy loss; `unused(h)` is computed and discarded. 8,192 tokens per step, fresh batch,
  AdamW, 60 steps. `used` saves `h` first, so it is offloaded; `unused` saves the same storage again,
  so it is deduplicated and kept on the GPU, and its backward never runs.
- W1: `get_act_offloading_ctx_manager(model)` with SFTTrainer's defaults, forward, loss and backward
  inside the context, as `SFTTrainer.training_step` does. W2: `OffloadActivations` with the upstream
  test's settings. W0: the upstream regression test.
- For the MemSage runs, a wrapper sleeps 2.5 s after every optimizer step (about 150 s per run); the
  steps and the leak per step are unchanged.
- Hardware and runtime (reproduction): NVIDIA RTX PRO 4500 Blackwell (32 GB), CPython 3.12.15,
  torch 2.9.1+cu130, transformers 5.8.0, accelerate 1.13.0. The 2026-11-25 MemSage runs used
  CPython 3.12.8 and torch 2.9.1+cu128.

### Measured impact

Without MemSage (2026-10-21), 18/18 runs (3 per cell), identical across repetitions:

| | W0 (upstream test) | W1 (SFTTrainer path) | W2 (upstream-test settings) |
|---|---|---|---|
| TRL 1.4.0 (bug) | fails, tracker counts `[1, 2, 3]` | +32.0 MiB every step, R² 1.0; 110 -> 1,998 MiB by step 60; tracker 10 -> 120 entries; 1,920 MiB of CUDA tensors held by the tracker | +32.0 MiB every step; tracker 10 -> 120; 1,920 MiB held |
| TRL 1.5.0 (fix) | passes | flat at 110.1 MiB; tracker 2 | flat at 110.1 MiB; tracker 2 |

Reserved memory (recorded only): W1 bug 598 -> 4,008 MiB; fixed flat. Losses are identical between
versions and host RSS is flat.

### Limitations

- Only the deduplicated-storage path of #5730 is exercised; its bitsandbytes QLoRA path is not.
- A small synthetic model; one host, one GPU.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run --torch` reported CUDA allocated bytes growing 32.0 MiB per step over
steps 3-7, at the model line that creates the retained activation (`workload.py:84`, the forward of
the reproduction's model). `memsage preflight --torch` reported a `POTENTIAL LEAK` of 32.0 MiB per
step at the same line and named the holder, `OffloadActivations`' `self.tracker`: the entries the
fix clears.

### How it was run

One run of the bug per mode, 2026-11-25, with the 2.5 s per-step pacing wrapper.

| | `run --torch` | `preflight --torch` |
|---|---|---|
| MemSage build | `d4180002` | a MemSage development build of 2026-11-25 |
| Python | CPython 3.12.8 | CPython 3.12.8 |
| PyTorch | 2.9.1+cu128 | 2.9.1+cu128 |
| Libraries | TRL 1.4.0, transformers 5.8.0, accelerate 1.13.0 | same |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.99.02 | same |

### What MemSage reported on the bug

- `run --torch` (`d4180002`): CUDA allocated bytes grew 32.0 MiB per step over steps 3-7, at
  `workload.py:84`.
- `preflight --torch`: `POTENTIAL LEAK`, 32.0 MiB per step at `workload.py:84`, holder
  `OffloadActivations`' `self.tracker`.
- On 2026-11-14 (`run --torch`, build of that date, paced), W1 and W2 both gave `PERSISTENT GROWTH`
  +32.0 MiB per step, R² 1.00, with 32.0 MiB not freed (100% of the step's growth), top call site
  `ModelWithUnusedBranch.forward:84` (1,929.1 MiB), and holders
  `OffloadActivations.__init__.{get_tensor_id,pack_tensor,unpack_tensor_with_streams}.self.tracker[<int>][*]`
  (closure), 32.0 MiB each.

### How MemSage points to the problem

The report shows CUDA memory growing 32.0 MiB every step, created at the model's forward line and
held by `OffloadActivations`' `self.tracker`, through the closures of its `pack_tensor` and
`unpack_tensor_with_streams` hooks. A tracker of saved tensors that keeps growing means entries are
added in forward but never removed in backward, which points to a saved tensor whose backward never
runs (the unused branch). The fix is to reset the tracker at the start of each step, which TRL 1.5.0
does in `__enter__`.

### Control

Not rerun on the 2026-11-25 builds. On 2026-11-14 (`run --torch`, build of that date, paced), TRL 1.5.0
was `NO SUSTAINED GROWTH` for W1 and W2. In the same runs the host-memory section was not clean: on
the W2 fixed control it reported a potential host leak in c10's CPU allocator (the CPU copies of the
offloaded activations, freed in backward), a false positive, and on the W1 fixed control it was
`LEAK CHECK INCONCLUSIVE`. The CUDA verdicts were right in all four runs.

### What the report does and does not say

- It gives the exact CUDA rate, the line that allocates the retained tensor, and (in `preflight`
  and the paced `run`) the tracker that holds it.
- It does not explain why the tracker is never reset (a saved tensor whose backward never runs).
- The host-memory findings in the same runs are not this bug.

### Verification record

| Date | Build | Run | Outcome |
|---|---|---|---|
| 2026-10-21 | none | W0/W1/W2 x bug/fixed x 3 | 18/18 as expected |
| 2026-11-14 | build of that date | `run --torch`, W1 and W2, bug and fixed, x1 each | bug `PERSISTENT GROWTH` with `self.tracker` holders; fixed `NO SUSTAINED GROWTH` |
| 2026-11-25 | `d4180002` | `run --torch`, bug x1 | 32.0 MiB/step at `workload.py:84` |
| 2026-11-25 | development build | `preflight --torch`, bug x1 | `POTENTIAL LEAK`, 32.0 MiB/step, holder `self.tracker` |
