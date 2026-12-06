# PyTorch: a CUDA-graph `while_loop` capture keeps its carried inputs after cloning them

[← new-bugs](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | New bug found by MemSage (GPU peak memory: a delayed free) |
| Application | PyTorch 2.14.1+cu130 (CUDA graphs with `while_loop` conditional nodes); the code is unchanged on PyTorch `main` |
| Upstream report | [pytorch/pytorch#208324](https://github.com/pytorch/pytorch/issues/208324), open, filed by us after MemSage found it |
| Fix / control | No fix yet. The comparison is a measurement: the same capture with the carried input released right after PyTorch clones it |
| MemSage status | Reported |

### Summary

When a `while_loop` is captured into a CUDA graph, PyTorch clones each carried input and captures the
loop body on the clones. The captured graph never reads the original inputs again, but they stay
allocated until the call returns, across the body's capture, which is the capture's peak. The program
cannot avoid it, because PyTorch's own call chain holds the inputs. In the reproduction a 128 MiB
carried input raises the capture's peak from 432.0 MiB to 560.0 MiB, with bit-identical results.

### How MemSage found it

`memsage preflight --torch` on another case,
[pytorch-cudagraph-conditional-pool-retention](../memory-leaks/pytorch-cudagraph-conditional-pool-retention.md),
reported that case's own bug, the retained graph pool. It also warned that 128.0 MiB of GPU memory,
allocated by `aten::zeros` and last used by `aten::clone`, stayed allocated across the run's peak,
holder unknown. A trace of the allocator's history matched it to the loop's third carried input, which
the loop body never reads, and the `clone` to PyTorch's `while_loop_node`. No earlier report existed,
so we reported it upstream.

### Root cause

Under `CUDAGraphCaptureControlFlowOpDispatchMode`, `while_loop_node` copies the carried inputs before
capturing the body, so that the loop runs on buffers of its own:

```python
loop_carried = pytree.tree_map_only(
    torch.Tensor, lambda inp: inp.clone(), carried_inputs
)
```

After that clone, nothing in the captured graph reads the originals. They are still referenced by
`while_loop_node`'s `carried_inputs` parameter and by the argument tuple of the `while_loop_op` call,
so they are freed only when the call returns. Passing the `torch.zeros(...)` inline, with no local
variable in the program, gives the same peak: the hold is inside PyTorch. The issue asks whether a
captured `while_loop` can avoid keeping such inputs. Reusing an input that nothing outside PyTorch
refers to, or letting callers donate inputs, are possible directions, offered there only as
speculation.

### Reproduction

- Workload: `with_loop` from the pool-retention case. A `while_loop` runs 3 times; each iteration does
  8 steps of `relu(acc @ w) + acc` on 2048 x 2048 fp32 and returns their `torch.stack`. The carried
  inputs are a counter, `x`, and `out0 = torch.zeros((8, 2048, 2048))` (128 MiB), which the body never
  reads.
- One eager call is the warm-up and the reference. Then one capture into a CUDA graph under
  `CUDAGraphCaptureControlFlowOpDispatchMode`, one replay, and a comparison with the reference on the
  host.
- Bug: PyTorch as is. Comparison: `out0`'s storage resized to 0 right after `while_loop_node` clones
  it, which measures the peak if it were released after its last use. It is not a fix.
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.14.1+cu130, CPython 3.12.

### Measured impact

Measured without MemSage. The peak is the allocated memory during the capture, above its start.

| | Bug | `out0` released after its clone |
|---|---|---|
| Capture peak | 587,204,608 B (560.0 MiB) | 452,986,880 B (432.0 MiB) |
| Replayed output | matches eager | bit-identical to the bug's |
| `out0` in the allocator trace | allocated, cloned, still allocated at the peak, freed after the call | freed right after the clone |

Difference: 134,217,728 B, exactly `out0` (23% of the bug's capture peak). The same holds with an
explicit `torch.cuda.MemPool` and with or without memory history.

### Limitations

- One shape, one PyTorch version, one host and GPU.
- No fixed PyTorch exists; the comparison is a measurement, not a fix.
- `preflight` was run on the bug only.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` warns that 128.0 MiB of GPU memory stayed allocated across
the run's peak after its last use: a storage allocated by `aten::zeros`, last used by `aten::clone`,
released only later. That is `out0`, the carried input that `while_loop_node` clones and keeps. The
program steps no optimizer, so the check judges the whole run. The report does not name the holder
(the argument tuple of the `while_loop_op` call, still on the stack), and its remedy, "`del` the name
that keeps it", does not apply here, since no name in the program keeps it. `preflight` was not run on
the comparison.

### How it was run

`memsage preflight --torch`, one launch of the bug, 2026-12-05, with 6 s pauses before and after the
capture.

| | |
|---|---|
| Python | CPython 3.12.8 |
| PyTorch | 2.14.1+cu130 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.112.07 |

### memsage preflight report

```text
preflight: WARN
  Not checked: the model checks (LoRA setup, optimizer membership, update eligibility, phase memory, sharding, GPU sharing, requested optimizations, dead references, generation engine sleep, GPU memory outside the PyTorch allocator, learning signal) — no model was bound: the program stepped no PyTorch optimizer on its main thread, ran no Hugging Face Trainer.train(), and did not call session.bind(...).
  [warn] GPU memory held across a peak after its last use
      128.0 MiB of GPU memory stayed allocated across the peak of the run (624.0 MiB) after its last observed use:
  128.0 MiB, last used by aten::clone in the run; its release was requested in the run; holder unknown; allocated by aten::zeros
      Checked over 0 steps, to process exit.
      -> Release the tensor once it has been used for the last time: `del` the name that keeps it, let it go out of scope before the peak (for example by taking the loss inside a helper), or set it to None. MemSage's dead references check (B14) names the name when it can. The last use is the last one observed in eager PyTorch operations; a use inside a custom CUDA kernel is not seen, so check it before freeing earlier.
  [skip] GPU memory outside the PyTorch allocator
      GPU memory outside the PyTorch allocator could not be judged.
      Checked over 0 steps, to process exit.
      Not checked: GPU memory outside the PyTorch allocator — no model or optimizer was bound, so no step was observed.
      note: Each rank's evidence is in --json.
  [skip] 1 check not decided (why: --json): Losses, gradients and parameter updates with no learning signal
```

Key lines:

- `[warn] GPU memory held across a peak after its last use`: `128.0 MiB ... across the peak of the run
  (624.0 MiB)`, `last used by aten::clone`, `allocated by aten::zeros`. The run's peak is the
  capture's 560.0 MiB above the memory allocated before it.
- `Checked over 0 steps, to process exit`: with no optimizer, the check judges the whole run.

### How MemSage points to the problem

The warning gives the size, the operator that allocated the storage and the operator that last used
it. In this program the only 128 MiB `torch.zeros` is the loop's initial `out0`, and a `clone` of it
happens only inside PyTorch's `while_loop_node`. So the warning says that a carried input stays
allocated across the capture after PyTorch has copied it. Since the program keeps no name for it,
the holder must be inside PyTorch, which leads to `while_loop_node` and to the upstream report.
