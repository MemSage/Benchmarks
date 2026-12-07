# PyTorch: Inductor's mix-order reduction frees the norm backward's dead inputs only after the workspace sums

[← new-bugs](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | New bug found by MemSage (GPU peak memory: a delayed free) |
| Application | PyTorch 2.14.1+cu130 (`torch.compile` / Inductor, mix-order reduction, on by default); the codegen is unchanged on `main` (`79f8393`) |
| Upstream report | [pytorch/pytorch#208328](https://github.com/pytorch/pytorch/issues/208328), open, filed by us after MemSage found it |
| Fix / control | [PR #208329](https://github.com/pytorch/pytorch/pull/208329), open, frees the inputs that are dead after the mix-order kernel right after its launch. The comparison here is a measurement, not that PR: the generated backward with the `del`s of its dead inputs moved to right after the kernel |
| MemSage status | Reported |

### Summary

For a norm backward that Inductor compiles as a mix-order reduction, the generated wrapper launches the
kernel, then the workspace sums that finish the reduction, and only then frees the kernel's inputs.
Nothing reads those inputs after the kernel, but each `.sum(dim=0)` allocates a temporary while they
are still allocated, so the temporary cannot reuse their memory. In the reproduction the backward of a
compiled `LayerNorm(4096)` peaks at 320.0 MiB above its start, against 288.0 MiB with the frees moved
before the sums, with bit-identical outputs. The cost is transient, one sum's temporary per norm
backward, and it raises a step's peak only when a norm backward is at that peak.

### How MemSage found it

`memsage preflight --torch` on another case,
[torch-compile-backward-graph-break-logits](../gpu-dead-references/torch-compile-backward-graph-break-logits.md),
reported that case's own bug, the logits held by Dynamo's resume frame. It also reported two delayed
frees in Inductor's generated backward of that model's `LayerNorm(512)`: `primals_3` and `tangents_1`,
32.0 MiB each, not read after the kernel line but kept until their `del`. In that run the hold was not
at the run's peak, so at first it looked like a delayed free with no saving. Measuring the generated
backward with the `del`s moved showed the saving, which grows with the hidden size. We found no earlier
report, so we reported it upstream.

### Root cause

The generated backward of `nn.LayerNorm(4096)` on an `8 x 2048 x 4096` fp32 input (torch 2.14.1):

```python
triton_per_fused_native_layer_norm_backward_0.run(tangents_1, primals_1, primals_3, getitem_1, rsqrt, buf2, workspace_0, ...)
buf4 = workspace_0[0 * (1024) * (4096) : (0 + 1) * (1024) * (4096)].view(1024, 4096).sum(dim=0).view([4096])
buf6 = workspace_0[1 * (1024) * (4096) : (1 + 1) * (1024) * (4096)].view(1024, 4096).sum(dim=0).view([4096])
del workspace_0
del getitem_1
del primals_1
del primals_3
del rsqrt
del tangents_1
```

`primals_3` (the norm's saved input) and `tangents_1` (its incoming gradient), 256 MiB each here, are
last read by the kernel. The `.sum(dim=0)` calls allocate temporary memory while they are still allocated: moving their frees
before the sums lowers the backward's peak by 32.0 MiB (measured), twice the size of one 1024 x 4096
fp32 slice (16 MiB); the size of each sum's temporary was not traced further. In the mix-order codegen of `torch/_inductor/codegen/simd.py`, the kernel is called with
`deallocate_ws=False` and the partial reductions from `mix_order_partial_finishes` are written right
after it; the scheduler frees a node's last-used buffers only after the node's whole codegen, so after
those sums. PR #208329 frees, right after the kernel launch, the buffers that the node does not write
and that the sums do not read.

### Reproduction

- Workload: the issue's script. `nn.LayerNorm(4096)` on an `8 x 2048 x 4096` fp32 input is compiled,
  its generated backward is taken from `run_and_get_code`, and it is called as AOTAutograd calls it,
  with a list of inputs that `call()` clears and so owns. The measure is its peak allocated memory
  above the start.
- Bug: the generated backward as is. Comparison: the same code with the `del` lines of `call()`'s own
  inputs (`getitem_1`, `primals_1`, `primals_3`, `rsqrt`, `tangents_1`, each read by the kernel and not
  after it) moved to right after the kernel launch. It is a measurement, not a change to Inductor.
  Each launch runs both versions on the same inputs and compares their outputs bit for bit.
- For `preflight`: a compiled `Linear(4096, 4096)` + `LayerNorm(4096)` block trained with SGD for 6
  steps on a fixed `8 x 2048 x 4096` input, Inductor's code as generated (bug only).
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), driver 595.112.07, torch 2.14.1+cu130,
  CPython 3.12.8. Inductor's and Triton's caches are fresh for every launch.

### Measured impact

Measured without MemSage, the `LayerNorm(4096)` backward, one launch each.

| | Bug (as generated) | `del`s right after the kernel |
|---|---|---|
| Backward peak above start | 335,577,600 B (320.0 MiB) | 301,989,888 B (288.0 MiB) |
| Outputs | | bit-identical to the bug's |

Difference: 33,587,712 B (32.0 MiB), about 10% of the norm backward's own peak.
The upstream issue measured the same saving with the same method at other sizes: 4.0 MiB for
`LayerNorm(512)`, 64.0 MiB for `LayerNorm(8192)`, and 32.0 MiB for `RMSNorm(4096)` (one workspace sum),
the same with the saved input held elsewhere. The fix PR, ported to 2.14.1, measured a compiled
`norm -> relu -> Linear(4096, 4096)` backward: 384.0 to 352.0 MiB for LayerNorm and 368.0 to 336.0 MiB
for RMSNorm, with bit-identical gradients.

### Limitations

- One norm, one shape, one torch version, one GPU, one launch per stage.
- The comparison moves the `del`s in the generated code; it is not PR #208329, which was not run here.
- The `--train` block that `preflight` ran was not measured with the `del`s moved, so the saving at its
  step peak was not measured.
- `preflight` was run on the bug only.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` on the training block reports delayed frees in `Runner.call`
of Inductor's generated backward: `addmm` and `buf0`, 256.0 MiB each, are not read after line 403, the
mix-order kernel, but are kept until lines 407 and 408 delete them, after the workspace sums at lines
404-405. `addmm` is the LayerNorm's saved input (the Linear's output) and `buf0` the gradient flowing
into the norm backward: this bug. A third finding, `workspace_0` (32.0 MiB) kept one line past the last
sum, is the same codegen order but costs nothing, since nothing is allocated between its last read and
its `del`. The step's tracked peak, 1,216.3 MiB at step 2, is in backward. The suggested remedy,
`del addmm` after line 403, applies to generated code, so the change belongs in Inductor. `preflight`
was not run on the comparison.

### How it was run

`memsage preflight --torch -o CAPTURE workload.py --train --steps 6 --pace 1`, one launch of the bug,
2026-12-07, with MemSage built from memsage-core main `205f66e37`; then `memsage report` on the capture.
The model and optimizer were bound automatically. The workload's own peak in that launch,
1,275,365,376 B (1,216.3 MiB), equals the report's tracked peak. A child process the run started has
no GPU capture (MemSage could not load one of its own modules there); it is not the training process.

| | |
|---|---|
| Python | CPython 3.12.8 |
| PyTorch | 2.14.1+cu130 |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB, driver 595.112.07 |

### memsage preflight report

`memsage report <capture>`, its findings and checks (the per-process sections that follow are cut):

```text
DELAYED FREE
  Delayed free at cewecowelvz2w5in3cxrrksd3w2fzkcjjayxl72lb447e77mkgdr.py:404 (Runner.call): `addmm` holds 256.0 MiB in
  1 Tensor on cuda:0, 21% of the 1.2 GiB peak of tracked CUDA bytes on cuda:0; Runner.call does not read it after line
  403 but keeps it until line 407 deletes it (pid 2031910)
  Delayed free at cewecowelvz2w5in3cxrrksd3w2fzkcjjayxl72lb447e77mkgdr.py:404 (Runner.call): `buf0` holds 256.0 MiB in 1
  Tensor on cuda:0, 21% of the 1.2 GiB peak of tracked CUDA bytes on cuda:0; Runner.call does not read it after line 403
  but keeps it until line 408 deletes it (pid 2031910)
  Delayed free at cewecowelvz2w5in3cxrrksd3w2fzkcjjayxl72lb447e77mkgdr.py:405 (Runner.call): `workspace_0` holds 32.0
  MiB in 1 Tensor on cuda:0, 3% of the 1.2 GiB peak of tracked CUDA bytes on cuda:0; Runner.call does not read it after
  line 405 but keeps it until line 406 deletes it (pid 2031910)
  Model bound automatically: Sequential and SGD (custom loop; found by the optimizer's parameters, since no call of the model was seen outside compiled code).
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 5 (rank 0): libcublas.so.13 16.3 MiB; not growing.
      Where it was allocated:
        libcublas.so.13 16.3 MiB in 6 allocations (no symbols)
      Checked over 5 steps (6.9 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (6.9 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 0.81 s per process); those steps ran with this memory freed
```

The same report's delayed-free section for the training process:

```text
=== MemSage delayed-free report ===
delayed-free conclusions unavailable(not_managed): big blocks are recorded where the allocator put them, so their accesses are not probed
held at the peak by locals no longer read (tracked CUDA bytes on cuda:0; peak 1.2 GiB, exact):
#1 `addmm` in Runner.call (cewecowelvz2w5in3cxrrksd3w2fzkcjjayxl72lb447e77mkgdr.py:404): 256.0 MiB in 1 Tensor on cuda:0
   Runner.call does not read `addmm` after line 403, but holds it until line 407 deletes it (proven at 3 checkpoints near the peak)
   suggestion: `del addmm` after line 403, or end its scope sooner
#2 `buf0` in Runner.call (cewecowelvz2w5in3cxrrksd3w2fzkcjjayxl72lb447e77mkgdr.py:404): 256.0 MiB in 1 Tensor on cuda:0
   Runner.call does not read `buf0` after line 403, but holds it until line 408 deletes it (proven at 3 checkpoints near the peak)
   suggestion: `del buf0` after line 403, or end its scope sooner
#3 `workspace_0` in Runner.call (cewecowelvz2w5in3cxrrksd3w2fzkcjjayxl72lb447e77mkgdr.py:405): 32.0 MiB in 1 Tensor on cuda:0
   Runner.call does not read `workspace_0` after line 405, but holds it until line 406 deletes it (proven at 1 checkpoint near the peak)
   suggestion: `del workspace_0` after line 405, or end its scope sooner
```

Lines 401-408 of the generated backward in that launch:

```python
workspace_0 = empty_strided_cuda((8388608, ), (1, ), torch.float32)
raw_stream0 = get_raw_stream(0)
triton_per_fused_native_layer_norm_native_layer_norm_backward_view_1.run(buf0, primals_4, addmm, getitem_1, rsqrt, buf7, workspace_0, 16384, 4096, stream=raw_stream0)
buf4 = workspace_0[0 * (1024) * (4096) : (0 + 1) * (1024) * (4096)].view(1024, 4096).sum(dim=0).view([4096])
buf6 = workspace_0[1 * (1024) * (4096) : (1 + 1) * (1024) * (4096)].view(1024, 4096).sum(dim=0).view([4096])
del workspace_0
del addmm
del buf0
```

Key lines:

- `Delayed free at ...py:404 (Runner.call): `addmm` holds 256.0 MiB ...; Runner.call does not read it
  after line 403 but keeps it until line 407 deletes it`, and the same for `buf0` until line 408: the
  norm backward's inputs, held at the first workspace sum (line 404) after their last read by the
  kernel (line 403).
- `held at the peak ... (proven at 3 checkpoints near the peak)`: the hold is at the step's tracked
  peak, 1.2 GiB (1,216.3 MiB at step 2, in backward).
- `workspace_0 ... until line 406`: the same order, with no cost.
- `Model bound automatically: Sequential and SGD (... found by the optimizer's parameters, since no
  call of the model was seen outside compiled code)`: why the check could run on a compiled model.

### How MemSage points to the problem

The findings are in code that `torch.compile` generated, `Runner.call` of the compiled backward. They
name the tensors, their last read (line 403, the mix-order kernel launch) and where they are freed
(lines 407-408), and show that the workspace sums at lines 404-405 run in between, while the step's
peak is reached. Since the program cannot edit that code, the order comes from Inductor: the mix-order
codegen writes the workspace sums right after the kernel and the scheduler frees the kernel's inputs
only after the whole node. That leads to `simd.py` and to the upstream report.
