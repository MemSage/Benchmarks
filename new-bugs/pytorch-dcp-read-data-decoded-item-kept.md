# PyTorch: DCP's `FileSystemReader.read_data` keeps the previous decoded item while it reads the next

[← new-bugs](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | New bug found by MemSage (host peak memory: a delayed free) |
| Application | PyTorch 2.14.1 (`torch.distributed.checkpoint`, `dcp.load` from a path), CPU only; the same loop is on `main` (`4f8e805`) |
| Upstream report | [pytorch/pytorch#208357](https://github.com/pytorch/pytorch/issues/208357), open, filed by us after MemSage found it |
| Fix / control | [PR #208358](https://github.com/pytorch/pytorch/pull/208358) deletes the decoded item after its commit; it was closed without being merged on 2026-12-07, and no other fix is open. The control is torch 2.14.1 with that PR's change applied to `read_data` at run time |
| MemSage status | Reported |

### Summary

`FileSystemReader.read_data`, the reader behind `dcp.load` from a path, decodes each tensor item with
`torch.load`, copies it into its destination and commits it. The decoded tensor stays bound to a local
name until the next iteration rebinds it, which happens only after the next item has been decoded. So
while each item after the first is read, two decoded items are alive, and the load's host peak is
higher by the previous item's size. In the reproduction, loading four 256 MiB tensors peaks at 510.6 MiB
above the load's start, against 254.3 MiB with the decoded item deleted after its commit. The loaded
values are bit-identical.

### How MemSage found it

`memsage preflight --torch` on another case,
[megatron-resume-optimizer-load-oom](../gpu-peak/megatron-resume-optimizer-load-oom.md), whose resume
loads a `torch_dist` checkpoint through DCP, reported a delayed free at `filesystem.py:907` in
`FileSystemReader.read_data`: `tensor`, a 250.0 MiB tensor from `torch.load`, held until the next
iteration reassigns it. That is not that case's bug, which is Megatron-LM's own copies of the optimizer
state. We found no earlier report in PyTorch's issues
([pytorch/pytorch#201622](https://github.com/pytorch/pytorch/issues/201622), opt-in mmap loading, changes
how items are read, not this loop), so we reported it upstream and proposed the fix.

### Root cause

In torch 2.14.1 the loop decodes each item inline (`tensor = torch.load(...)`); on `main` it does so
through `item = self._load_item(req, file_slice)`. Then, for a tensor item:

```python
target_tensor.copy_(tensor)
planner.commit_tensor(req, target_tensor)
# nothing reads `tensor` (or `item`) after this
```

Nothing reads the decoded tensor after the commit, but it stays bound to `tensor` (and, on `main`, to
`item`) until the next iteration rebinds the name, after the next item has been decoded. The extra
memory is at most the largest item that is not the last one read: for a checkpoint with a large
embedding or a full unsharded weight followed by another item, up to that tensor's size. The fix PR
deletes the names after the commit:

```python
planner.commit_tensor(req, target_tensor)
del tensor, target_tensor   # and `del item` where the loop has it
```

`target_tensor` is the caller's own destination, so deleting it frees nothing; only the decoded tensor
is an extra copy. The issue notes that `FsspecReader` frees its loaded items per batch and that
`HuggingFaceStorageReader` copies each item in a helper whose locals go away when it returns.

### Reproduction

- Workload: `dcp.save` writes four 256 MiB fp32 tensors (`no_dist=True`, one file) in its own launch.
  A second launch loads them with `dcp.load` into four preallocated zero tensors, CPU only, with no
  process group.
- The load's peak is the peak RSS (`VmHWM`, reset to the current RSS through `/proc/self/clear_refs`
  just before the load) above the RSS at its start. After the load each tensor is compared with the
  saved values, one at a time, so that the comparison stays below the load's peak.
- Bug: torch 2.14.1 as is. Control: `read_data` with `del tensor, target_tensor` added after
  `commit_tensor`, compiled from the installed `read_data`'s source at start (PR #208358's change on
  2.14.1, which has no `item`).
- Hardware and runtime: CPU only, Linux; torch 2.14.1+cu130 (git `5c48869`), CPython 3.12.8.

### Measured impact

Measured without MemSage, one launch each.

| | Bug | Control (PR #208358's change) |
|---|---|---|
| Load peak above its start | 535,408,640 B (510.6 MiB) | 266,690,560 B (254.3 MiB) |
| Loaded values | equal to the saved ones | equal to the saved ones |
| SHA-256 of the loaded values | `ad173abd...` | the same |

Difference: 268,718,080 B (256.3 MiB), one decoded item (268,435,456 B) and half of the bug's load
peak. The upstream issue's standalone script gives 509.2 MiB on 2.14.1, and 509.3 MiB against
253.4 MiB with `main`'s `filesystem.py` with and without the change.

### Limitations

- One checkpoint shape (four equal items in one file), one torch version, one host, one launch per
  stage.
- The control is an unmerged change applied at run time, not a released PyTorch; the PR that proposed
  it was closed without being merged.
- Peak RSS includes allocator effects; the case's checks allow 16 MiB of slack.
- `preflight` was run on the bug only.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` reports a delayed free at `filesystem.py:907` in
`FileSystemReader.read_data`: `tensor` holds a 256.0 MiB tensor allocated at `serialization.py:2148`
in `load_tensor`, 17% of the 1,536.0 MiB big-block peak, and `read_data` does not read it again but
keeps it until line 905 reassigns it. That is the bug: the name, the line, the size and the reason. The
1,536.0 MiB peak is the four destinations (1,024 MiB) and two decoded items. The finding does not name
`target_tensor`, which the fix also deletes, but that is the caller's own destination, not an extra
copy. The program uses no GPU and binds no model, so the training checks did not run. `preflight` was
not run on the control.

### How it was run

`memsage preflight --torch -o CAPTURE workload.py --load CHECKPOINT --variant bug --pace 2`, one launch
of the bug's load, 2026-12-06, with MemSage built from memsage-core main `549bcb17a`; then
`memsage report` and `memsage report --verbose` on the capture. CPU only (`CUDA_VISIBLE_DEVICES`
empty). The workload's output in that launch has the same loaded values as the baseline (load peak
554,545,152 B, 528.9 MiB, under MemSage).

| | |
|---|---|
| Python | CPython 3.12.8 |
| PyTorch | 2.14.1+cu130 |
| Device | CPU only, Linux |

### memsage preflight report

`memsage report <capture>`, its finding:

```text
DELAYED FREE
  Delayed free at filesystem.py:907 (FileSystemReader.read_data): `tensor` holds a 256.0 MiB Tensor (allocated at
  serialization.py:2148 in load_tensor), 17% of the 1,536.0 MiB big-block peak; FileSystemReader.read_data does not read
  it again but keeps it until line 905 reassigns it (pid 1388704)
```

`memsage report --verbose`, its delayed-free section:

```text
=== MemSage delayed-free report ===
delayed-free conclusions unavailable(not_managed): big blocks are recorded where the allocator put them, so their accesses are not probed
held at the peak by locals no longer read (big blocks; peak 1536.0 MiB):
#1 `tensor` in FileSystemReader.read_data (filesystem.py:907): 256.0 MiB Tensor, allocated at serialization.py:2148 in load_tensor
   FileSystemReader.read_data does not read `tensor` again, but holds it until line 905 reassigns it (proven at 3 checkpoints near the peak)
   called from main (workload.py:91)
   suggestion: `del tensor` after its last use, or end its scope sooner
note: 1 mass-deallocation cluster(s) observed; largest freed 4 objects / 1024 MiB at once (B2).
```

Key lines:

- `Delayed free at filesystem.py:907 (FileSystemReader.read_data): `tensor` holds a 256.0 MiB Tensor
  (allocated at serialization.py:2148 in load_tensor)`: the decoded item, made by `torch.load`, held by
  `read_data`'s own local.
- `Delayed free at filesystem.py:907` and `keeps it until line 905 reassigns it`: in torch 2.14.1,
  line 905 is `tensor = cast(Tensor, torch.load(...))` and line 907 is its `torch.load(` call. The
  previous item is still held while the next one is decoded, and is released only when the decoded
  result is assigned.
- `held at the peak ... (proven at 3 checkpoints near the peak)`, `called from main (workload.py:91)`:
  the hold is at the load's peak, inside the program's `dcp.load` call.
- `suggestion: `del tensor` after its last use`: the fix.

### How MemSage points to the problem

The finding names the function, the local, the line where it is still held (the next item's
`torch.load`), the line that rebinds it, and the allocation inside `torch.load`. A local that keeps a decoded item until the loop's next
decode means two decoded items are alive during every read after the first. That leads straight to the
loop in `FileSystemReader.read_data` and to the one-line fix MemSage suggests, `del tensor` after the
commit.
