# datasets: fingerprinting an in-memory dataset pickles its whole table in memory

[← new-bugs](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | New bug found with MemSage's capture (host peak memory) |
| Application | Hugging Face datasets main `484fb29` (5.2.1.dev0), pyarrow 26.0.1, dill 0.4.1, CPU only; the same `Hasher.hash` is in datasets 5.2.0 |
| Upstream report | [huggingface/datasets#9328](https://github.com/huggingface/datasets/issues/9328), open, filed by us after MemSage's capture showed it |
| Fix / control | [PR #9329](https://github.com/huggingface/datasets/pull/9329), open: stream the pickle into the hash, with unchanged fingerprints. The control is datasets main with that PR's `Hasher.hash` applied at run time |
| MemSage status | Not detected |

### Summary

A `Dataset` made from in-memory data (`from_dict`, `from_pandas`, ...) is given a fingerprint when it
is created, and computing it pickles the dataset's whole Arrow table into memory only to hash it. The
pickler's stream holds a copy of every buffer, and `getvalue()` copies the stream once more. In the
reproduction `Dataset.from_dict` on 1,764 MiB of float32 images peaks at 8,850.7 MiB above its start,
against 1,777.9 MiB with a random fingerprint: hashing costs about four times the data, and 3.4 s of
the call's 3.6 s. The fix PR lowers the peak to 7,078.7 MiB, one copy of the pickle less, with the
same fingerprint.

### How MemSage found it

`memsage preflight --torch` on another case,
[datasets-iterable-torch-format-copy](../performance/datasets-iterable-torch-format-copy.md), had no
finding. Its capture, however, showed a large host peak at setup: `datasets`' `generate_fingerprint`
dill-pickling the whole in-memory table, a 3.5 GiB block and four 1.76 GiB blocks. That is not that
case's bug. No MemSage check reported it; it was found by reading the capture's host allocation data.
No earlier report existed ([datasets#8339](https://github.com/huggingface/datasets/pull/8339) made
the hash independent of the table's chunking, not of its size), so we reported it upstream and
proposed the fix.

### Root cause

`Dataset.__init__` calls `generate_fingerprint(self)` (`arrow_dataset.py`), which hashes the
dataset's `__dict__`, including its `InMemoryTable`, through `Hasher.hash` (`fingerprint.py`):

```python
@classmethod
def hash(cls, value: Any) -> str:
    return cls.hash_bytes(dumps(value))
```

`dumps` (`utils/_dill.py`) pickles the value into a `BytesIO` and returns `getvalue()`. For an Arrow
table every buffer is serialized into the stream (after `_save_arrowTable` combines each column's
chunks), the `BytesIO` holds the whole stream, and `getvalue()` copies it once more. `from_dict` takes
no fingerprint argument, and `disable_caching()` does not stop `__init__` from computing one, so the
user cannot avoid it. PR #9329 pickles with the same `Pickler` into a write-only object that feeds each
chunk to the `xxh64`, so the digests do not change. The issue also describes a further step, pickle
protocol 5 with out-of-band buffers hashed in place (3,543 MiB in its script), which changes every
fingerprint and is not in the PR.

### Reproduction

- Workload: the issue's script. 768 float32 images of 3 x 448 x 448 (1,764 MiB) and a label column,
  then `Dataset.from_dict(data, features=...)` with an `Array3D` feature.
- The measure is `from_dict`'s peak RSS (`VmHWM`, reset to the current RSS through
  `/proc/self/clear_refs` just before the call) above the RSS at its start, its time, and the
  dataset's fingerprint.
- Bug: datasets main `484fb29` as is. Control: `Hasher.hash` streaming the pickle into the hash (PR
  #9329's change). Reference: `generate_fingerprint` replaced by `generate_random_fingerprint`, the
  issue's `random` mode, which measures `from_dict` without hashing the table (not a fix).
- datasets is installed from source with the issue's pinned packages into a directory named
  `site-packages`: dill pickles pyarrow's classes by reference only when their module is under such a
  directory, and otherwise fails with `Can't pickle <class 'MonthDayNano'>` before the bug. datasets
  5.2.0 from PyPI with pyarrow 26.0.1 failed the same way here.
- Hardware and runtime: CPU only, Linux; CPython 3.12.8; torch 2.14.1+cu130 only for
  `preflight --torch` (the workload does not use it).

### Measured impact

Measured without MemSage, one launch each.

| | Bug | Control (PR #9329) | Random fingerprint (reference) |
|---|---|---|---|
| `from_dict` peak above start | 9,280,638,976 B (8,850.7 MiB) | 7,422,603,264 B (7,078.7 MiB) | 1,864,245,248 B (1,777.9 MiB) |
| `from_dict` time | 3.63 s | 2.69 s | 0.27 s |
| Fingerprint | `020ec9b69879569d` | the same | random |
| Rows | 768, first image equal | the same | the same |

Hashing the table costs 7,072.8 MiB above the random-fingerprint run, about four times the data
(1,764 MiB). The fix lowers the peak by 1,772.0 MiB, one copy of the pickle, with the same
fingerprint; the rest is the pickling itself. These match the issue's figures (8,849, 7,078 and
1,777 MiB).

### Limitations

- One data shape, one datasets commit, one host, one launch per stage.
- The control is an unmerged change applied at run time, not a released datasets.
- Peak RSS includes allocator effects.
- MemSage did not report the bug; the case rests on the measurement above.

## Part 2: MemSage report

### Verdict

**Not detected.** `memsage preflight --torch` on the bug has no finding. The program uses no GPU and
steps no optimizer, so the model checks did not run, and no host-memory check compares a transient
peak with the size of its input: the pickler's blocks are freed within the call. Only
`memsage report --verbose` shows the bug, in its list of peak-memory contributors, as information:
three of the five largest blocks present at the 11,064 MiB peak RSS are the pickler's copies of the
table (1,768.0, 1,764.0 and 1,764.0 MiB, allocated in `pickle.py` under dill's `save`). It does not
name `generate_fingerprint` or `Hasher.hash` in the lines shown, and it does not call the blocks waste.
This is how the bug was found, from the capture, not from a warning. `preflight` was not run on the
control.

### How it was run

`memsage preflight --torch -o CAPTURE workload.py --variant bug --pace 2`, one launch of the bug,
2026-12-07, with MemSage built from memsage-core main `205f66e37`; then `memsage report` and
`memsage report --verbose` on the capture. CPU only (`CUDA_VISIBLE_DEVICES` empty). The workload's
output in that launch has the baseline's fingerprint (`from_dict` peak 9,311,543,296 B, 8,880.2 MiB,
under MemSage).

| | |
|---|---|
| Python | CPython 3.12.8 |
| PyTorch | 2.14.1+cu130 (for `preflight --torch` only) |
| Libraries | datasets main `484fb29`, pyarrow 26.0.1, dill 0.4.1 |
| Device | CPU only, Linux |

### memsage preflight report

`memsage report <capture>`, its preflight section:

```text
preflight: no findings, but the model checks did not run
  Not checked: the model checks (LoRA setup, optimizer membership, update eligibility, phase memory, sharding, GPU sharing, requested optimizations, dead references, storage lifetimes, generation engine sleep, GPU memory outside the PyTorch allocator, learning signal) — no model was bound: the program stepped no PyTorch optimizer on its main thread, ran no Hugging Face Trainer.train(), and did not call session.bind(...).
  [skip] GPU memory outside the PyTorch allocator
      GPU memory outside the PyTorch allocator could not be judged.
      Checked over 0 steps, to process exit.
      Not checked: GPU memory outside the PyTorch allocator — no model or optimizer was bound, so no step was observed.
      note: Each rank's evidence is in --json.
  [skip] 1 check not decided (why: --json): Losses, gradients and parameter updates with no learning signal
```

The same report ends its host-memory section with:

```text
host-memory analyses of pid 2026370 not shown (no finding, not judged, or information only): delayed frees, allocator regions, peak contributors, metadata tax, retention, holders; memsage report --verbose
```

`memsage report --verbose`, its peak-memory contributors:

```text
=== MemSage peak-memory contributors ===
(who was present at the highest RSS observed - co-residency,
 not confirmed waste; see each entry's note for what, if
 anything, was actually observed about its access)
peak RSS observed: 11064 MiB
every entry: access coverage incomplete: big blocks are not managed, so their accesses are not probed
#1 allocated at pickle.py:254 in write_large_bytes <- pickle.py:797 in _save_bytes_no_memo <- pickle.py:809 in save_bytes  (native buffer, 1768.0 MiB, freed)
#2 allocated at pickle.py:828 in save_bytearray <- pickle.py:558 in save <- _dill.py:423 in save  (bytes, 1764.0 MiB, freed)
#3 allocated at pickle.py:576 in save <- _dill.py:423 in save <- _dill.py:71 in save  (bytearray, 1764.0 MiB, freed)
#4 allocated at features.py:1711 in numpy_to_pyarrow_listarray <- features.py:1771 in any_np_array_to_pyarrow_listarray <- features.py:1787 in to_pyarrow_listarray  (native buffer, 1764.0 MiB, freed)
#5 allocated at workload.py:75 in main <- workload.py:109 in <module>  (native buffer, 1764.0 MiB, freed)
```

Key lines:

- `preflight: no findings, but the model checks did not run`: no warning about the bug.
- `#1` to `#3`: three blocks the size of the table (1,764 MiB), allocated by the pickler (`pickle.py`
  under dill's `_dill.py` `save`), present at the peak RSS and freed afterwards. `#4` is datasets'
  conversion of the images to Arrow and `#5` the workload's own array, both expected.
- `co-residency, not confirmed waste`: the list says who was present at the peak, not that anything
  was wrong.
- The same `--verbose` output's allocator triage reports RSS far above live bytes (up to 5,789 MiB,
  mostly in holes under live glibc blocks), also information only, without naming the pickler.

### How MemSage points to the problem

It does not point to it with a finding. What it gives is the list of blocks present at the host peak
with their allocation stacks. Three copies of a 1.7 GiB table allocated by `pickle` under `dill`, in a
program that never pickles anything itself, are the clue: following them to the caller leads to
`generate_fingerprint` in `Dataset.__init__` and to `Hasher.hash` building the whole pickle in memory.
Reading that list was a manual step. A check that compared a transient host peak with the size of the
data it was made from would be needed to turn it into a finding.
