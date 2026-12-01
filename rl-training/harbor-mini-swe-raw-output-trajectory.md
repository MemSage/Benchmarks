# Harbor: raw tool output in mini-swe-agent trajectories exhausts post-run memory

[← rl-training](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | RL training and rollout stacks |
| Application | Harbor 0.22.0 (`4407eb5227a2`) with mini-swe-agent 2.4.6 (litellm 1.110.2) |
| Upstream report | [harbor-framework/harbor#4077](https://github.com/harbor-framework/harbor/issues/4077), open |
| Fix / control | The serializer of [harbor-framework/harbor#4102](https://github.com/harbor-framework/harbor/pull/4102) (open on 2026-11-20), which drops the raw output before the trajectory is written |
| MemSage status | Reported |

### Summary

mini-swe-agent truncates the tool output the model sees, but its native trajectory still keeps
every tool call's full output in `extra.raw_output`. Harbor's post-run step reads and parses that
file twice, so its peak RSS grows with the tool output (about 2.9x the native file), not with the
console log or the visible observation. In the upstream report a 1.53 GiB trajectory got the Harbor
process OOM-killed under a 4 GiB cgroup limit. In the reproduction, 256 MiB of tool output raised the
post-run's peak by 798.0 MiB, against 0.3 MiB with the fix.

### Root cause

mini-swe-agent's text, tool-call and Responses formats put the untruncated `output` into
`message.extra.raw_output` and `message.extra.observations[*].raw_output`. Harbor launches the
ordinary CLI, whose `InteractiveAgent.serialize` keeps both fields. Harbor's
`MiniSweAgent.populate_context_post_run` then does `json.loads(read_text())` for the usage statistics,
and `convert_and_save_trajectory` does it again for ATIF conversion. `read_text()` holds the file as
bytes and then as `str`, `json.loads` builds a string as large as the raw output, and the statistics
pass's dict is still referenced when the second parse runs.

PR #4102 adds an opt-in `omit_raw_output` option that selects a `CompactInteractiveAgent` serializer,
so the two fields are dropped before the native file is written.

### Reproduction

- Harbor's generated mini-swe-agent command, run with mini-swe-agent's `DeterministicModel` and a local
  environment (no GPU, no model API). The first tool call prints an interactive prompt repeatedly
  (`yes 'Enter a number: ' | head -c N`), as the reference executable in the report did; the second
  submits. ProgramBench's template shows the model 10,000 characters of it.
- Harbor's own, unmodified `populate_context_post_run` then runs on the logs, and its peak RSS
  (`VmHWM`, reset after imports) is measured.
- Tool output sizes 16, 64 and 256 MiB; a cap stage runs the 256 MiB post-run under
  `MemoryMax=512M` with no swap.
- Bug: the ordinary serializer. Control: PR #4102's serializer, byte for byte, on the same buggy Harbor;
  only the native serializer differs.
- Deviations: 256 MiB of tool output instead of the reported 1.03 GB in one step; Harbor's `run()` is
  mirrored, not executed (it needs a task container).
- Hardware/runtime: Linux x86_64, 24 CPUs, 60 GiB RAM, CPython 3.12.7; CPU only.

### Measured impact

Without MemSage, 2026-11-28:

| Tool output | Arm | Native file | Post-run peak growth | ATIF |
|---:|---|---:|---:|---|
| 16 MiB | bug | 17,797,205 B | +65.6 MiB | written |
| 16 MiB | control | 33,073 B | +0.3 MiB | written |
| 64 MiB | bug | 71,089,537 B | +199.5 MiB | written |
| 64 MiB | control | 33,071 B | +0.3 MiB | written |
| 256 MiB | bug | 284,258,876 B | +798.0 MiB (43 to 841 MiB) | written |
| 256 MiB | control | 33,079 B | +0.3 MiB | written |

| Cap stage (`MemoryMax=512M`, 256 MiB) | Bug | Control |
|---|---|---|
| Outcome | killed (SIGKILL), no ATIF | completed, ATIF written |

The model-visible messages and the ATIF steps are the same in both arms. Extrapolated, the reported
1.53 GiB file needs about 4.5 GiB, over the 4 GiB limit.

### Limitations

- The workload is scaled down; the link to the reported OOM is an extrapolation of a linear
  measurement plus the cap stage, not a rerun of the reported case.
- The control isolates PR #4102's serializer on the buggy Harbor rather than the PR's whole tree. The
  PR is open and may change before it merges.
- The fix bounds only the native file and Harbor's post-run; the live mini-swe-agent process still
  held the full output (1.4 GB max RSS at 256 MiB).

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight`, run over a job of three post-runs in one process (as a Harbor job
runs its trials' post-runs), gives `POTENTIAL PEAK` at Harbor's `convert_and_save_trajectory` read
(`mini_swe_agent.py:447`, 542.2 MiB in 2 blocks) and at `json.loads` (256.0 MiB), with allocations
that track the input; the fixed control passes with no findings. `memsage run` on a single post-run
names the same Harbor sites in its big-allocation rows, also when the post-run is killed under a
memory cap, without giving a verdict on it.

### How it was run

- `memsage preflight --seconds 900 --command` over the post-runs of the 16, 64 and 256 MiB trajectories
  in one process per arm, 2026-11-29; first on a development build with the preflight change before it
  merged, then repeated with the merged code. The figures below are from the merged-code run.
- `memsage run --no-live --command` of one 256 MiB post-run per arm, plus the bug inside the 512 MiB
  cap, 2026-11-28, on a MemSage development build before its merge.

| | |
|---|---|
| MemSage | 1.0.0, MemSage build `3595f207` with the merged Python files of `037a328f` (`preflight`); MemSage build `ea27d0a7`, a development build of 2026-11-28 (`run`) |
| Python | CPython 3.12.7 |
| Application | Harbor 0.22.0, mini-swe-agent 2.4.6 |
| Hardware | CPU only, Linux x86_64 |

### What MemSage reported on the bug

`preflight` over the job (3 post-runs; capture closed, peak 798.5 MiB):

```text
preflight: POTENTIAL PEAK
  Potential peak at mini_swe_agent.py:447 (convert_and_save_trajectory): 542.2 MiB of the 841 MiB peak in 2 blocks; the largest block's site made 3 transient allocations of 17-271 MiB that track the input
  Potential peak at json/__init__.py:346 (loads): 256.0 MiB of the 841 MiB peak in 1 block; its site made 6 transient allocations of 16-256 MiB that track the input
```

That excerpt is from the run before the merge; the merged-code rerun gave the same two lines with the
same sizes, of a 927 MiB peak RSS. The 542.2 MiB are the 271 MiB native file read whole, as `bytes`
and as the buffer that decodes it; the 256.0 MiB string is the tool output that `json.loads` builds.
The parse site's 6 allocations are two per file: both of Harbor's reads parse the whole file.

`memsage run` on one 256 MiB post-run:

| | Bug | Bug under the 512 MiB cap | Control |
|---|---|---|---|
| Outcome | process peak 851.1 MiB | `KILLED`, read from the record it left | process peak 53.7 MiB |
| Big allocations | 4,640.6 MiB in 34 blocks at `mini_swe_agent.py:654`, `:446` and `:447` | 813.3 MiB in 3 blocks at `mini_swe_agent.py:654`, 542.2 MiB live when it stopped; process peak 324.3 MiB | none |

The rows name `JSONDecoder.raw_decode` under `populate_context_post_run` (`:654`) and under
`convert_and_save_trajectory` (`:446`), and `Path.read_text` under `convert_and_save_trajectory`
(`:447`).

### How MemSage points to the problem

The first lines of the preflight report name Harbor's own post-run code, `convert_and_save_trajectory` reading the trajectory file at `mini_swe_agent.py:447`, and `json.loads`, as most of the peak, and say that these allocations track the input. A user who opens that line sees the whole trajectory file being read and parsed (twice, by the six parse allocations for three files), so the question becomes why the trajectory is hundreds of MB. Looking in the file shows the untruncated `raw_output` fields, which leads to the fix: not writing them (PR #4102) or not loading the whole file.

### Control

PR #4102's serializer on the same Harbor: `preflight` over the same three post-runs closed with a
0.4 MiB peak and gave `pass`, no findings. `memsage run`: no big allocations.

### What the report does and does not say

- It names Harbor's two whole-file reads and the parse as the peak, and that their size tracks the
  input. It does not say that the input is large because mini-swe-agent keeps `raw_output`; that cause
  is in the trajectory file, not in the code MemSage observes.
- A single post-run per process gets no `preflight` verdict: one occurrence cannot show that the peak
  follows the input. The job form, several post-runs in one process, is what gives the verdict.
- `memsage run` gives no verdict on this short-lived peak; its rows name the sites. An earlier MemSage
  1.0.0 build (`d5dbd788`) recorded the blocks only with libpython frames, without a Harbor site.
- MemSage's peaks are allocator bytes, while the case's `VmHWM` is resident pages; they are not
  expected to agree. The killed process's high-water mark trails what grew after the last sample.

### Verification record

| Date | Mode | Arm | Launches | Outcome |
|---|---|---|---|---|
| 2026-11-28 | `memsage run` | bug, control, bug under cap | 1 each | sites named in the bug and the capped bug; control clean |
| 2026-11-29 | `memsage preflight` over a job (pre-merge build) | bug, control | 1 each | `POTENTIAL PEAK` / `pass` |
| 2026-11-29 | `memsage preflight` over a job (merged code) | bug, control | 1 each | `POTENTIAL PEAK` / `pass` |

Every launch met the case's reproduction expectations (bug growth increasing with size, control growth
at most 0.3 MiB).
