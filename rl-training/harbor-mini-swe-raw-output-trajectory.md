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
that track the input. `memsage run` on a single post-run names the same Harbor sites as the peak's big
blocks, without giving a verdict on it.

### How it was run

- `memsage preflight --seconds 900 --command` over the post-runs of the 16, 64 and 256 MiB trajectories
  in one process, bug arm, 2026-11-29, on MemSage with a later change's Python files. An earlier
  launch the same day, with the change before it merged, gave the same two findings.
- `memsage run --no-live --command` of one 256 MiB post-run, bug arm, 2026-11-28, on a MemSage
  development build from before that change merged. Report read with `memsage report --json`.

| | |
|---|---|
| MemSage | a release build with later Python changes (`preflight`); a development build of 2026-11-28 (`run`) |
| Python | CPython 3.12.7 |
| Application | Harbor 0.22.0, mini-swe-agent 2.4.6 |
| Hardware | CPU only, Linux x86_64 |

### memsage run report

2026-11-28, `memsage run --no-live --command` of one 256 MiB post-run (bug
arm). Only the JSON report was kept; its relevant parts, from `memsage report --json`:

```json
{
  "command": "run",
  "status": "not_evaluated",
  "badge": "NO VERDICT",
  "qualifier": "host-only run",
  "finding": "Peak: pid 225798 reached 851.7 MiB sampled, 798.2 MiB of it in big blocks at convert_and_save_trajectory (installed/mini_swe_agent.py:447). Host memory and processes were recorded; no process of this command recorded CUDA memory",
  "evidence": [
    {
      "kind": "peak_site",
      "basis": "observed",
      "name": "BufferedIncrementalDecoder.decode (<frozen codecs>:322) ← convert_and_save_trajectory (installed/mini_swe_agent.py:447) ← …",
      "value": "271.1 MiB",
      "context": "pid 225798's sampled peak: 271.1 MiB of 851.7 MiB in big blocks from here, 0 MiB of it still held at the end; 3 blocks of about 266.1 MiB live together, 1 of them from here",
      "notes": [
        "this code held most of the peak's big blocks, and held far less by the end; review whether the data has to be held whole at once",
        "blocks of about the same size were live together, possibly the same data held more than once (a read, a decode and a parse can each keep a copy); review"
      ]
    },
    {
      "kind": "peak_site",
      "basis": "observed",
      "name": "Path.read_text (python3.12/pathlib.py:1028) ← convert_and_save_trajectory (installed/mini_swe_agent.py:447) ← …",
      "value": "271.1 MiB",
      "context": "pid 225798's sampled peak: 271.1 MiB of 851.7 MiB in big blocks from here, 0 MiB of it still held at the end; 3 blocks of about 266.1 MiB live together, 1 of them from here",
      "notes": [
        "this code held most of the peak's big blocks, and held far less by the end; review whether the data has to be held whole at once",
        "blocks of about the same size were live together, possibly the same data held more than once (a read, a decode and a parse can each keep a copy); review"
      ]
    },
    {
      "kind": "peak_site",
      "basis": "observed",
      "name": "JSONDecoder.raw_decode (json/decoder.py:354) ← MiniSweAgent.populate_context_post_run (installed/mini_swe_agent.py:654) ← …",
      "value": "256.0 MiB",
      "context": "pid 225798's sampled peak: 256.0 MiB of 851.7 MiB in big blocks from here, 0 MiB of it still held at the end; 3 blocks of about 266.1 MiB live together, 1 of them from here",
      "notes": [
        "this code held most of the peak's big blocks, and held far less by the end; review whether the data has to be held whole at once",
        "blocks of about the same size were live together, possibly the same data held more than once (a read, a decode and a parse can each keep a copy); review"
      ]
    }
  ],
  "cpu": [
    {
      "label": "host peak",
      "value": "4,589.9 MiB",
      "context": "highest sampled cgroup usage across the run (every process in it); latest cgroup /user.slice/user-1001.slice/session-6.scope, now 3,907.1 MiB; no cgroup limit recorded"
    },
    {
      "label": "process peak",
      "value": "851.1 MiB",
      "context": "pid 225798 (python)'s own highest resident memory (the kernel's high-water mark, VmHWM)"
    },
    {
      "label": "peak sampled",
      "value": "851.7 MiB",
      "context": "highest RSS sampled at an allocation or a big block's free; running then: Path.read_text (python3.12/pathlib.py:1028) ← convert_and_save_trajectory (installed/mini_swe_agent.py:447) ← …"
    },
    {
      "label": "big at peak",
      "value": "798.2 MiB",
      "context": "blocks of 16.0 MiB or more live at the sampled peak: 271.1 MiB at BufferedIncrementalDecoder.decode (<frozen codecs>:322) ← convert_and_save_trajectory (installed/mini_swe_agent.py:447) ← …; 271.1 MiB at Path.read_text (python3.12/pathlib.py:1028) ← convert_and_save_trajectory (installed/mini_swe_agent.py:447) ← …; 256.0 MiB at JSONDecoder.raw_decode (json/decoder.py:354) ← MiniSweAgent.populate_context_post_run (installed/mini_swe_agent.py:654) ← …"
    },
    {
      "label": "big allocations",
      "value": "4,640.6 MiB",
      "context": "34 blocks of 16.0 MiB or more, by Python stack: 1,507.0 MiB in 14 at JSONDecoder.raw_decode (json/decoder.py:354) ← MiniSweAgent.populate_context_post_run (installed/mini_swe_agent.py:654) ← …; 1,507.0 MiB in 14 at JSONDecoder.raw_decode (json/decoder.py:354) ← convert_and_save_trajectory (installed/mini_swe_agent.py:446) ← …; 542.2 MiB in 2 at Path.read_text (python3.12/pathlib.py:1028) ← convert_and_save_trajectory (installed/mini_swe_agent.py:447) ← …"
    }
  ],
  "processes": {
    "root": {
      "pid": 225798,
      "state": "ended",
      "exit": 0,
      "signal": null
    }
  },
  "leak": {
    "status": "inconclusive",
    "evidence": "no suspect found, but the run ended before a growth window could open"
  }
}
```

Key lines:

- `"badge": "NO VERDICT"`, `"qualifier": "host-only run"`: `run` gives no verdict on this short-lived
  peak.
- `"finding"`: the post-run reached 851.7 MiB sampled, 798.2 MiB of it in big blocks at
  `convert_and_save_trajectory (installed/mini_swe_agent.py:447)`.
- `big at peak`: three blocks of about 266 MiB live together, the file read (`Path.read_text`), its
  decode buffer, and the `json.loads` string under `populate_context_post_run` (`:654`); the notes say
  they may be the same data held more than once.
- `big allocations`: 4,640.6 MiB in 34 blocks, from both parses (`:654` and `:446`) and the read
  (`:447`).

### memsage preflight report

2026-11-29, `memsage preflight --seconds 900 --command` over the bug arm's three post-runs. The full rendered report:

```text
preflight: POTENTIAL PEAK
  Potential peak at mini_swe_agent.py:447 (convert_and_save_trajectory): 542.2 MiB of the 927 MiB peak in 2 blocks; the largest block's site made 3 transient allocations of 17-271 MiB that track the input (pid 661765)
  Potential peak at json/__init__.py:346 (loads): 256.0 MiB of the 927 MiB peak in 1 block; its site made 6 transient allocations of 16-256 MiB that track the input (pid 661765)

captured processes: recorded
       pid     ppid kind         peak    at exit  state  command
    661765   661764 root    798.5 MiB   40.7 KiB  complete  $REPO/RL...

analyses of pid 661765 (root):
=== MemSage peak-memory contributors ===
(who was present at the highest RSS observed - co-residency,
 not confirmed waste; see each entry's note for what, if
 anything, was actually observed about its access)
peak RSS observed: 927 MiB
every entry: access coverage incomplete: big blocks are not managed, so their accesses are not probed
#1 allocated at <frozen codecs>:322 in decode <- pathlib.py:1028 in read_text <- mini_swe_agent.py:447 in convert_and_save_trajectory  (str, 271.1 MiB, freed)
   [transient unbounded materialization] 3 occurrences, sizes 17-271 MiB vary across occurrences (input-proportional); 3 allocations totalling 356 MiB within 1.0s, median lifetime 0.1s
   suggestion: this site materializes its data in one shot; if the data can be processed in chunks (pagination / streaming), up to 356 MiB of peak can be avoided
#2 allocated at pathlib.py:1028 in read_text <- mini_swe_agent.py:447 in convert_and_save_trajectory <- mini_swe_agent.py:681 in populate_context_post_run  (bytes, 271.1 MiB, freed)
   [transient unbounded materialization] 3 occurrences, sizes 17-271 MiB vary across occurrences (input-proportional); 3 allocations totalling 356 MiB within 0.9s, median lifetime 0.1s
   suggestion: this site materializes its data in one shot; if the data can be processed in chunks (pagination / streaming), up to 356 MiB of peak can be avoided
#3 allocated at decoder.py:354 in raw_decode <- decoder.py:338 in decode <- __init__.py:346 in loads  (str, 256.0 MiB, freed)
   [transient unbounded materialization] 6 occurrences, sizes 16-256 MiB vary across occurrences (input-proportional); 6 allocations totalling 672 MiB within 1.2s, median lifetime 0.2s
   suggestion: this site materializes its data in one shot; if the data can be processed in chunks (pagination / streaming), up to 672 MiB of peak can be avoided
[memsage] delayed-free details written to <capture>/allocations.bin.delayed_free.json
=== MemSage holders ===
Coverage: complete
re.Pattern  (28 of 28 proven, allocated at re/_compiler.py:766 in compile)
  Holder        : dict[key] -> module re._cache
                : dict[key] -> module re._cache2
tuple  (28 of 28 proven, allocated at re/__init__.py:289 in _compile)
  Holder        : dict -> module re._cache
                : dict -> module re._cache2
code  (4 of 4 proven, allocated at ?:?)
  Holder        : function -> module __main__.postrun
                : function -> module __main__.status_kib
                : function -> module __main__.main
                : and 1 more holder chain (see holders.json)
str  (2 of 2 proven, allocated at ?:?)
  Root          : __main__.__doc__
                : via dict.__doc__ -> str
                : 1 of 1 climbed
  Holder        : dict.__doc__ -> module.__dict__
                : function -> module __main__.reset_peak
  Unexplained   : 1 of 2 sampled object(s) with 1 reference(s) no holder
                  explains
host-memory analyses of pid 661765 not shown (no finding, not judged, or information only): delayed frees, metadata tax, retention; memsage report --verbose
```

Key lines:

- `preflight: POTENTIAL PEAK`.
- "Potential peak at mini_swe_agent.py:447 (convert_and_save_trajectory): 542.2 MiB of the 927 MiB peak in
  2 blocks; the largest block's site made 3 transient allocations of 17-271 MiB that track the input":
  Harbor reads the whole trajectory file, as `bytes` and as its decode buffer.
- "Potential peak at json/__init__.py:346 (loads): 256.0 MiB ... 6 transient allocations of 16-256 MiB
  that track the input": the parse builds the tool output as one string, twice per file.
- Peak contributors #1-#3 give the same three blocks with their stacks and the label `[transient
  unbounded materialization]` (input-proportional).

### memsage preflight report: rerun on main, 2026-12-06

Plain `memsage preflight` over a job of the three bug post-runs (16, 64 and 256 MiB), one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-06. The headline is now `DELAYED FREE`. `populate_context_post_run` keeps the first parse of the trajectory, the 256 MiB `raw_output` included, while `convert_and_save_trajectory` reads and parses the same file again. Without MemSage, `del mini_trajectory` before the conversion lowers the 256 MiB post-run's peak growth from 798 to 542 MiB, with the same ATIF. Harbor's main branch still has this code. The `POTENTIAL PEAK` lines above did not print this time; the tracked peak is the same (798.5 MiB), and the peak contributors still list both sites. Key lines:

```text
DELAYED FREE
  Delayed free at mini_swe_agent.py:681 (MiniSweAgent.populate_context_post_run):
  `mini_trajectory['messages'][3]['extra']['raw_output']` holds a 256.0 MiB str (allocated at decoder.py:354 in
  raw_decode), 32% of the 798.2 MiB big-block peak; MiniSweAgent.populate_context_post_run does not read it after line
  666 but keeps it until MiniSweAgent.populate_context_post_run returns (pid 1270564)
[...]
=== MemSage peak-memory contributors ===
(who was present at the highest RSS observed - co-residency,
 not confirmed waste; see each entry's note for what, if
 anything, was actually observed about its access)
peak RSS observed: 816 MiB
every entry: access coverage incomplete: big blocks are not managed, so their accesses are not probed
#1 allocated at <frozen codecs>:322 in decode <- pathlib.py:1028 in read_text <- mini_swe_agent.py:447 in convert_and_save_trajectory  (str, 271.1 MiB, freed)
   [transient unbounded materialization] 3 occurrences, sizes 17-271 MiB vary across occurrences (input-proportional); 3 allocations totalling 356 MiB within 1.1s, median lifetime 0.1s
   suggestion: this site materializes its data in one shot; if the data can be processed in chunks (pagination / streaming), up to 356 MiB of peak can be avoided
#2 allocated at decoder.py:354 in raw_decode <- decoder.py:338 in decode <- __init__.py:346 in loads  (str, 256.0 MiB, freed)
   [transient unbounded materialization] 6 occurrences, sizes 16-256 MiB vary across occurrences (input-proportional); 6 allocations totalling 672 MiB within 1.3s, median lifetime 0.2s
   suggestion: this site materializes its data in one shot; if the data can be processed in chunks (pagination / streaming), up to 672 MiB of peak can be avoided
```

### How MemSage points to the problem

The first lines of the preflight report name Harbor's own post-run code, `convert_and_save_trajectory` reading the trajectory file at `mini_swe_agent.py:447`, and `json.loads`, as most of the peak, and say that these allocations track the input. A user who opens that line sees the whole trajectory file being read and parsed (twice, by the six parse allocations for three files), so the question becomes why the trajectory is hundreds of MB. Looking in the file shows the untruncated `raw_output` fields, which leads to the fix: not writing them (PR #4102) or not loading the whole file. The report does not say that the input is large because mini-swe-agent keeps `raw_output`; that cause is in the file, not in the code MemSage observes.
