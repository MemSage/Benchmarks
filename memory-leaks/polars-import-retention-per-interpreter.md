# polars: importing polars into a subinterpreter retains memory every time

[← memory-leaks](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Memory leaks and retention |
| Application | A fork of polars (polars 1.43.2) built on a PyO3 fork for subinterpreter support; CPython 3.14 |
| Upstream report | A fork of polars; no public issue |
| Fix / control | No fix. The control is the same instrument importing a stdlib module (`json`) instead of polars |
| MemSage status | Reported |

### Summary

Importing polars into a subinterpreter retains tens of KB per import that are never returned. In the
reproduction, importing polars into a new subinterpreter each round grew RSS by 43.8 KB per round
(12.5 -> 74.2 MB over 150 rounds), against +0.1 KB per round for `json`. The rate varies between runs
(43.6, 44.0 and 64.0 KB per round have been measured). One contributor is known; the rest of the cause
is not.

### Root cause

Partly known. `polars/__init__.py:46` sets the environment variable `_RJEM_MALLOC_CONF` to its own
value plus the existing one. The environment belongs to the process, so every import makes the value
39 bytes longer and the old copies stay. Unsetting the variable after each round, without MemSage,
halved the growth (126 -> 63 MB from round 20 on; one run each). The other half is not explained.

### Reproduction

- An instrument that, each round, creates a subinterpreter, imports the module under test in it and
  ends it, sampling RSS.
- Bug: polars from the fork. Control: `json`.
- For MemSage: 1,500 rounds under `run`.
- Hardware and runtime: x86_64 Linux; CPython 3.14.4 (reproduction) and 3.14.10 (2026-11 MemSage
  runs).

### Measured impact

Without MemSage (2026-11-13), 150 rounds:

| Module | RSS slope | RSS over 150 rounds |
|---|---|---|
| `json` (control) | +0.1 KB/round | 12.5 -> 15.6 MB |
| polars (bug) | +43.8 KB/round | 12.5 -> 74.2 MB |

### Limitations

- The cause is only partly established; there is no fix to compare against.
- The rate varies by roughly 50% between runs.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage run` reported `POTENTIAL MEMORY LEAK DETECTED (1 suspect)`: the growing site
`_Environ.__setitem__` in subinterpreters, called from `polars/__init__.py:46`, the line behind about
half the growth. `memsage preflight` reported a `POTENTIAL LEAK` at `src/pages.c:177` (`os_pages_map`),
16.5 MiB over 135 s, which names no polars line.

### How it was run

One run of the bug per mode.

| | `run` | `preflight` |
|---|---|---|
| MemSage build | `743b5167` (2026-11-26) | `b90b17cc` (2026-11-27) |
| Python | CPython 3.14.10 | CPython 3.14.10 |
| Libraries | polars 1.43.2 from the fork | same |
| Hardware | x86_64 Linux, CPU only | same |

### What MemSage reported on the bug

- `run` (`743b5167`): `POTENTIAL MEMORY LEAK DETECTED (1 suspect)`, the growing site
  `_Environ.__setitem__` (`<frozen os>:715`, in subinterpreters, sampled) in 2 growth windows,
  called from `polars/__init__.py:46`.
- `preflight` (`b90b17cc`): `POTENTIAL LEAK` at `src/pages.c:177` (`os_pages_map`), 16.5 MiB over
  135 s.
- An earlier `run` on `30fe9325` (2026-11-25, 1,500 rounds) gave the same suspect, about 7.3 and
  10.1 MiB allocated in its two windows, all of it not freed, and said resident memory grew about
  126 MiB in 138 s.

### How MemSage points to the problem

The `run` report names a growing allocation in subinterpreters made by `os.environ.__setitem__`,
called from line 46 of `polars/__init__.py`. Reading that line shows polars appending to the process
environment variable `_RJEM_MALLOC_CONF` on every import, so the value grows and old copies stay.
Unsetting the variable after each import halved the growth, which confirms this contributor. The rest of the growth is not explained by the
report.

### Control

The `json` control under `run` was run once on a development build of 2026-11-25 (9,000 rounds): no
suspect, but `LEAK CHECK INCONCLUSIVE`, so it is not a clean result. The `preflight` control was not
run.

### What the report does and does not say

- `run` names the polars line responsible for about half the growth.
- `preflight` reports memory-mapping growth only and names no polars line.
- Neither explains the other half of the growth; the sampled sizes are estimates.

### Verification record

| Date | Build | Run | Outcome |
|---|---|---|---|
| 2026-11-13 | none | polars and `json`, 150 rounds | +43.8 vs +0.1 KB/round |
| 2026-11-25 | `30fe9325` | `run`, bug x1 | 1 suspect, called from `polars/__init__.py:46` |
| 2026-11-25 | development build | `run`, `json` x1 | no suspect, `LEAK CHECK INCONCLUSIVE` |
| 2026-11-26 | `743b5167` | `run`, bug x1 | 1 suspect, called from `polars/__init__.py:46` |
| 2026-11-27 | `b90b17cc` | `preflight`, bug x1 | `POTENTIAL LEAK` at `os_pages_map`, 16.5 MiB |
