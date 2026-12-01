# PyO3: one type object shared by every interpreter, raced on by all of them

[← correctness](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Correctness (wrong results or corrupted state) |
| Application | A PyO3 fork with per-interpreter state (commit `17b64a5e`), a Rust extension defining a type, CPython 3.14.4 |
| Upstream report | None public. The fork is not publicly reachable; there is no upstream fix commit |
| Fix / control | No fix. The control is the same binary making zero method calls |
| MemSage status | Reported |

### Summary

A Rust-defined (heap) type object is created once and shared by every subinterpreter. All of them
adjust its reference count with no coordination, so the count goes wrong and the type can be destroyed
while still in use. With 8 interpreters and 200,000 method calls, the process died in 3 of 3 repeats
(an allocator abort in 1 of 3, silent SIGSEGV otherwise); with zero calls it survived.

### Root cause

A heap type belongs to one interpreter, but the extension creates the type once and every interpreter
uses the same object. All of them increment and decrement its reference count with no coordination
between interpreters, so concurrent updates race and the count goes wrong. The sharing exists in both
arms; the number of calls decides whether corruption follows.

### Reproduction

- 8 subinterpreters using one extension type.
- Bug: 200,000 method calls. Control: the same binary with 0 calls.
- A separate correct program, the documented threaded-subinterpreter idiom (interpreters created on the
  main thread, each `exec`'d from a worker), shares no type and serves as the false-positive control.
- Runtime: Linux x86_64, CPython 3.14.4.

### Measured impact

Measured without MemSage, one recorded run on 2026-10-15:

| | Control (0 calls) | Bug (200,000 calls) |
|---|---|---|
| Exits normally | yes (`SURVIVED`) | no, 3 of 3 repeats |
| Allocator abort | no | 1 of 3; the other deaths are silent SIGSEGV |

### Limitations

- No fixed build; the control isolates the call count, not a patch.
- The extension needs the fork, which is not publicly reachable.
- The allocator-abort rate is unstable: 1 of 3 in the recorded run, 0 of 3 in an earlier one.
- One recorded run on one host.

## Part 2: MemSage report

### Verdict

**Reported.** MemSage warns that the extension type `builtins.Counter` was created by interpreter 1 and
is creating instances in interpreter 2, and explains that both adjust one reference count with no
coordination, so it can be freed while the other still uses it. It reports the sharing, not the race,
so the same finding appears on the zero-call control, where the type is shared too; this is expected.
A correct threaded-subinterpreter program that shares no type gave no finding.

### How it was run

Under MemSage's runtime monitoring, one full run on 2026-10-15: the bug arm, the zero-call control and
the correct program, each under MemSage. The shared-type check was in a MemSage development change
on top of 1.19.3 at the time. The extension needs glibc's `glibc.rtld.optional_static_tls` tunable to
load under MemSage.

| | |
|---|---|
| MemSage | 1.19.3 with a development change adding the shared-type check |
| Python | CPython 3.14.4 |
| Library | the PyO3 fork at `17b64a5e`; a reproducer extension |
| Platform | Linux x86_64 |

### What MemSage reported on the bug

```text
MemSage WARNING: shared type across interpreters #1: builtins.Counter at
0x791fcc269610 was created by interpreter 1 and is now creating instances in
interpreter 2. A heap type belongs to one interpreter: both are adjusting one
reference count with no coordination, so it can be freed while the other is
still using it.
```

### How MemSage points to the problem

The warning names the type, the interpreter that created it and a second interpreter using it, and
states the consequence: one reference count adjusted by two interpreters without coordination. That
points the user to the extension's type creation, which makes one type object for the whole process
instead of one per interpreter. There is no upstream fix to compare with. Because the finding is about the sharing itself, it appears before any crash.

### Control

- Zero-call control (same binary, 8 interpreters, survives): 1 finding, the same shared-type warning.
  The type is shared there too; only the call count decides whether corruption follows.
- Correct program (no shared type): 0 findings.

### What the report does and does not say

- It reports that a heap type is shared across interpreters and why that is unsafe.
- It does not observe the race or the miscounted reference count; it flags the precondition.
- Static types are excluded exactly (`Py_TPFLAGS_HEAPTYPE`).
- One run, on a development build of the check.

### Verification record

| Date | MemSage | Run | Outcome |
|---|---|---|---|
| 2026-10-15 | none | control, 8 interpreters, 0 calls | `SURVIVED` |
| 2026-10-15 | none | bug, 8 interpreters, 200,000 calls, 3 repeats | died 3/3; allocator abort 1/3 |
| 2026-10-15 | 1.19.3 + development change | bug | 1 finding: `builtins.Counter`, interpreter 1 -> 2 |
| 2026-10-15 | 1.19.3 + development change | zero-call control | 1 finding, the same (expected) |
| 2026-10-15 | 1.19.3 + development change | correct program | 0 findings |
