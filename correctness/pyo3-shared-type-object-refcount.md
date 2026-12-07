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

**Reported.** Under `memsage run`, MemSage warns that the extension type `builtins.Counter` was created
by interpreter 1 and is creating instances in interpreter 2, and explains that both adjust one
reference count with no coordination, so it can be freed while the other still uses it. It reports the
sharing, the precondition of the race, not the race itself.

### How it was run

Under MemSage's runtime monitoring (`memsage run`), one full run on 2026-10-15: the bug arm
(8 interpreters, 200,000 calls) through the case's controller. The shared-type check was in a MemSage
development change at the time. The extension needs glibc's
`glibc.rtld.optional_static_tls` tunable to load under MemSage.

| | |
|---|---|
| MemSage | a development change adding the shared-type check |
| Python | CPython 3.14.4 |
| Library | the PyO3 fork at `17b64a5e`; a reproducer extension |
| Platform | Linux x86_64 |

### memsage run report

`memsage run` on the bug, MemSage with the shared-type check, 2026-10-15. Excerpt as recorded;
the full report was not kept.

```text
MemSage WARNING: shared type across interpreters #1: builtins.Counter at
0x791fcc269610 was created by interpreter 1 and is now creating instances in
interpreter 2. A heap type belongs to one interpreter: both are adjusting one
reference count with no coordination, so it can be freed while the other is
still using it.
```

Key lines:

- `shared type across interpreters #1: builtins.Counter`: the type that is shared.
- `created by interpreter 1 and is now creating instances in interpreter 2`: the two interpreters.
- `both are adjusting one reference count with no coordination, so it can be freed while the other is
  still using it`: the consequence, which is the crash the bug run ends in.

### memsage preflight report

Not run for this case.

### memsage preflight report: rerun on main, 2026-12-06

`memsage preflight` on the bug, one run, with MemSage built from memsage-core `main` at `549bcb17a` and run on 2026-12-06. **The bug did not reproduce:** on CPython 3.14.10 each interpreter got its own type object, so nothing was shared, and there was no finding. The case pins CPython 3.14.4.

### How MemSage points to the problem

The warning names the type, the interpreter that created it and a second interpreter using it, and
states the consequence: one reference count adjusted by two interpreters without coordination. That
points the user to the extension's type creation, which makes one type object for the whole process
instead of one per interpreter. There is no upstream fix to compare with. Because the finding is about
the sharing itself, it appears before any crash.
