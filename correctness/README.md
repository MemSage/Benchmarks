# Correctness: wrong results or corrupted state

Bugs whose effect is corrupted state rather than memory amount.

2 cases, each reproduced with its fixed control and reported by MemSage. Each file first analyses the problem, then gives MemSage's report.

[All results](../README.md)

| Application | Case | Problem | Upstream | What MemSage reported |
|---|---|---|---|---|
| PyO3 (fork) | [pyo3-reference-pool-cross-interpreter-free](pyo3-reference-pool-cross-interpreter-free.md) | PyO3's process-global reference pool frees objects under the wrong interpreter's arena, corrupting the heap on CPython 3.12+: died 3 of 3 runs with 4 interpreters, clean with 1. | A PyO3 fork; no public issue | MemSage 1.19.3 runtime check: cross-interpreter free, block owned by interpreter 4 freed by 2 |
| PyO3 (fork) | [pyo3-shared-type-object-refcount](pyo3-shared-type-object-refcount.md) | One Rust-defined type object is shared and refcounted by every interpreter without coordination: died 3 of 3 runs with 8 interpreters and 200,000 calls, survived with 0 calls. | A PyO3 fork; no public issue | MemSage 1.19.3 + development check: warns `builtins.Counter` shared across interpreters 1 and 2 |
