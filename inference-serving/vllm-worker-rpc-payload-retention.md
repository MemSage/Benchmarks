# vLLM: worker RPC loop keeps the last deserialized payload during the next dequeue

[← inference-serving](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Inference servers |
| Application | vLLM 0.27.1 (before the fix, like v0.28.0), PyTorch 2.13.0+cu130 |
| Upstream report | [vllm-project/vllm#43639](https://github.com/vllm-project/vllm/issues/43639) (fixed); earlier attempt [PR #45248](https://github.com/vllm-project/vllm/pull/45248) closed unmerged |
| Fix / control | [PR #51979](https://github.com/vllm-project/vllm/pull/51979) (merged 2026-08-24, `4ca856b0`; not in v0.28.0, in v0.29.0), its `multiproc_executor.py` change applied to 0.27.1 |
| MemSage status | Reported |

### Summary

vLLM 0.27.1's worker loop `worker_busy_loop` keeps the last RPC's
deserialized arguments alive while it waits for, and deserializes, the next
one. A 512 MiB CPU tensor sent by `collective_rpc` stays in the idle worker
(+512.0 MiB anonymous RSS, 0 with PR #51979), and two payloads overlap during
the next dequeue (high-water +1,020.0 vs +510.6 MiB). The reporter (8x B300,
production traffic) saw steady worker RSS growth and an OOM kill, with
`memray` pointing at `worker_busy_loop` → `rpc_broadcast_mq.dequeue` →
`pickle.loads`.

### Root cause

In `multiproc_executor.py`, `WorkerProc.worker_busy_loop`
binds `method`, `args`, `kwargs` and `output` as loop locals. They are only
reassigned by the next iteration's `dequeue` (line 1001 in 0.27.1), so while
that call blocks in `Poller.poll` and then deserializes the next message, the
previous payload (here a CPU tensor over the received buffer) is still alive.
PR #51979 moves one RPC iteration into its own function
(`_execute_worker_rpc`), so its locals are released before the next dequeue.
The payload is not leaked for good: it stays until the next RPC replaces it.

### Reproduction

- One `LLM` (Qwen2.5-0.5B-Instruct, eager, TP=1,
  `distributed_executor_backend="mp"`, so a separate worker process runs
  `worker_busy_loop`).
- The driver sends a 512 MiB CPU tensor to the worker through
  `llm.collective_rpc`, waits idle, then sends one tiny RPC; it reads the
  worker's `RssAnon` and `VmHWM` (high-water mark reset after model load).
- Without MemSage: 2 big RPCs per arm (about 20 s). Under MemSage: 30 big
  RPCs with 4 s idle after each.
- Arms: bug (0.27.1) and fixed (0.27.1 + PR #51979).
- Deviation: a synthetic 512 MiB payload instead of the reporter's production
  traffic. Python 3.12; one RTX PRO 4500 Blackwell (32 GB).

### Measured impact

Recorded 2026-11-28, without MemSage, one run per arm (2-RPC workload).

| Arm | Worker anonymous RSS while idle after a big RPC | High-water rise over 2 big RPCs | After one tiny RPC |
|---|---:|---:|---:|
| Bug (0.27.1) | +512.0 MiB | +1,020.0 MiB | +0.0 MiB |
| Fixed (PR #51979) | +0.0 MiB | +510.6 MiB | +0.0 MiB |

Under MemSage (30-RPC bug run) the workload measured a median of +535.3 MiB
idle (maximum +556.3 MiB), a high-water rise of +1,074.0 MiB, and +45.7 MiB
after the tiny RPC.

### Limitations

- One run per arm; the reporter's multi-GPU production setup was not run.
- The retention is bounded (one payload held, two overlapping), not
  unbounded growth; the reporter's steady growth was not reproduced.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` gives a `WARN` from its B18 check
(host memory held only by a waiting thread's dead locals): 512.0 MiB held only
by `args[0]` of `WorkerProc.worker_busy_loop` (`multiproc_executor.py:1001`)
while the worker waits in `Poller.poll`. That is the bug's holder and the
moment it matters. It is a check warning, not a leak verdict.

### How it was run

`memsage preflight --torch --seconds 600` around the case's 30-RPC workload,
bug arm only: 2026-11-29, MemSage build `3869a5e0`, one launch. Under MemSage
the workload measured a median of +540.6 MiB worker anonymous RSS while idle
(maximum +561.3 MiB) and a high-water rise of +1,074.1 MiB.

| | |
|---|---|
| MemSage build | `3869a5e0` |
| Python | 3.12 |
| PyTorch | 2.13.0+cu130 |
| vLLM | 0.27.1, `mp` executor, TP=1 |
| Model | Qwen2.5-0.5B-Instruct, eager |
| GPU | one RTX PRO 4500 Blackwell (32 GB) |

### memsage run report

Not run for this case.

### memsage preflight report

`memsage preflight --torch --seconds 600` on build `3869a5e0`, 2026-11-29:
everything MemSage printed after the workload's lines, in full.

```text
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
MemSage WARNING: the capture ends at a record boundary with no trailer: it was cut short - a full disk, a process that died before the tracker finished, or a copy that did not complete
memsage · torch preflight · snapshot · process-563065-a90a67f8a0e6 · overhead not measured
────────────────────────────────────────────────────────────────────────────
UNAVAILABLE  no PyTorch GPU use seen
Nothing to capture on the GPU

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  No per-device GPU peak was recorded.

COVERAGE
  step changes unavailable (unavailable: segmented_spool_uncertified)
  allocation sites declined (cuda_not_initialized)

NEXT
  → inspect the capture's detail
    memsage report <output> --verbose
    machine-readable: memsage report <output> --json
    check whether growth continues in a long run (command template): memsage run --torch rpc_payload.py <same arguments>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
memsage · torch preflight · snapshot · process-563339-696dc10c0b71 · overhead not measured
────────────────────────────────────────────────────────────────────────────
UNAVAILABLE  no PyTorch GPU use seen
Nothing to capture on the GPU

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  No per-device GPU peak was recorded.

COVERAGE
  step changes unavailable (unavailable: segmented_spool_uncertified)
  allocation sites declined (cuda_not_initialized)

NEXT
  → inspect the capture's detail
    memsage report <output> --verbose
    machine-readable: memsage report <output> --json
    check whether growth continues in a long run (command template): memsage run --torch rpc_payload.py <same arguments>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
memsage · torch preflight · snapshot · process-563342-78f5ab5302fe · overhead not measured
────────────────────────────────────────────────────────────────────────────
UNAVAILABLE  no PyTorch GPU use seen
Nothing to capture on the GPU

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  No per-device GPU peak was recorded.

COVERAGE
  step changes unavailable (unavailable: segmented_spool_uncertified)
  allocation sites declined (cuda_not_initialized)

NEXT
  → inspect the capture's detail
    memsage report <output> --verbose
    machine-readable: memsage report <output> --json
    check whether growth continues in a long run (command template): memsage run --torch rpc_payload.py <same arguments>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.
No PyTorch GPU use seen in 2 processes that never imported torch (process-563295-fed0c1eebd0a, process-563408-fe2207209ae9): their sections are in each <capture>/report.txt, memsage report --verbose and --json.
Module snapshots are boundary-based; arbitrary direct dictionary rebindings between observed boundaries may be missed.
GPU training evidence and analysis: <output>/training
preflight: WARN
  Not checked: the model checks (LoRA setup, optimizer membership, update eligibility, phase memory, sharding, GPU sharing, requested optimizations, dead references, storage lifetimes, generation engine sleep, GPU memory outside the PyTorch allocator, parameter updates) — no model was bound: the program stepped no PyTorch optimizer on its main thread, ran no Hugging Face Trainer.train(), and did not call session.bind(...).
  [warn] Host memory held only by a waiting thread's dead locals
      512.0 MiB is held only by locals the code does not read again, while thread MainThread is in Poller.poll (poll.py:106) without the GIL: found in 20 samples 5 s apart, the first and last about 130.8 s apart (512.0 MiB CPU tensor storage on memory another object provides):
  args[0] (512.0 MiB)  in vllm: multiproc_executor.py:1001 in WorkerProc.worker_busy_loop, reassigned at line 1001; held inside vllm, reached from rpc_payload.py:61 in main
  512.0 MiB of it is tensor storage on memory another object provides (such as torch.frombuffer over a received message): a `del` frees it only if nothing else holds that object
      Not checked: waiting threads' dead locals — some frames could not be analysed (a function that reads its locals by name, an escaped frame or an active tracer).
      -> Delete the name before the loop waits (`del name`), or move one iteration into its own function so its locals go when it returns, so that the next wait does not keep the last request's memory. The saving is an upper bound: freed heap memory is not always returned to the operating system.
  [skip] GPU memory outside the PyTorch allocator
      GPU memory outside the PyTorch allocator could not be judged.
      Checked over 0 steps.
      Not checked: GPU memory outside the PyTorch allocator — a forked process did not bind its model again.
      Not checked: GPU memory outside the PyTorch allocator — the processes disagree on rank or world size.
      Not checked: GPU memory outside the PyTorch allocator — no model or optimizer was bound, so no step was observed.
      note: Each rank's evidence is in --json.
  [skip] 3 checks not decided (why: --json): Redundant copies under sharding; Ranks sharing one GPU; Parameters the optimizer never changed
preflight advisory reports: <output>
capture: 1 + 6 processes, 1193.8 MiB peak (root), incomplete
c10 CPU and pinned allocations are also present in the host stream
```

Key lines:

- `[warn] Host memory held only by a waiting thread's dead locals`: the B18 check.
- `512.0 MiB is held only by locals the code does not read again, while thread MainThread is in Poller.poll (poll.py:106) without the GIL: found in 20 samples 5 s apart`: the worker keeps the payload while it waits for the next message.
- `args[0] (512.0 MiB)  in vllm: multiproc_executor.py:1001 in WorkerProc.worker_busy_loop, reassigned at line 1001`: line 1001 is the loop's `dequeue` call, so the last RPC's argument lives until the next one replaces it.
- `-> ... move one iteration into its own function so its locals go when it returns`: the remedy PR #51979 applies.
- `Not checked: waiting threads' dead locals — some frames could not be analysed`: the check's coverage was partial; the two-payload overlap during the next dequeue is not reported.

### How MemSage points to the problem

A user sees a warning that 512.0 MiB of CPU tensor storage in the worker is held only by `args[0]` of `WorkerProc.worker_busy_loop`, a local the code does not read again, while the thread waits in `Poller.poll` at the loop's `dequeue` line. That names the RPC payload, the loop that keeps it, and that it is kept while waiting for the next message. The fix is to release the iteration's locals before the next dequeue, which PR #51979 does by moving one RPC iteration into its own function.
