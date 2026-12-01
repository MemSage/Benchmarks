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
moment it matters. It is a check warning, not a leak verdict. No control was
run under MemSage.

### How it was run

`memsage preflight --torch` around the case's 30-RPC workload, bug arm only.

- 2026-11-29, MemSage build `3869a5e0`, one launch.
- 2026-11-28, a MemSage development build with the B18 check before it was merged, one launch.
- `memsage run` was not run.

| | |
|---|---|
| MemSage build | `3869a5e0` |
| Python | 3.12 |
| PyTorch | 2.13.0+cu130 |
| vLLM | 0.27.1, `mp` executor, TP=1 |
| Model | Qwen2.5-0.5B-Instruct, eager |
| GPU | one RTX PRO 4500 Blackwell (32 GB) |

### What MemSage reported on the bug

On `3869a5e0` (2026-11-29): `WARN` (B18), 512.0 MiB held only by `args[0]` of
`WorkerProc.worker_busy_loop` (`multiproc_executor.py:1001`) while the worker
waits in `Poller.poll`, in 20 samples 5 s apart, the first and last about
130.8 s apart.

Rendered on the 2026-11-28 development build:

```text
preflight: WARN
  [warn] Host memory held only by a waiting thread's dead locals
      512.0 MiB is held only by locals the code does not read again, while thread MainThread is in Poller.poll (poll.py:106) without the GIL: found in 21 samples 5 s apart, the first and last about 136.6 s apart (512.0 MiB CPU tensor storage on memory another object provides):
  args[0] (512.0 MiB)  in vllm: multiproc_executor.py:1001 in WorkerProc.worker_busy_loop, reassigned at line 1001; held inside vllm, reached from rpc_payload.py:61 in main
  512.0 MiB of it is tensor storage on memory another object provides (such as torch.frombuffer over a received message): a `del` frees it only if nothing else holds that object
```

Line 1001 is the loop's `dequeue` call in 0.27.1: the payload is kept across
the next dequeue, which is what PR #51979 fixes.

### How MemSage points to the problem

A user sees a warning that 512.0 MiB of CPU tensor storage in the worker is held only by `args[0]` of `WorkerProc.worker_busy_loop`, a local the code does not read again, while the thread waits in `Poller.poll` at the loop's `dequeue` line. That names the RPC payload, the loop that keeps it, and that it is kept while waiting for the next message. The fix is to release the iteration's locals before the next dequeue, which PR #51979 does by moving one RPC iteration into its own function.

### Control

Not run under MemSage. The fixed arm was run only without MemSage.

### What the report does and does not say

- It names the exact local (`args[0]`), the function, the line where it is
  reassigned, the size, and that the thread is waiting while it holds it.
- It does not report the two-payload overlap during the next dequeue (the
  high-water rise), only the idle retention.
- On the development build, the report said some frames could not be
  analysed, and the capture ended incomplete (three captures cut short).
- On build `0c1c08c7` (before B18), a 2-RPC launch was not reported: its
  `POTENTIAL LEAK` named 371.1 KiB in libzmq in the root process.

### Verification record

| Date | MemSage build | Mode | Launches | Outcome |
|---|---|---|---:|---|
| 2026-11-29 | `3869a5e0` | `preflight --torch` | 1 (bug, 30 RPCs) | `WARN` (B18), 512.0 MiB in `args[0]` of `worker_busy_loop` |
| 2026-11-28 | development build with B18 | `preflight --torch` | 1 (bug, 30 RPCs) | same `WARN` |
| not recorded | `0c1c08c7` | `preflight` | 1 (bug, 2 RPCs) | not reported |
