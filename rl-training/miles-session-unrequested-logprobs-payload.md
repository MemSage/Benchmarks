# Miles: the session server sends agents top-k logprobs they did not ask for

[← rl-training](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | RL training and rollout stacks |
| Application | Miles at `e2354610` (session server, v1 core) with sglang 0.5.21, LiteLLM 1.110.2, openai 3.57.0 |
| Upstream report | No issue; the bug and fix are described in [radixark/miles#3716](https://github.com/radixark/miles/pull/3716), "Stop sending agents per-token logprobs they did not ask for" |
| Fix / control | PR #3716, merged 2026-10-06 as `8b5ab5c2`; the bug state is its first parent `e2354610` |
| MemSage status | Detected (`preflight` over a job of three turns, as a potential leak; `memsage run` only attributes it) |

### Summary

Miles' session server asks SGLang for per-token logprobs on every turn, since the session record
needs them for training. With top-k logprobs on (`--rollout-top-logprobs-num 128`), every token
carries 128 candidates, and before PR #3716 the server forwarded all of it to the agent even when the
agent's request did not set `logprobs`. A 16,384-token reply was 178.7 MiB. A LiteLLM agent decodes,
validates and logs it in several copies: its peak RSS grew by 4,068 to 4,109 MiB and its event loop
was blocked for 17.1 to 21.5 s, against 10 MiB and 0.1 s with the fix.

### Root cause

`resolve_request_args_by_config` overwrote the client's `logprobs` with `True` for the backend
request and did not keep the client's own value. `_chat_client_response` then removed only
`meta_info` from the reply, so the `logprobs` block, top-k candidates included, went to the agent.
The fix records the client's `logprobs` in a `ClientResponseIntent`, and `_client_response_body` omits
`logprobs` unless the client asked for them. The session record is unchanged, so training samples keep
the logprobs.

### Reproduction

- Miles' own `SessionServer` from the pinned tree, configured with `rollout_top_logprobs_num=128`.
  Only the inference engine is faked: a fake SGLang `/v1/chat/completions` returns 16,384 tokens (or
  the request's `max_tokens`) with 128 candidates each, in the OpenAI `logprobs` block and in SGLang's
  `meta_info`. No GPU and no model weights; the Qwen3-0.6B tokenizer.
- The agent is one turn per process, through raw `httpx`, the OpenAI SDK or `litellm.acompletion` (the
  path Harbor's agents use), and does not set `logprobs`. It measures the reply's bytes, the largest gap
  of a 10 ms heartbeat on its event loop, and its peak RSS growth.
- Bug: `e2354610`. Control: the same tree with PR #3716's diff applied, which reproduces the merge
  commit for every file it touches. The control also checks that an agent that asks for `logprobs`
  still gets them, and that the session record keeps them.
- Deviations: a fake engine, so the reply's exact size depends on its token strings, `bytes` arrays and
  float formatting.
- Hardware/runtime: Linux x86_64, CPU only, CPython 3.12.7, torch 2.15.0+cpu.

### Measured impact

Without MemSage, unasked turns, three repeats per SDK and arm, 2026-11-20:

| | bug (`e2354610`) | fixed (`8b5ab5c2`) |
|---|---|---|
| Reply to an agent that did not ask | **187,415,560 B** (178.7 MiB), 16,384 × 128 logprobs | **76,156 B**, no `logprobs` |
| OpenAI SDK: event-loop block | 5.7–10.2 s | 0.02 s |
| OpenAI SDK: client peak RSS growth | 2,549–2,612 MiB | 2.5–2.8 MiB |
| LiteLLM: event-loop block | **17.1–21.5 s** | 0.10 s |
| LiteLLM: client peak RSS growth | **4,068–4,109 MiB** | 10.0–10.3 MiB |
| Session record | 16,384 × 128 logprobs | the same: training data unchanged |

An agent that asks gets the full reply in both arms; the fix removes only what was not asked for.
The PR describes a reply of about 130 MiB and stalls of about 10 s (LiteLLM) and 2 s (OpenAI); the
direction and order match, and the sizes here are larger, with a different backend, host and SDK
versions.

### Limitations

- The engine is fake; a real SGLang reply would differ in size.
- One turn per agent process (three in the `preflight` job below). In an agent with many concurrent
  sessions the cost multiplies, and each turn blocks every other session's loop; that is not measured.
- Only the v1 session core is run. The PR changes v2 the same way.

## Part 2: MemSage report

### Verdict

**Detected.** `memsage preflight`, run over a job of three unasked LiteLLM turns in one agent process,
gives `POTENTIAL LEAK` on the bug at the reply's decoding: 200.4 MiB in the three reply bodies that
httpx read (`aread`), held only through reference cycles, and a forced collection reclaims 113.3 MiB
at LiteLLM's `json.dumps` of the reply, 1,048,576 `TopLogprob` objects. On the fixed control, run the
same way on the same build, it passes with no finding. The kind is wrong: every block it names is
freed when its turn ends (the process ended at 4.9 MiB), so this is a transient peak, not a leak.

### How it was run

- `memsage preflight --seconds 1500 --command -- python -s -P client.py --sdk litellm --max-tokens
  4096,6144,8192`, one launch per arm, 2026-11-30, read back with `memsage report`. The turns are
  smaller than 16,384 tokens because a single full-size turn does not finish under `preflight`: it was
  still running at the 600 s and 900 s limits, and cutting it there leaves the reply's copies live and
  compares a cut bug turn with a finished control turn. Three smaller turns per process finish.
- `memsage run` of one unasked 16,384-token LiteLLM turn per arm, 2026-11-29.

| | |
|---|---|
| MemSage | memsage-core main `e0bdea9b` (`preflight`); main `3595f207` (`run`, bug arm; the fixed arm ran on a later development build) |
| Python | CPython 3.12.7 |
| Libraries | sglang 0.5.21, LiteLLM 1.110.2, httpx 0.28.1, pydantic, transformers 5.12.1 |
| Hardware | CPU only, Linux x86_64 |

### memsage run report

`memsage run` gives a CPU-only program no verdict (`NO VERDICT`, host-only run), and its leak check
rightly finds no suspect. It does attribute the bug arm's peak:

| | bug | fixed |
|---|---|---|
| Verdict | `NO VERDICT` (`not_evaluated`), leak check inconclusive | the same |
| Top sites | `TypeAdapter.validate_python` (pydantic) ← `Choices.__init__` ← `convert_to_model_response_object` ← `OpenAIChatCompletion.acompletion` (LiteLLM) | none: its one window recorded no result |
| `peak_site` evidence | `Logging.post_call` (`litellm_logging.py:1911`) and `JSONEncoder.iterencode` ← `Logging.post_call` (`:1895`), each holding one of 2 blocks of about 227.0 MiB live together | none; no block of 16 MiB or more |
| Agent peak (VmHWM) | 4,337.0 MiB | 215.4 MiB |

The fixed arm's window recorded no result, so this run does not show the decoding absent on the
control.

### memsage preflight report

The job's verdicts and findings, from `memsage report`:

| | bug | fixed |
|---|---|---|
| Turns (`max_tokens` 4,096 / 6,144 / 8,192) | 110.0 / 184.4 / 226.8 s, all completed | 4.0 / 4.2 / 6.6 s, all completed |
| Agent peak (`ru_maxrss`) | 3,132 → 4,502 → 5,521 MiB | 402 → 417 → 421 MiB |
| Capture | 1 process, complete, closed; 1,883.2 MiB peak, 4.9 MiB at exit | 1 process, complete, closed; 6.5 MiB peak |
| Verdict | **`POTENTIAL LEAK`** (`memsage report` exit 1) | **`pass`** (exit 0), no finding |

The bug's finding:

```text
Potential leak at li:979 in aread: 200.4 MiB held only through reference cycles (200.4 MiB in 3 block(s) freed by the garbage collector during the run, not at refcount zero)
```

Key lines:

- `aread`, 200.4 MiB in 3 blocks: the three replies' bodies as httpx read them (about 45, 67 and
  89 MiB), kept by a reference cycle until a collection.
- A forced collection also reclaimed 113.3 MiB in 1 object at `encoder.py:258 in iterencode` ←
  `json.dumps`, cycle shape `list -> TopLogprob (x1048576)`: LiteLLM's JSON encoding of the
  8,192-token reply's 8,192 × 128 candidates, the same post-call logging that `memsage run` names.
- On the control, the only analyses are holders (LiteLLM's client cache, `linecache`).

What the result does not show:

- It is a leak verdict for a peak. The blocks are freed during the run; memsage-core's `POTENTIAL
  PEAK` verdict does not fire here.
- The findings vary between runs. An earlier launch of the same job on the same build gave the same
  verdict with a second finding, `pydantic_core` growing 1,675.9 MiB at `pydantic/type_adapter.py:410`
  (`validate_python`); the control passed again.
- The capture's 1.8 GiB peak is not the agent's 5.5 GiB.
- `preflight` slows each turn 12 to 14 times, almost all of it in the event-loop block. The overhead,
  the close time, the verdict's kind and the capture's peak are filed as memsage-core#1145.

### How MemSage points to the problem

Both reports point at the agent's handling of the reply: httpx reading the body, LiteLLM converting
and logging it, pydantic validating it, and a million `TopLogprob` objects in one reply. A user who
sees top-k logprob objects in a reply the agent never asked logprobs for looks at what the session
server sends back, which leads to the server forwarding the backend's `logprobs` regardless of the
client's request, the bug PR #3716 fixes. MemSage does not say that the agent did not ask for them;
that comes from comparing the reply with the request.
