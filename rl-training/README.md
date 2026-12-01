# RL training and rollout stacks

Memory problems in reinforcement-learning stacks where training and rollout engines share GPUs or exchange large payloads.

3 cases, each reproduced with its fixed control and reported by MemSage. Each file first analyses the problem, then gives MemSage's report.

[All results](../README.md)

| Application | Case | Problem | Upstream | What MemSage reported |
|---|---|---|---|---|
| Harbor 0.22.0 + mini-swe-agent 2.4.6 | [harbor-mini-swe-raw-output-trajectory](harbor-mini-swe-raw-output-trajectory.md) | mini-swe-agent's trajectory keeps every tool call's untruncated `raw_output`, so Harbor's post-run reads and parses a file the size of all the output twice: +798.0 MiB peak for 256 MiB of output (+0.3 MiB with the fix), and a 1.53 GiB trajectory was OOM-killed under 4 GiB in the report. | [harbor#4077](https://github.com/harbor-framework/harbor/issues/4077); fix [PR #4102](https://github.com/harbor-framework/harbor/pull/4102) (open) | `memsage preflight` over a job of 3 post-runs: `POTENTIAL PEAK` at `mini_swe_agent.py:447` (542.2 MiB in 2 blocks) and `json.loads` (256.0 MiB), tracking the input; control `pass` |
| SGLang 0.5.10 | [sglang-swa-kvpool-memory-saver-ignored](sglang-swa-kvpool-memory-saver-ignored.md) | With `--enable-memory-saver`, `/release_memory_occupation` frees 0.2% of a sliding-window model's 24.20 GiB KV pool (100.2% with the fix), so a colocated trainer's 12 GiB allocation hits CUDA OOM. | [radixark/miles#860](https://github.com/radixark/miles/issues/860); fixed by [sglang#40979](https://github.com/sgl-project/sglang/pull/40979) | `memsage preflight --torch` on the colocated trainer: B17 warns "SGLang held 24.9 GiB at 4 of 4 training steps ... it can release its memory but did not"; control `pass` |
| Unsloth 2025.10.12 + TRL 0.23.0 + vLLM 0.11.0 | [unsloth-vllm-standby-no-sleep](unsloth-vllm-standby-no-sleep.md) | With `UNSLOTH_VLLM_STANDBY=1` nothing sets `vllm_enable_sleep_mode`, so the colocated vLLM engine stays awake through every GRPO training step: 30.2 GB of device memory above the pre-load reading, against 0.26 GB with the fix. | [unsloth#3512](https://github.com/unslothai/unsloth/issues/3512); fixed by [PR #3517](https://github.com/unslothai/unsloth/pull/3517) | `memsage preflight --torch`: B17 `WARN`, engine built with sleep enabled but awake in training, holding 27.9 GiB, no sleep call seen (fixed arm not rerun) |
