# New bugs found by MemSage

Bugs that MemSage found and that had not been reported before. Each one was traced to its cause, checked
against the upstream issues and pull requests, and reported upstream by us. Each file follows the same
two parts as the other cases: the problem analysis, then MemSage's report.

1 case.

[All results](../README.md)

| Application | Case | Problem | Upstream | What MemSage reported |
|---|---|---|---|---|
| DeepSpeed 0.19.9 (ZeRO-3); also 0.20.2 and master | [deepspeed-zero3-frozen-linear-input-kept](deepspeed-zero3-frozen-linear-input-kept.md) | DeepSpeed's ZeRO-3 linear saves its input for backward even when the weight is frozen and backward never uses it, so every frozen linear layer keeps its input until its backward: 6,476.3 MiB peak vs 4,620.3 MiB with the fix. | [deepspeedai/DeepSpeed#9233](https://github.com/deepspeedai/DeepSpeed/issues/9233), filed by us; fix [PR #9234](https://github.com/deepspeedai/DeepSpeed/pull/9234) open | `preflight --torch --steps 8` (bug only): 1,536.0 MiB of GELU outputs held across the backward peak after their last use by `LinearFunctionForZeroStage3`; `run --torch`: exact peaks, the GELU outputs a 1,536.0 MiB site on the bug only |
