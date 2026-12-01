# sentence-transformers: `SoftmaxLoss` classifier is never optimized

[← configuration](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | Configuration (a requested setting silently not applied) |
| Application | sentence-transformers 3.0.1 (last release without the fix), with transformers 4.44.2 |
| Upstream report | [huggingface/sentence-transformers#2872](https://github.com/huggingface/sentence-transformers/issues/2872) (closed 2024-08-30; confirmed as a bug by a maintainer) |
| Fix / control | [PR #2881](https://github.com/huggingface/sentence-transformers/pull/2881) (merge `0a32ec84`); first fixed release 3.1.0, used as the control |
| MemSage status | Reported |

### Summary

`SoftmaxLoss` owns a classifier (`nn.Linear(3·dim, num_labels)`) that maps a pair of sentence
embeddings to NLI labels. In 3.0.1, `SentenceTransformerTrainer` builds the optimizer groups from
the `SentenceTransformer` model, while the classifier lives on the loss module, so the classifier
is in no optimizer group. It receives a finite gradient on every step but keeps its random
initialization (change exactly 0 after 8 steps), while the encoder trains. No error or warning is
raised.

### Root cause

`SentenceTransformerTrainer` inherits `Trainer.create_optimizer`, which builds the groups from
`self.model`. The fix overrides `get_optimizer_cls_and_kwargs` so the groups come from the loss
module's `named_parameters()`, which include both the classifier and (through `loss.model`) the
encoder. Trigger, the normal documented training path:

```python
loss = losses.SoftmaxLoss(model, sentence_embedding_dimension=dim, num_labels=3)
trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=pairs, loss=loss)
trainer.train()   # 3.0.1: loss.classifier gets gradients but is in no AdamW group
```

### Reproduction

- A tiny local BERT `SentenceTransformer` (hidden 32, 2 layers, vocabulary 50, mean pooling),
  `SoftmaxLoss(dim=32, num_labels=3)`, 64 synthetic NLI rows, and the real
  `SentenceTransformerTrainer` for 8 steps (batch 8, lr 1e-3, constant schedule, seed 0, CPU, one
  thread, deterministic algorithms). The Trainer builds its default `adamw_torch` optimizer; the
  script never edits groups or `requires_grad`.
- Bug: 3.0.1 wheel. Control: 3.1.0 wheel. Both need transformers 4.43 to 4.45 (from 4.46 the Trainer
  passes `num_items_in_batch` to `compute_loss`, which neither release accepts).
- Environment: CPU only (Intel Core Ultra 9 285K), CPython 3.12.15, torch 2.9.1+cpu,
  transformers 4.44.2, tokenizers 0.19.1, accelerate 0.34.2, datasets 2.21.0, numpy 1.26.4.

### Measured impact

Without MemSage, 3 repeats per version, results identical within each version:

| Observation | Bug (3.0.1) | Control (3.1.0) |
|---|---|---|
| `classifier.weight` / `.bias` in an optimizer group | no | yes |
| optimizer member count | encoder (39) | encoder + 2 |
| classifier gradient present and finite at step 1 | yes | yes |
| classifier optimizer state | none | present |
| classifier max abs change after 8 steps | exactly 0 | > 0 |
| encoder max abs change | > 0 | > 0 |
| optimizer steps / real `AdamW.step()` calls | 8 / 8 | 8 / 8 |

The loss can fall in both versions because the encoder trains, so the loss curve does not reveal
the frozen classifier.

### Limitations

- One configuration: `SoftmaxLoss` with the Trainer's default optimizer. Other losses with their
  own parameters, and `SentenceTransformer.fit()`, were not exercised.
- A tiny synthetic model and 8 steps; transformers 4.44.2 with torch 2.9.1 is a combination the
  transformers release predates (it imported and trained without error here).
- One host, CPU only. Functional verification: no memory or overhead figures.

## Part 2: MemSage report

### Verdict

**Reported.** Under `memsage preflight --torch`, the optimizer-membership check (E11) warns on
sentence-transformers 3.0.1 that `classifier.weight` and `classifier.bias` received gradients but
were in no optimizer. This needs the workload to bind the loss module and the inner
`torch.optim.AdamW` to the MemSage session itself (see below).

### How it was run

`memsage preflight --torch` with a training-intent contract requiring exactly `classifier.weight`
and `classifier.bias` (relative to the `SoftmaxLoss` module) in one complete optimizer, then
`memsage report` and `memsage report --json`. The workload binds `trainer.loss` as the model and the
`torch.optim.AdamW` inside Accelerate's `AcceleratedOptimizer` as the optimizer, in
`on_train_begin`. The October 16 runs used the earlier command form (`preflight run --checks E11`).
CPU only.

| | |
|---|---|
| MemSage | 1.19.3, MemSage build `991cefd5` (2026-10-26); MemSage build `16704b9f` (2026-10-16) |
| Python | CPython 3.12.15 |
| PyTorch | 2.9.1+cpu |
| Libraries | sentence-transformers 3.0.1 (bug) and 3.1.0 (fixed), transformers 4.44.2, accelerate 0.34.2, datasets 2.21.0 |
| Hardware | CPU only, Intel Core Ultra 9 285K |

### memsage run report

Not run for this case.

### memsage preflight report

MemSage build `991cefd5`, 2026-10-26, `memsage preflight --training` (the earlier name of
`--torch`), one launch on 3.0.1. The text report (`memsage preflight report DIR`, exit 1) as recorded
in the case README; the GPU capture summary that followed it (`UNAVAILABLE`, no deep provider) was
not kept.

```text
preflight: WARN
  [warn] Trainable parameters missing from the optimizer
      2 parameters that should train were in no optimizer at any of the 8 checks MemSage made, from when the model and optimizer were bound (phase train) to the end of the run. An optimizer's step() only updates the parameters it holds.
        classifier.bias   [3]  float32
        classifier.weight   [3, 96]  float32
      Backward computed gradients for both (last at microstep 5), but no optimizer held them at any check.
      MemSage looked at optimizer membership at those checks only; it did not compare weight values.
      Checked over 5 steps (5 microsteps, 0.0 s).
      -> Create the optimizer after the trainable parameters are final (for PEFT: after load_adapter/set_adapter), or add these parameters to it.
```

The same launch's `memsage report --json`: the status of every check, then E11 with its two
missing entries (process and scope bookkeeping left out).

```json
{
  "verdict": "warn",
  "checks": [
    {"id": "sequence_truncation", "status": "pass", "coverage_state": "measured", "message": "[bound; stage=hf.tokenizer] 0/256 outputs at content limit 14 (max_length=16, explicit_argument); at most 0/256 comparable outputs were truncated. Token-loss magnitude not measured. No truncation observed in this sample at this boundary. WARN threshold: >1.00% of comparable occurrences."},
    {"id": "lora_targets", "status": "skip", "coverage_state": "inconclusive", "message": "LoRA targets were not checked; base weights not quantized (plain fp32, 86.8 KiB)."},
    {"id": "E11_OPTIMIZER_MEMBERSHIP", "status": "warn", "coverage_state": "measured", "message": "Optimizer membership gaps were observed on 2 retained parameter/rank entries."},
    {"id": "E9_UPDATE_ELIGIBILITY", "status": "skip", "coverage_state": "inconclusive", "message": "Update eligibility was not checked."},
    {"id": "sharding_redundancy", "status": "skip", "coverage_state": "not_checked", "message": "No sharding claim: the run is not sharded."},
    {"id": "phase_memory", "status": "pass", "coverage_state": "partial", "message": "Phase memory was measured; no comparable regression was established."},
    {"id": "cuda_oom", "status": "skip", "coverage_state": "inconclusive", "message": "B8 could not confirm its window: closed_before_exit Note: Torch 2.9.1+cpu is not among B8's tested versions (2.14.1+cu130)."},
    {"id": "cycle_held_memory", "status": "skip", "coverage_state": "unavailable", "message": "No garbage collection was measured, so GPU memory freed only by garbage collection was not checked."}
  ],
  "E11_OPTIMIZER_MEMBERSHIP": {
    "status": "warn",
    "coverage_state": "measured",
    "message": "Optimizer membership gaps were observed on 2 retained parameter/rank entries.",
    "remedy": "Create the optimizer after the trainable parameters are final (for PEFT: after load_adapter/set_adapter), or add these parameters to it.",
    "evidence": {
      "outcome": "missing",
      "missing": [
        {
          "adapters": [],
          "alias_count": 1,
          "aliases": ["classifier.bias"],
          "dtype": "torch.float32",
          "equivalent_update_declared": false,
          "gradient_arrival_observed": false,
          "last_gradient_microstep": null,
          "latest_gradient_arrival_observed": true,
          "latest_gradient_microstep": 5,
          "logical_bytes": 12,
          "microsteps": 0,
          "module": "classifier",
          "name": "classifier.bias",
          "numel": 3,
          "optimizer_group_count": 0,
          "optimizer_groups": [],
          "phase": "train",
          "rank": 0,
          "requires_grad": true,
          "role": "base",
          "sample_index": 1,
          "shape": [3]
        },
        {
          "adapters": [],
          "alias_count": 1,
          "aliases": ["classifier.weight"],
          "dtype": "torch.float32",
          "equivalent_update_declared": false,
          "gradient_arrival_observed": false,
          "last_gradient_microstep": null,
          "latest_gradient_arrival_observed": true,
          "latest_gradient_microstep": 5,
          "logical_bytes": 1152,
          "microsteps": 0,
          "module": "classifier",
          "name": "classifier.weight",
          "numel": 288,
          "optimizer_group_count": 0,
          "optimizer_groups": [],
          "phase": "train",
          "rank": 0,
          "requires_grad": true,
          "role": "base",
          "sample_index": 1,
          "shape": [3, 96]
        }
      ]
    }
  }
}
```

Key lines:

- `[warn] Trainable parameters missing from the optimizer`: E11, the only check that warns,
  coverage `measured`.
- `classifier.bias   [3]` and `classifier.weight   [3, 96]`: exactly the `SoftmaxLoss` classifier.
- `Backward computed gradients for both (last at microstep 5), but no optimizer held them at any
  check.`: the parameters train in backward but the optimizer never sees them, which points at how
  the optimizer groups were built.

### How MemSage points to the problem

The user sees that `classifier.weight` and `classifier.bias` got gradients at every step but no
optimizer ever held them. Since the classifier belongs to the loss, not to the model passed to the
Trainer, this points at how the Trainer builds its optimizer groups (from the model only). The fix
is sentence-transformers 3.1.0, which builds the groups from the loss module.
