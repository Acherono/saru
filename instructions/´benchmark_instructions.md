---

name: Scientific Benchmarking
description: Rules for benchmark orchestration, fair model comparison, reproducibility, result provenance, and scientific reporting.
applyTo: "scripts/benchmark.py"
-------------------------------

# Scientific Benchmarking Instructions

This module orchestrates experiments across datasets, models, configurations, and evaluation protocols.

Benchmark correctness is more important than convenience or execution speed.

## 1. Benchmark as an experiment

Treat every benchmark run as a reproducible experiment.

A benchmark result must be traceable to:

```text
dataset
sequence
model
model checkpoint/version
configuration
frame selection
evaluation protocol
postprocessing
alignment
metrics
device
runtime environment
```

Do not produce results that cannot be traced back to their inputs and configuration.

---

## 2. Fair comparison

When comparing models, keep the evaluation conditions identical whenever the benchmark protocol allows it.

Keep consistent:

```text
dataset
sequence
frame IDs
timestamp matching
ground truth
alignment procedure
metric definition
postprocessing
evaluation window
```

A model-specific difference is allowed only when:

1. required by the model itself, or
2. explicitly defined by the benchmark protocol.

Record such differences.

---

## 3. Do not optimize for benchmark scores

Never change:

```text
frame selection
alignment
filtering
thresholds
metric definitions
ground-truth matching
```

simply because it improves a model's reported score.

The benchmark must measure the defined task rather than optimize for a favorable result.

---

## 4. Dataset × Model matrix

The benchmark should conceptually operate over:

```text
Dataset × Model × Configuration
```

For example:

```text
Zurich MAV × DUSt3R × config A
Zurich MAV × MASt3R × config A
Zurich MAV × VGGT-Omega × config A

AU-AIR × DUSt3R × config A
AU-AIR × MASt3R × config A
AU-AIR × VGGT-Omega × config A
```

Do not duplicate orchestration logic for individual models.

---

## 5. Failure isolation

A failure in one experiment should not automatically destroy valid results from unrelated experiments.

Example:

```text
Run 001 → SUCCESS
Run 002 → SUCCESS
Run 003 → FAILED
Run 004 → SUCCESS
```

Preserve successful results.

Record failed runs explicitly:

```text
status = "failed"
error_type = "..."
error_message = "..."
```

Never convert a failed run into:

```text
ATE = 0
RPE = 0
```

or another fabricated metric.

---

## 6. Result status

Every benchmark run should have an unambiguous state.

Recommended states:

```text
pending
running
success
failed
skipped
```

Do not infer success merely because a result file exists.

---

## 7. Result provenance

A result should identify its origin.

At minimum, where applicable:

```text
dataset
sequence
model
configuration
frame range
frame count
checkpoint
alignment
ATE
RPE
runtime
device
timestamp
output path
status
```

---

## 8. Result immutability

Do not silently overwrite previous experimental results.

Prefer unique run directories or deterministic experiment identifiers.

Example:

```text
results/
└── zurich_mav/
    └── vggt_omega/
        ├── run_001/
        └── run_002/
```

If the project already has a different result structure, preserve it.

---

## 9. Deterministic frame selection

Frame selection must be deterministic.

Do not use arbitrary filesystem ordering or uncontrolled random sampling.

Record exactly which frames were evaluated.

---

## 10. Partial data

If a dataset contains missing frames:

```text
do not silently shift all subsequent frame indices
```

Preserve frame identity and explicitly record skipped frames when appropriate.

---

## 11. Metric provenance

Never report:

```text
ATE
RPE
```

without knowing:

```text
which frames were evaluated
which alignment was applied
which filtering was applied
which correspondence method was used
```

A metric without provenance is not sufficient for scientific comparison.

---

## 12. Runtime measurement

If runtime or FPS is reported, measure it consistently.

Distinguish where possible:

```text
model loading time
preprocessing time
inference time
postprocessing time
evaluation time
total pipeline time
```

Never estimate runtime from intuition.

---

## 13. GPU / CPU comparison

Record the execution device.

Do not compare GPU runtime with CPU runtime as though they were identical experimental conditions.

Example:

```text
device = cuda:0
```

or:

```text
device = cpu
```

---

## 14. Benchmark configuration

All benchmark-affecting parameters must be explicit.

Examples:

```text
max_frames
start_frame
end_frame
image_resolution
batch_size
confidence_threshold
SOR parameters
alignment mode
RPE delta
device
seed
```

Avoid hidden defaults in benchmark logic.

---

## 15. Scientific summary

Benchmark reports should separate:

```text
observed measurements
```

from:

```text
interpretation
```

The benchmark module should primarily produce measurements and metadata.

Do not encode subjective rankings or conclusions into the benchmark engine.

---

## 16. Aggregate metrics

When aggregating across sequences or datasets:

Make the aggregation method explicit.

Distinguish:

```text
mean
median
weighted mean
per-sequence mean
global mean
```

Do not average metrics implicitly.

---

## 17. Missing metrics

A missing metric is not automatically zero.

Use the project's established representation for unavailable values, such as:

```text
NaN
null
missing
```

and preserve the reason.

---

## 18. Reproducibility

Where possible store:

```text
software version
Python version
PyTorch version
CUDA version
model checkpoint
configuration
seed
dataset version/path
```

The goal is that another run can reproduce the experiment from its metadata.

---

## 19. Expensive experiments

Do not launch a full benchmark immediately after changing benchmark logic.

Use:

```text
1 dataset
1 model
1–5 frames
```

first.

Then escalate to:

```text
single sequence
→ single-model benchmark
→ multi-model benchmark
→ full dataset matrix
```

---

## 20. Completion criteria

A benchmark is successful only if:

```text
all intended runs finished
required metrics were computed
results were written
failures were recorded
configuration is known
provenance is preserved
```

"Command exited without error" alone is not sufficient.
