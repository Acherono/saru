---
name: Model Inference
description: Rules for DUSt3R, MASt3R, VGGT-Omega adapters, GPU execution, model outputs, and inference reproducibility.
applyTo: "scripts/inference.py"
---

# Inference Instructions

This module is the boundary between external reconstruction models and the internal benchmark pipeline.

## 1. Adapter boundary

Keep model-specific behavior inside model adapters.

The benchmark must not depend on internal implementation details of:

- DUSt3R
- MASt3R
- VGGT-Omega

A model adapter should normalize its output into the project's common representation.

---

## 2. Model output contract

Before modifying an adapter, identify exactly what the model returns:

```text
poses
point clouds
confidence
colors
frame IDs
timestamps
metadata
```

Do not reinterpret tensors based solely on variable names.

---

## 3. Coordinate conventions

Verify model output conventions before conversion.

Explicitly document transformations such as:

```text
model coordinates
→ camera coordinates
→ world coordinates
```

Never insert unexplained axis flips or sign changes.

---

## 4. Device handling

At inference startup establish:

- model
- device
- dtype
- frame count
- image resolution
- batch size

Log the selected device.

If CUDA is available and the benchmark expects GPU execution, do not silently fall back to CPU.

---

## 5. Inference mode

Use inference-only PyTorch execution where supported:

```python
with torch.inference_mode():
    ...
```

Do not build unnecessary autograd graphs.

---

## 6. Memory

Large reconstruction models can consume significant GPU memory.

When handling OOM:

- reduce workload
- reduce batch size
- reduce frame count
- reduce resolution where permitted
- release unnecessary references

Do not change model semantics to hide memory problems.

---

## 7. Batching

Batching must not alter:

- frame order
- frame identity
- timestamps
- prediction correspondence

If the model has special batching requirements, keep those inside the adapter.

---

## 8. Determinism

When practical, control random seeds.

If the model remains nondeterministic, document that explicitly.

---

## 9. Inference failures

Differentiate:

- missing checkpoint
- dependency problem
- CUDA failure
- invalid input
- model API mismatch
- numerical output failure

Do not return an apparently valid empty prediction after an inference error.

---

## 10. Output normalization

Normalize model outputs only at the adapter boundary.

Higher layers should receive a stable representation.

If the model does not provide a required output, expose that limitation explicitly rather than fabricating one.

---

## 11. Performance

Measure before optimizing.

Do not introduce:

- multiprocessing
- parallel pipelines
- custom CUDA code
- caching
- complex batching

without evidence that the current implementation requires it.

---

## 12. Reproducibility

Where practical store:

- model
- checkpoint
- device
- dtype
- frame range
- resolution
- batch size
- seed

with inference results.