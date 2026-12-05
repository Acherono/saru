---
name: Testing
description: Test strategy for the scientific 3D reconstruction and pose benchmark pipeline.
applyTo: "tests/**/*.py"
---

# Testing Instructions

Tests should protect scientific correctness, data integrity, and interfaces.

## 1. Test behavior, not implementation details

Prefer tests such as:

```text
given input
→ expected scientific/functional result
```

over tests that merely confirm internal implementation structure.

---

## 2. Test hierarchy

Use the cheapest meaningful test first:

```text
syntax/import
    ↓
unit test
    ↓
synthetic geometry test
    ↓
1–5 frame integration test
    ↓
single model test
    ↓
full benchmark
```

Never start with an expensive full-model run when a unit test can isolate the issue.

---

## 3. Metrics tests

Test:

```text
translation
rotation
scale
Sim(3)
ATE
RPE
degenerate cases
NaN/Inf handling
```

Use synthetic data with known transformations.

---

## 4. Dataset tests

Test:

```text
frame discovery
deterministic ordering
missing files
metadata parsing
timestamp/frame correspondence
ground-truth loading
```

Do not require the full real dataset for every unit test.

Use fixtures or small synthetic datasets where possible.

---

## 5. Data integrity tests

Explicitly verify synchronized arrays:

```python
assert len(points) == len(colors)
assert len(points) == len(confidence)
```

When filtering:

```python
assert filtered_points.shape[0] == filtered_colors.shape[0]
```

When evaluating trajectories:

```python
assert len(frame_ids) == len(poses)
```

---

## 6. Pose tests

Use known transforms.

Verify:

```text
identity
inverse
translation
rotation
scale where applicable
composition
```

Do not rely solely on visual inspection.

---

## 7. Numerical tolerance

Use appropriate tolerances for floating-point comparisons.

Prefer:

```python
np.testing.assert_allclose(...)
```

over exact equality for floating-point calculations.

Do not use extremely loose tolerances just to make tests pass.

---

## 8. Regression tests

Every bug that could recur should ideally gain a regression test.

Especially for:

```text
frame mismatch
wrong pose inversion
axis conversion
shape mismatch
NaN propagation
incorrect alignment
```

---

## 9. Integration tests

Integration tests should exercise the actual pipeline boundary.

Example:

```text
dataset loader
→ inference adapter
→ result normalization
→ metrics
```

Use the smallest realistic input.

---

## 10. Expensive model tests

Real model tests may require:

```text
GPU
model checkpoints
large datasets
```

Separate these from cheap unit tests when possible.

Do not make the entire test suite depend on a GPU.

---

## 11. Test honesty

Never mark a test as successful if it was skipped because an error occurred.

If a dependency or GPU is unavailable, report the reason clearly.

---

## 12. Test names

Test names should describe behavior.

Preferred:

```python
def test_sim3_alignment_recovers_known_scale():
    ...
```

instead of:

```python
def test_alignment():
    ...
```

---

## 13. Reproducibility

Tests using randomness must use controlled seeds unless randomness itself is the behavior being tested.