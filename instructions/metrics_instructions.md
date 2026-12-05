---
name: Scientific Metrics
description: Rules for trajectory alignment, pose mathematics, ATE, RPE, and numerical evaluation.
applyTo: "scripts/metrics.py"
---

# Metrics and Geometry Instructions

This module contains scientific evaluation logic. Numerical correctness has priority over convenience.

## 1. Treat mathematical definitions as API contracts

Do not change the definition of:

- Sim(3)
- Umeyama alignment
- ATE
- RPE
- rotation error
- translation error
- scale handling

without explicitly verifying the intended benchmark protocol.

A mathematically valid alternative is not automatically equivalent to the project's required metric.

---

## 2. Pose convention must be explicit

Before changing pose code, establish:

```text
pose direction:
    camera → world
    or
    world → camera

coordinate system:
    dataset
    model
    camera
    visualization

rotation:
    matrix / quaternion / other

translation:
    meters / other units
```

Never infer a pose convention from variable names alone.

---

## 3. Homogeneous transformations

When using a 4×4 pose matrix:

```text
T = [ R  t ]
    [ 0  1 ]
```

verify that:

- R is 3×3
- t is 3×1
- bottom row is [0, 0, 0, 1]

If inversion is required, use mathematically correct rigid-transform inversion.

Do not transpose a transformation matrix as a substitute for inversion.

---

## 4. Sim(3) alignment

The project uses similarity alignment where required:

```text
p_aligned = s R p + t
```

with:

- s = scale
- R = rotation
- t = translation

Before alignment verify:

- same correspondence
- same frame ordering
- same number of matched poses
- finite values
- non-degenerate geometry

Do not accidentally reduce Sim(3) to SE(3).

---

## 5. Degenerate cases

Explicitly handle:

- 0 matched poses
- 1 matched pose
- insufficient geometry
- zero variance
- NaN / Inf
- duplicate points
- invalid rotation

Do not return artificial metric values.

Example:

```python
raise ValueError(
    "[Metrics] Sim(3) alignment is degenerate: "
    "insufficient valid correspondences."
)
```

---

## 6. Frame correspondence

Metrics are meaningful only when estimated and ground-truth poses refer to the same frames.

Never align:

```text
estimated frame 20
```

with:

```text
ground-truth frame 20
```

merely because their array indices match.

Use the established frame IDs or timestamps.

---

## 7. ATE

ATE must clearly operate on the intended aligned trajectories.

Document internally whether the calculation measures:

- absolute positional error
- rotation error
- translation-only error

Do not silently mix position and orientation metrics.

---

## 8. RPE

RPE requires an explicit temporal or frame delta.

Make the chosen convention visible.

Examples:

```text
delta = 1 frame
delta = N frames
timestamp-based delta
```

Do not change RPE semantics merely because a different definition is easier to implement.

---

## 9. Units

Preserve physical units.

If the trajectory uses meters:

- ATE → meters
- translation error → meters

Do not silently convert units.

Radians/degrees must also be explicit.

---

## 10. Synthetic validation

For every substantial change to alignment or metric mathematics, test with synthetic trajectories representing at least:

- translation
- rotation
- scale
- translation + rotation
- translation + rotation + scale

Known transformations should produce predictable results.

---

## 11. Numerical stability

Prefer numerically stable formulations.

Check:

```python
np.isfinite(...)
```

before and after critical calculations.

Avoid unnecessary explicit matrix inversions when a more stable operation exists.

---

## 12. Reproducibility

Do not introduce random sampling into evaluation unless required.

If sampling is necessary:

- use an explicit seed
- record the seed
- keep sampling deterministic across models