---

name: Point Cloud Postprocessing
description: Rules for point-cloud filtering, Statistical Outlier Removal, synchronized attributes, and geometry preservation.
applyTo: "scripts/postprocessing.py"
------------------------------------

# Point Cloud Postprocessing Instructions

This module transforms reconstructed geometry before evaluation or visualization.

Postprocessing must preserve geometric correctness and correspondence between point attributes.

## 1. Input/output contract

Every postprocessing operation must have a clear:

```text
input representation
→ transformation
→ output representation
```

Document assumptions that affect geometry.

---

## 2. Synchronized arrays

The following data may be synchronized by point index:

```text
point_cloud
colors
confidence
normals
semantic labels
frame IDs
timestamps
```

If one point is removed, reordered, or selected, every synchronized array must receive the identical indexing operation.

Example:

```python
mask = confidence >= threshold

points = points[mask]
confidence = confidence[mask]

if colors is not None:
    colors = colors[mask]

if normals is not None:
    normals = normals[mask]
```

---

## 3. Validate correspondence

After filtering:

```python
assert points.shape[0] == confidence.shape[0]
```

and where applicable:

```python
assert points.shape[0] == colors.shape[0]
assert points.shape[0] == normals.shape[0]
```

Do not allow mismatched arrays to proceed downstream.

---

## 4. Never fabricate attributes

If the input does not contain:

```text
colors
confidence
normals
```

do not invent them solely to satisfy an interface.

Use:

```text
None
```

or the project's established representation.

---

## 5. Statistical Outlier Removal

For SOR, parameters must be explicit.

Examples:

```text
nb_neighbors
std_ratio
```

Do not hide experiment-affecting SOR parameters in arbitrary constants.

---

## 6. SOR logging

When SOR is applied, report:

```text
input point count
output point count
removed point count
parameters
```

Example:

```text
[Postprocessing] SOR:
input=125430
output=113892
removed=11538
neighbors=20
std_ratio=2.0
```

---

## 7. No destructive modification

Do not modify the original point cloud in-place if other pipeline stages may depend on it.

Prefer:

```text
raw point cloud
    ↓
derived filtered point cloud
```

rather than:

```text
raw point cloud
    ↓
overwrite raw data
```

---

## 8. Geometry preservation

Filtering may remove points, but must not unexpectedly alter surviving points.

An operation described as filtering must not additionally:

```text
translate
rotate
scale
change units
flip axes
```

unless explicitly part of the operation.

---

## 9. Coordinate systems

Do not perform axis conversions inside generic filtering functions.

Coordinate conversion belongs at a clearly defined boundary in the pipeline.

Filtering should normally operate in the coordinate system supplied to it.

---

## 10. NaN / Inf handling

Check for invalid points before geometric operations.

Do not let:

```text
NaN
Inf
```

propagate silently into nearest-neighbor or statistical calculations.

If invalid points are removed, apply the same mask to synchronized attributes and record what happened.

---

## 11. Empty results

Explicitly handle:

```text
0 input points
all points removed
too few points for SOR
```

Do not return a seemingly valid empty result without recording why.

---

## 12. Deterministic filtering

Use deterministic behavior whenever possible.

The same:

```text
input
+
parameters
```

should produce the same output.

If a stochastic method is required, control and record its seed.

---

## 13. Memory

Avoid unnecessary copies of large point clouds.

For large arrays:

```text
avoid repeated full-array duplication
```

but never sacrifice correctness merely to save memory.

---

## 14. Performance

Measure before optimizing.

Do not replace a clear implementation with custom GPU or parallel code without evidence that postprocessing is a bottleneck.

---

## 15. Provenance

Downstream benchmark results should be able to determine whether postprocessing was applied.

Record, where applicable:

```text
filter name
parameters
input count
output count
```

---

## 16. Scientific consistency

When comparing models, identical postprocessing parameters should be used unless the benchmark protocol explicitly specifies otherwise.

Never tune filtering parameters separately for each model solely to improve benchmark scores.
