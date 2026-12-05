---
name: Visualization
description: Rules for Viser-based 3D visualization of trajectories, camera poses, point clouds, and reconstruction results.
applyTo: "scripts/visualize.py"
---

# Visualization Instructions

Visualization is a diagnostic layer. It must never silently modify numerical results.

## 1. Read-only principle

Visualization must treat result files as read-only.

Never modify source:

```text
NPZ
JSON
CSV
trajectory data
point clouds
ground truth
```

---

## 2. Coordinate consistency

Visualization must use the same coordinate conventions as the numerical pipeline unless an explicit conversion is applied.

Do not add axis transformations merely because the scene "looks wrong".

Verify:

```text
axis direction
up axis
camera convention
units
pose direction
```

---

## 3. Trajectory visualization

When available, support visualization of:

```text
ground truth trajectory
estimated trajectory
camera poses
```

Do not confuse visualization alignment with scientific metric alignment.

If a trajectory is transformed only for display, make that explicit.

---

## 4. Point clouds

Preserve:

```text
point ↔ color
point ↔ confidence
```

relationships.

Never independently reorder these arrays.

---

## 5. Large scenes

Do not load extremely large point clouds into visualization without considering memory.

For display-only downsampling:

* make it deterministic
* preserve correspondence
* never overwrite the original cloud

---

## 6. Visualization server

Keep server startup separate from data processing where possible.

Visualization failures should not corrupt the benchmark results.

---

## 7. Debugging purpose

Use visualization to detect:

```text
wrong coordinate system
wrong pose direction
trajectory discontinuities
frame ordering problems
outlier clouds
incorrect alignment
```

If visualization contradicts numerical output, investigate the underlying representation rather than altering the renderer to force agreement.