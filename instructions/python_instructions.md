---
name: Python Engineering
description: Python coding standards for the 3D reconstruction benchmark pipeline.
applyTo: "**/*.py"
---

# Python Engineering Instructions

These rules apply to all Python source files.

The repository is a scientific Python pipeline. Prefer correctness, explicit contracts, and maintainability over cleverness or excessive abstraction.

## 1. Python compatibility

Target:

```text
Python 3.10+
```

Prefer:

```python
from __future__ import annotations
```

Use modern type syntax where compatible with Python 3.10:

```python
Path | None
list[str]
dict[str, np.ndarray]
```

Do not introduce syntax requiring Python &gt; 3.10 unless the repository already requires it.

---

## 2. Type hints

All public functions, methods, and important internal interfaces must have explicit type hints.

Prefer:

```python
def load_sequence(
    sequence_path: Path,
    max_frames: int | None = None,
) -&gt; list[Frame]:
    ...
```

Avoid untyped public APIs.

Do not use `Any` unless technically necessary.

For NumPy arrays, document expected shape and semantic meaning when they are not obvious.

---

## 3. Paths

Use `pathlib.Path` exclusively.

Correct:

```python
dataset_path = Path("data") / "zurich_mav"
output_path = output_dir / "trajectory.npz"
```

Do not use:

```python
os.path.join(...)
"data/" + name
```

Do not hard-code machine-specific absolute paths.

---

## 4. Imports

Keep imports deterministic and readable.

Preferred order:

```python
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from scripts.dataset_loader import Frame
```

Avoid circular imports.

Before introducing a new import, check whether the dependency is already available.

---

## 5. Functions

Functions should have one clearly defined responsibility.

Avoid functions that simultaneously:

```text
load data
run inference
calculate metrics
save results
print reports
```

Separate responsibilities when practical.

Do not create abstractions merely for abstraction's sake.

---

## 6. Validation at boundaries

Validate external inputs at module boundaries.

Examples:

```python
if not dataset_path.exists():
    raise FileNotFoundError(
        f"[DatasetLoader] Dataset path does not exist: {dataset_path}"
    )
```

Validate shapes before mathematical operations.

Do not silently coerce malformed data into an apparently valid representation.

---

## 7. NumPy

Treat array shapes as contracts.

Common project conventions:

```text
(N, 3)      point cloud
(N, 3)      RGB colors
(N,)        confidence
(T, 3)      trajectory positions
(T, 4, 4)   pose matrices
(3, 3)      rotation matrix
(3,)        translation vector
```

Do not reshape data merely to bypass shape errors.

Prefer explicit validation:

```python
if points.ndim != 2 or points.shape[1] != 3:
    raise ValueError(
        f"[ModuleName] Expected points with shape (N, 3), "
        f"got {points.shape}."
    )
```

---

## 8. Numerical validity

Before scientific calculations, check for:

```text
NaN
Inf
empty arrays
zero-length trajectories
invalid matrix dimensions
```

Use:

```python
np.isfinite(...)
```

where appropriate.

Do not turn invalid numerical results into zero values.

Bad:

```python
return 0.0
```

when the value could not be computed.

---

## 9. Exceptions

Never use:

```python
except Exception:
    pass
```

Do not swallow errors silently.

Catch only exceptions that can be handled meaningfully.

Example:

```python
try:
    result = load_result(path)
except FileNotFoundError as exc:
    raise FileNotFoundError(
        f"[Inference] Result file missing: {path}"
    ) from exc
```

Preserve the original exception using `from exc` when useful.

---

## 10. Logging and messages

Logs should identify the subsystem:

```text
[CLI]
[DatasetLoader]
[Inference]
[Postprocessing]
[Metrics]
[Benchmark]
[Visualization]
```

Do not print entire tensors, arrays, or point clouds.

For diagnostics, prefer:

```text
shape
dtype
count
min/max
finite count
```

---

## 11. Mutation

Avoid unnecessary in-place modification of shared objects.

Be especially careful with:

```text
NumPy arrays
Torch tensors
dataclasses
configuration objects
cached model outputs
```

If an operation changes the meaning or content of an object used elsewhere, prefer producing a new object.

---

## 12. Dependencies

Do not add a package for functionality already provided by the current stack.

Before adding a dependency:

1. inspect `requirements.txt`, `pyproject.toml`, or environment configuration
2. check existing packages
3. verify Python compatibility
4. verify PyTorch/CUDA compatibility

Do not perform unrelated dependency upgrades.

---

## 13. Coding style

Prefer code that is:

```text
explicit
readable
testable
deterministic
```

over:

```text
clever
compressed
implicit
highly abstract
```

Comments should explain **why**, not restate **what** the code does.

---

## 14. Scientific code

When implementing mathematical code:

* preserve units
* preserve coordinate conventions
* preserve array semantics
* make transformations explicit
* validate assumptions at boundaries

Never "fix" scientific behavior by changing formulas without first checking the intended definition.

---

## 15. Minimal change principle

When fixing a bug:

```text
find root cause
→ make smallest correct change
→ test
→ review diff
```

Do not refactor unrelated modules.

---

## 16. Verification honesty

Never state that a command, test, benchmark, or model run succeeded unless it was actually executed.

Distinguish:

```text
implemented
```

from:

```text
validated
```

and:

```text
benchmarked
```