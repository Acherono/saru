---
name: Dataset Engineering
description: Rules for Zurich MAV, AU-AIR, frame loading, timestamps, ground truth, and dataset integrity.
applyTo: "scripts/dataset_loader.py"
---

# Dataset Loader Instructions

This module is responsible for discovering and normalizing dataset information.

Dataset-specific logic belongs here rather than in benchmark or metric modules.

## 1. Raw data is read-only

Never modify:

```text
raw images
ground truth
annotations
timestamps
original metadata
```

All derived information must be stored separately.

---

## 2. Consistent loader interface

ZurichMAVLoader and AUAIRLoader should expose as consistent an interface as the source datasets allow.

Higher-level modules should not need to know filename or directory peculiarities.

---

## 3. Frame identity

Every frame should have an unambiguous identity.

Prefer explicit:

- frame_id
- timestamp
- image_path
- ground_truth reference

Do not silently renumber frames if that destroys correspondence with ground truth.

---

## 4. Frame synchronization

Verify relationships:

- image ↔ frame_id
- image ↔ timestamp
- frame_id ↔ ground truth
- timestamp ↔ ground truth

Do not assume equal array positions imply correspondence.

---

## 5. Missing data

Distinguish between:

- file does not exist
- file exists but is unreadable
- ground truth missing
- timestamp missing
- annotation malformed

Give actionable errors.

Example:

```text
[DatasetLoader] Ground truth missing for frame 0234.
```

Do not silently substitute fake values.

---

## 6. Inspect command

Dataset inspection should report useful information such as:

- dataset
- sequence
- frame count
- image dimensions
- ground-truth availability
- timestamp availability
- missing files
- sample paths

Inspection must not mutate the dataset.

---

## 7. Deterministic ordering

Frame ordering must be deterministic.

Do not rely on arbitrary filesystem ordering.

Use the established dataset ordering convention.

---

## 8. Paths

Use Path objects.

Do not expose OS-specific path assumptions to the rest of the pipeline.

---

## 9. Validation

At loader boundaries validate:

- path exists
- image readable
- metadata parseable
- frame ID valid
- timestamp valid
- ground-truth shape valid

Fail clearly when data necessary for evaluation is invalid.

---

## 10. Dataset-specific code

Filename patterns, directory conventions, calibration parsing, and dataset-specific metadata belong in this module.

Do not duplicate the same dataset parsing logic in:

```text
inference.py
metrics.py
benchmark.py
main.py
```

---

## 11. No silent normalization

Never silently:

- change units
- flip axes
- invert poses
- resample timestamps
- drop frames

unless that behavior is explicitly part of the loader contract.

If normalization is required, make it explicit and documented.