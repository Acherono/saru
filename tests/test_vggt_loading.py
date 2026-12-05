import sys
import types
from pathlib import Path

import pytest
import torch

from scripts.inference import VGGTRunner


def compare_state_metadata(model_entries, checkpoint_entries):
    model_names = set(model_entries)
    checkpoint_names = set(checkpoint_entries)
    missing = sorted(model_names - checkpoint_names)
    unexpected = sorted(checkpoint_names - model_names)
    shape_mismatches = sorted(
        (name, model_entries[name][0], checkpoint_entries[name][0])
        for name in model_names & checkpoint_names
        if model_entries[name][0] != checkpoint_entries[name][0]
    )
    dtype_mismatches = sorted(
        (name, model_entries[name][1], checkpoint_entries[name][1])
        for name in model_names & checkpoint_names
        if model_entries[name][1] != checkpoint_entries[name][1]
    )
    return missing, unexpected, shape_mismatches, dtype_mismatches


class DummyVGGT:
    def __init__(self):
        self.loaded_state = None

    @classmethod
    def from_pretrained(cls, checkpoint, **kwargs):
        instance = cls()
        instance.from_pretrained_kwargs = kwargs
        instance.from_pretrained_checkpoint = checkpoint
        return instance

    def load_state_dict(self, state_dict, strict=True):
        self.loaded_state = state_dict
        self.load_strict = strict
        if state_dict == {"missing_key": torch.tensor([1.0])}:
            raise RuntimeError("missing and unexpected keys")


def test_vggt_metadata_comparison_exact_match():
    model_entries = {
        "aggregator.weight": ((1024, 1024), "float32"),
        "camera_head.pose": ((9,), "float32"),
    }
    checkpoint_entries = {
        "aggregator.weight": ((1024, 1024), "float32"),
        "camera_head.pose": ((9,), "float32"),
    }

    missing, unexpected, shape_mismatches, dtype_mismatches = compare_state_metadata(
        model_entries,
        checkpoint_entries,
    )

    assert missing == []
    assert unexpected == []
    assert shape_mismatches == []
    assert dtype_mismatches == []


def test_vggt_metadata_comparison_reports_missing_unexpected_and_mismatches():
    model_entries = {
        "expected.weight": ((16, 16), "float32"),
        "shape.weight": ((8, 8), "float32"),
        "dtype.weight": ((4,), "float32"),
    }
    checkpoint_entries = {
        "shape.weight": ((8, 4), "float32"),
        "dtype.weight": ((4,), "float16"),
        "unexpected.weight": ((1,), "float32"),
    }

    missing, unexpected, shape_mismatches, dtype_mismatches = compare_state_metadata(
        model_entries,
        checkpoint_entries,
    )

    assert missing == ["expected.weight"]
    assert unexpected == ["unexpected.weight"]
    assert shape_mismatches == [("shape.weight", (8, 8), (8, 4))]
    assert dtype_mismatches == [("dtype.weight", "float32", "float16")]


def test_vggt_local_directory_uses_from_pretrained_local_only(tmp_path):
    directory = tmp_path / "vggt-directory"
    directory.mkdir()

    model = VGGTRunner._load_vggt_model(
        object(),
        DummyVGGT,
        str(directory),
        force_local=True,
    )

    assert model.from_pretrained_checkpoint == str(directory)
    assert model.from_pretrained_kwargs == {"local_files_only": True}


def test_vggt_explicit_local_checkpoint_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="VGGT local checkpoint not found"):
        VGGTRunner._load_vggt_model(
            object(),
            DummyVGGT,
            str(tmp_path / "missing.pt"),
            force_local=True,
        )


def test_vggt_unsupported_local_format_raises(tmp_path):
    unsupported = tmp_path / "model.ckpt"
    unsupported.write_text("placeholder", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported checkpoint format"):
        VGGTRunner._load_vggt_model(
            object(),
            DummyVGGT,
            str(unsupported),
            force_local=True,
        )


def test_vggt_safetensors_loads_cpu_with_strict_state_dict(monkeypatch, tmp_path):
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.write_bytes(b"placeholder")

    safetensors_module = types.ModuleType("safetensors.torch")
    safetensors_module.load_file = lambda path, device=None: {
        "aggregator.weight": torch.tensor([1.0])
    }
    safetensors_package = types.ModuleType("safetensors")
    safetensors_package.torch = safetensors_module

    monkeypatch.setitem(sys.modules, "safetensors", safetensors_package)
    monkeypatch.setitem(sys.modules, "safetensors.torch", safetensors_module)

    model = VGGTRunner._load_vggt_model(
        object(),
        DummyVGGT,
        str(checkpoint),
        force_local=True,
    )

    assert model.loaded_state == {"aggregator.weight": torch.tensor([1.0])}
    assert model.load_strict is True


@pytest.mark.parametrize("suffix", [".pt", ".pth", ".bin"])
def test_vggt_pytorch_checkpoint_loads_nested_state_dict(monkeypatch, tmp_path, suffix):
    checkpoint = tmp_path / ("model" + suffix)
    checkpoint.write_bytes(b"placeholder")

    nested = {"model": {"aggregator.weight": torch.tensor([2.0])}}
    monkeypatch.setattr(torch, "load", lambda path, map_location=None, weights_only=None: nested)

    model = VGGTRunner._load_vggt_model(
        object(),
        DummyVGGT,
        str(checkpoint),
        force_local=True,
    )

    assert model.loaded_state == {"aggregator.weight": torch.tensor([2.0])}
    assert model.load_strict is True


def test_vggt_pytorch_weights_state_dict_variant(monkeypatch, tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"placeholder")

    nested = {"weights": {"camera.weight": torch.tensor([3.0])}}
    monkeypatch.setattr(torch, "load", lambda path, map_location=None, weights_only=None: nested)

    model = VGGTRunner._load_vggt_model(
        object(),
        DummyVGGT,
        str(checkpoint),
        force_local=True,
    )

    assert model.loaded_state == {"camera.weight": torch.tensor([3.0])}


def test_vggt_invalid_state_dict_propagates(monkeypatch, tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"placeholder")

    monkeypatch.setattr(
        torch,
        "load",
        lambda path, map_location=None, weights_only=None: {"missing_key": torch.tensor([1.0])},
    )

    with pytest.raises(RuntimeError, match="incompatible with VGGT"):
        VGGTRunner._load_vggt_model(
            object(),
            DummyVGGT,
            str(checkpoint),
            force_local=True,
        )


def test_vggt_huggingface_identifier_preserves_from_pretrained(monkeypatch):
    calls = {}

    class HuggingFaceDummy:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            calls["checkpoint"] = checkpoint
            calls["kwargs"] = kwargs
            return cls()

        def load_state_dict(self, state_dict, strict=True):
            return None

    model = VGGTRunner._load_vggt_model(
        object(),
        HuggingFaceDummy,
        "facebook/VGGT-1B",
        force_local=False,
    )

    assert isinstance(model, HuggingFaceDummy)
    assert calls == {"checkpoint": "facebook/VGGT-1B", "kwargs": {}}


def test_vggt_huggingface_identifier_never_used_for_explicit_local_missing(tmp_path):
    missing = tmp_path / "missing-local-directory"

    with pytest.raises(FileNotFoundError, match="VGGT local checkpoint not found"):
        VGGTRunner._load_vggt_model(
            object(),
            DummyVGGT,
            str(missing),
            force_local=True,
        )


def test_vggt_local_source_resolution_is_official_repository(monkeypatch):
    source = VGGTRunner._resolve_vggt_source()

    assert source == Path.cwd() / "repos" / "vggt"
    assert (source / "vggt" / "models" / "vggt.py").is_file()


def test_vggt_duplicate_source_cache_is_removed(monkeypatch, tmp_path):
    wrong_package = types.ModuleType("vggt")
    wrong_package.__file__ = str(tmp_path / "wrong-vggt" / "vggt" / "__init__.py")
    sys.modules["vggt"] = wrong_package
    sys.modules["vggt.models"] = types.ModuleType("vggt.models")

    source = VGGTRunner._resolve_vggt_source()

    assert source == Path.cwd() / "repos" / "vggt"
    assert "vggt" not in sys.modules
    assert "vggt.models" not in sys.modules
