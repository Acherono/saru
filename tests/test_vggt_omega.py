from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import numpy as np
import pytest
import torch

from scripts.inference import VGGTOmegaRunner


def test_omega_resolver_returns_expected_local_source():
    source = VGGTOmegaRunner._resolve_omega_source()
    assert source == Path("repos/vggt-omega").resolve()


def test_omega_resolver_rejects_missing_source(monkeypatch, tmp_path):
    import scripts.inference as inference_module

    monkeypatch.setattr(inference_module, "__file__", str(tmp_path / "inference.py"))

    with pytest.raises(ImportError, match="source not found"):
        VGGTOmegaRunner._resolve_omega_source()


def test_omega_resolver_accepts_correct_local_nested_module(monkeypatch):
    omega_source = Path("repos/vggt-omega").resolve()
    nested = ModuleType("vggt_omega.models.vggt_omega")
    nested.__file__ = str(omega_source / "vggt_omega" / "models" / "vggt_omega.py")
    package = ModuleType("vggt_omega")
    package.__file__ = str(omega_source / "vggt_omega" / "__init__.py")

    monkeypatch.setitem(sys.modules, "vggt_omega", package)
    monkeypatch.setitem(sys.modules, "vggt_omega.models.vggt_omega", nested)

    assert VGGTOmegaRunner._resolve_omega_source() == omega_source


def test_omega_resolver_rejects_cached_conflicting_package(monkeypatch, tmp_path):
    conflicting = tmp_path / "vggt_omega" / "__init__.py"
    conflicting.parent.mkdir(parents=True)
    conflicting.write_text("# conflicting package", encoding="utf-8")

    conflicting_module = ModuleType("vggt_omega")
    conflicting_module.__file__ = str(conflicting)
    monkeypatch.setitem(sys.modules, "vggt_omega", conflicting_module)

    with pytest.raises(ImportError, match="Cached Omega module 'vggt_omega'.*outside"):
        VGGTOmegaRunner._resolve_omega_source()



def test_omega_resolver_rejects_cached_conflicting_nested_module(monkeypatch, tmp_path):
    conflicting = tmp_path / "vggt_omega" / "models" / "vggt_omega.py"
    conflicting.parent.mkdir(parents=True)
    conflicting.write_text("# conflicting module", encoding="utf-8")

    nested = ModuleType("vggt_omega.models.vggt_omega")
    nested.__file__ = str(conflicting)
    monkeypatch.setitem(sys.modules, "vggt_omega.models.vggt_omega", nested)

    with pytest.raises(ImportError, match="Cached Omega module 'vggt_omega.models.vggt_omega'.*outside"):
        VGGTOmegaRunner._resolve_omega_source()


def test_omega_resolver_accepts_namespace_package(monkeypatch):
    omega_source = Path("repos/vggt-omega").resolve()
    namespace_path = omega_source / "vggt_omega"
    namespace = ModuleType("vggt_omega")
    namespace.__file__ = None
    namespace.__path__ = [str(namespace_path)]
    namespace.__spec__ = SimpleNamespace(submodule_search_locations=[str(namespace_path)])

    monkeypatch.setitem(sys.modules, "vggt_omega", namespace)

    assert VGGTOmegaRunner._resolve_omega_source() == omega_source


def test_omega_resolver_ignores_unrelated_and_preserves_base_vggt(monkeypatch, tmp_path):
    unrelated = ModuleType("totally_unrelated_package")
    unrelated.__file__ = str(tmp_path / "totally_unrelated_package" / "__init__.py")
    base_vggt = ModuleType("vggt")
    base_vggt.__file__ = str(tmp_path / "vggt" / "__init__.py")

    monkeypatch.setitem(sys.modules, "totally_unrelated_package", unrelated)
    monkeypatch.setitem(sys.modules, "vggt", base_vggt)

    VGGTOmegaRunner._resolve_omega_source()

    assert sys.modules["totally_unrelated_package"] is unrelated
    assert sys.modules["vggt"] is base_vggt


def test_omega_official_source_class_resolves_without_instantiation():
    omega_source = Path("repos/vggt-omega").resolve()
    if str(omega_source) not in sys.path:
        sys.path.insert(0, str(omega_source))

    from vggt_omega.models import VGGTOmega

    assert VGGTOmega.__name__ == "VGGTOmega"


def test_omega_local_checkpoint_loading_is_strict_and_mocked(monkeypatch, tmp_path):
    checkpoint = tmp_path / "vggt_omega.pt"
    checkpoint.write_bytes(b"mock")

    calls = {}

    class DummyOmega:
        def __init__(
            self,
            patch_size=16,
            embed_dim=1024,
            enable_camera=True,
            enable_depth=True,
            enable_alignment=False,
            use_checkpoint=False,
            autocast=True,
        ):
            calls["constructor"] = {
                "patch_size": patch_size,
                "embed_dim": embed_dim,
                "enable_camera": enable_camera,
                "enable_depth": enable_depth,
                "enable_alignment": enable_alignment,
                "use_checkpoint": use_checkpoint,
                "autocast": autocast,
            }

        def load_state_dict(self, state_dict, strict=True):
            calls["loaded"] = state_dict
            calls["strict"] = strict

        def to(self, device):
            calls["device"] = device
            return self

        def eval(self):
            calls["eval"] = True
            return self

    omega_source = Path("repos/vggt-omega").resolve()
    omega_models = ModuleType("vggt_omega.models")
    omega_models.__file__ = str(omega_source / "vggt_omega" / "models" / "__init__.py")
    omega_models.VGGTOmega = DummyOmega
    omega_package = ModuleType("vggt_omega")
    omega_package.__file__ = str(omega_source / "vggt_omega" / "__init__.py")
    omega_package.models = omega_models

    monkeypatch.setitem(sys.modules, "vggt_omega", omega_package)
    monkeypatch.setitem(sys.modules, "vggt_omega.models", omega_models)
    monkeypatch.setattr(
        torch,
        "load",
        lambda path, map_location=None, weights_only=None: {
            "state_dict": {"dummy.weight": torch.tensor([1.0])}
        },
    )

    runner = VGGTOmegaRunner(
        device="cpu",
        local_checkpoint=str(checkpoint),
    )

    assert calls["constructor"] == {
        "patch_size": 16,
        "embed_dim": 1024,
        "enable_camera": True,
        "enable_depth": True,
        "enable_alignment": False,
        "use_checkpoint": False,
        "autocast": False,
    }
    assert calls["strict"] is True
    assert calls["loaded"] == {"dummy.weight": torch.tensor([1.0])}
    assert calls["device"] == "cpu"
    assert calls["eval"] is True


def test_omega_missing_local_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="VGGT-Omega local checkpoint not found"):
        VGGTOmegaRunner(
            device="cpu",
            local_checkpoint=str(tmp_path / "missing.pt"),
        )


def test_omega_frame_with_no_valid_depth_raises_and_names_frame():
    depth = torch.tensor([[[1.0, 1.0], [1.0, 1.0]], [[0.0, -1.0], [0.0, -1.0]]], dtype=torch.float32)
    confidence = torch.ones((2, 2, 2), dtype=torch.float32)
    intrinsics = torch.eye(3).reshape(1, 3, 3).repeat(2, 1, 1)
    extrinsics = torch.eye(4).reshape(1, 4, 4).repeat(2, 1, 1)[:, :3, :4]

    with pytest.raises(ValueError, match="Frame 8 has no valid positive depth"):
        VGGTOmegaRunner._unproject_depth_points(
            depth,
            confidence,
            intrinsics,
            extrinsics,
            frame_ids=[3, 8],
        )


def test_omega_multiple_valid_frame_counts_preserve_stable_frame_ids():
    depth = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 0.0], [6.0, 7.0]]], dtype=torch.float32)
    confidence = torch.ones((2, 2, 2), dtype=torch.float32)
    intrinsics = torch.eye(3).reshape(1, 3, 3).repeat(2, 1, 1)
    extrinsics = torch.eye(4).reshape(1, 4, 4).repeat(2, 1, 1)[:, :3, :4]

    points, point_confidence, point_frame_ids = VGGTOmegaRunner._unproject_depth_points(
        depth,
        confidence,
        intrinsics,
        extrinsics,
        frame_ids=[3, 8],
    )

    assert points.shape == (8 - 1, 3)
    assert point_confidence.shape == (8 - 1,)
    np.testing.assert_array_equal(point_frame_ids, np.array([3, 3, 3, 3, 8, 8, 8], dtype=np.int64))


@pytest.mark.parametrize("frame_ids", [[3], [3, 8, 13]])
def test_omega_rejects_too_few_or_too_many_frame_ids(frame_ids):
    depth = torch.ones((2, 2, 2), dtype=torch.float32)
    confidence = torch.ones((2, 2, 2), dtype=torch.float32)
    intrinsics = torch.eye(3).reshape(1, 3, 3).repeat(2, 1, 1)
    extrinsics = torch.eye(4).reshape(1, 4, 4).repeat(2, 1, 1)[:, :3, :4]

    expected = "Too few frame IDs" if len(frame_ids) < 2 else "Too many frame IDs"
    with pytest.raises(ValueError, match=expected):
        VGGTOmegaRunner._unproject_depth_points(
            depth,
            confidence,
            intrinsics,
            extrinsics,
            frame_ids=frame_ids,
        )


@pytest.mark.parametrize("frame_ids", [[3.0, 8.5], [True, False], ["3", "8"]])
def test_omega_rejects_invalid_frame_id_types(frame_ids):
    depth = torch.ones((2, 1, 1), dtype=torch.float32)
    confidence = torch.ones((2, 1, 1), dtype=torch.float32)
    intrinsics = torch.eye(3).reshape(1, 3, 3).repeat(2, 1, 1)
    extrinsics = torch.eye(4).reshape(1, 4, 4).repeat(2, 1, 1)[:, :3, :4]

    with pytest.raises(ValueError, match="frame_ids"):
        VGGTOmegaRunner._unproject_depth_points(
            depth,
            confidence,
            intrinsics,
            extrinsics,
            frame_ids=frame_ids,
        )


def test_omega_accepts_explicit_frame_ids_in_production_shape():
    depth = torch.ones((2, 1, 1), dtype=torch.float32)
    confidence = torch.ones((2, 1, 1), dtype=torch.float32)
    intrinsics = torch.eye(3).reshape(1, 3, 3).repeat(2, 1, 1)
    extrinsics = torch.eye(4).reshape(1, 4, 4).repeat(2, 1, 1)[:, :3, :4]

    _, _, point_frame_ids = VGGTOmegaRunner._unproject_depth_points(
        depth,
        confidence,
        intrinsics,
        extrinsics,
        frame_ids=np.asarray([3, 8], dtype=np.int64),
    )

    np.testing.assert_array_equal(point_frame_ids, np.asarray([3, 8], dtype=np.int64))


def test_omega_accepts_valid_integral_frame_ids():
    depth = torch.ones((2, 1, 1), dtype=torch.float32)
    confidence = torch.ones((2, 1, 1), dtype=torch.float32)
    intrinsics = torch.eye(3).reshape(1, 3, 3).repeat(2, 1, 1)
    extrinsics = torch.eye(4).reshape(1, 4, 4).repeat(2, 1, 1)[:, :3, :4]

    _, _, point_frame_ids = VGGTOmegaRunner._unproject_depth_points(
        depth,
        confidence,
        intrinsics,
        extrinsics,
        frame_ids=[3, 8],
    )

    np.testing.assert_array_equal(point_frame_ids, np.asarray([3, 8], dtype=np.int64))


def test_omega_none_frame_ids_remain_internal_frame_index_behavior():
    depth = torch.ones((2, 1, 1), dtype=torch.float32)
    confidence = torch.ones((2, 1, 1), dtype=torch.float32)
    intrinsics = torch.eye(3).reshape(1, 3, 3).repeat(2, 1, 1)
    extrinsics = torch.eye(4).reshape(1, 4, 4).repeat(2, 1, 1)[:, :3, :4]

    _, _, point_frame_ids = VGGTOmegaRunner._unproject_depth_points(
        depth,
        confidence,
        intrinsics,
        extrinsics,
        frame_ids=None,
    )

    np.testing.assert_array_equal(point_frame_ids, np.asarray([0, 1], dtype=np.int64))


def test_omega_empty_frame_ids_are_rejected():
    depth = torch.ones((2, 1, 1), dtype=torch.float32)
    confidence = torch.ones((2, 1, 1), dtype=torch.float32)
    intrinsics = torch.eye(3).reshape(1, 3, 3).repeat(2, 1, 1)
    extrinsics = torch.eye(4).reshape(1, 4, 4).repeat(2, 1, 1)[:, :3, :4]

    with pytest.raises(ValueError, match="Too few frame IDs"):
        VGGTOmegaRunner._unproject_depth_points(
            depth,
            confidence,
            intrinsics,
            extrinsics,
            frame_ids=[],
        )


def test_omega_missing_required_outputs_raise():
    runner = VGGTOmegaRunner.__new__(VGGTOmegaRunner)
    predictions = {"pose_enc": torch.zeros((1, 1, 9))}

    with pytest.raises(ValueError, match="Missing required prediction outputs"):
        runner._validate_prediction_spatial_contract(predictions, 1)


def test_omega_depth_spatial_mismatch_with_processed_images_raises():
    runner = VGGTOmegaRunner.__new__(VGGTOmegaRunner)
    predictions = {
        "pose_enc": torch.zeros((1, 1, 9)),
        "depth": torch.ones((1, 1, 3, 4, 1)),
        "depth_conf": torch.ones((1, 1, 3, 4)),
        "images": torch.zeros((1, 1, 3, 2, 2)),
    }

    with pytest.raises(ValueError, match="does not match processed images"):
        runner._validate_prediction_spatial_contract(predictions, 1)


def test_omega_pose_decoder_shape_world_to_camera_to_world_conversion():
    pose_enc = torch.zeros((1, 2, 9), dtype=torch.float32)

    def decoder(encoding, image_hw, build_intrinsics=True):
        frames = encoding.shape[1]
        extrinsics = torch.zeros((1, frames, 3, 4), dtype=torch.float32)
        extrinsics[:, :, :3, :3] = torch.eye(3, dtype=torch.float32)
        extrinsics[:, 0, :3, 3] = torch.tensor([1.0, 2.0, 3.0])
        extrinsics[:, 1, :3, 3] = torch.tensor([-1.0, -2.0, -3.0])
        intrinsics = torch.eye(3, dtype=torch.float32).reshape(1, 1, 3, 3).repeat(1, frames, 1, 1)
        return extrinsics, intrinsics

    extrinsics, intrinsics = VGGTOmegaRunner._decode_pose_output(
        pose_enc,
        decoder,
        (512, 512),
        2,
    )
    poses = __import__("scripts.inference", fromlist=["normalize_camera_poses"]).normalize_camera_poses(
        extrinsics,
        input_convention="world_to_camera",
    )

    assert extrinsics.shape == (2, 3, 4)
    assert intrinsics.shape == (2, 3, 3)
    assert poses.shape == (2, 4, 4)
    np.testing.assert_allclose(poses[0, :3, 3], [-1.0, -2.0, -3.0])
    np.testing.assert_allclose(poses[1, :3, 3], [1.0, 2.0, 3.0])


def test_omega_pose_decoder_missing_intrinsics_raises():
    pose_enc = torch.zeros((1, 1, 9), dtype=torch.float32)

    def decoder(encoding, image_hw, build_intrinsics=True):
        return torch.zeros((1, 1, 3, 4), dtype=torch.float32), None

    with pytest.raises(ValueError, match="did not return required intrinsics"):
        VGGTOmegaRunner._decode_pose_output(pose_enc, decoder, (512, 512), 1)


@pytest.mark.parametrize("bad_shape", [(1, 1, 8), (2, 1, 9)])
def test_omega_pose_decoder_rejects_invalid_shapes(bad_shape):
    pose_enc = torch.zeros(bad_shape, dtype=torch.float32)

    def decoder(encoding, image_hw, build_intrinsics=True):
        return torch.zeros((1, 1, 3, 4), dtype=torch.float32), torch.eye(3).reshape(1, 1, 3, 3)

    with pytest.raises((ValueError, TypeError)):
        VGGTOmegaRunner._decode_pose_output(pose_enc, decoder, (512, 512), 1)


def test_omega_depth_unprojection_filters_invalid_depth_and_builds_world_points():
    depth = torch.tensor([[[[1.0, 2.0], [0.0, -1.0]]]], dtype=torch.float32)
    confidence = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=torch.float32)
    intrinsics = torch.tensor([[[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]], dtype=torch.float32)
    intrinsics = intrinsics.reshape(1, 1, 3, 3)
    extrinsics = torch.tensor([[[[1.0, 0.0, 0.0, 1.0],
                                 [0.0, 1.0, 0.0, 0.0],
                                 [0.0, 0.0, 1.0, 0.0]]]], dtype=torch.float32)

    points, point_confidence, point_frame_ids = VGGTOmegaRunner._unproject_depth_points(
        depth,
        confidence,
        intrinsics,
        extrinsics,
    )

    np.testing.assert_allclose(points, np.array([[-1.0, 0.0, 1.0], [1.0, 0.0, 2.0]]), atol=1e-6)
    np.testing.assert_allclose(point_confidence, np.array([1.0, 2.0]))
    np.testing.assert_array_equal(point_frame_ids, np.array([0, 0], dtype=np.int64))


def test_omega_depth_unprojection_uses_world_rotation():
    depth = torch.ones((1, 2, 2), dtype=torch.float32)
    confidence = torch.ones((1, 2, 2), dtype=torch.float32)
    intrinsics = torch.tensor([[[1.0, 0.0, 0.0],
                                [0.0, 1.0, 0.0],
                                [0.0, 0.0, 1.0]]], dtype=torch.float32)
    extrinsics = torch.tensor([[[0.0, -1.0, 0.0, 1.0],
                                [1.0, 0.0, 0.0, 2.0],
                                [0.0, 0.0, 1.0, 3.0]]], dtype=torch.float32)

    points, point_confidence, point_frame_ids = VGGTOmegaRunner._unproject_depth_points(
        depth,
        confidence,
        intrinsics,
        extrinsics,
    )

    assert points.shape == (4, 3)
    assert point_confidence.shape == (4,)
    assert np.isfinite(points).all()
    np.testing.assert_array_equal(point_frame_ids, np.zeros(4, dtype=np.int64))


def test_omega_known_identity_and_translation_geometry():
    depth = torch.tensor([[[1.0, 1.0], [1.0, 1.0]]], dtype=torch.float32)
    confidence = torch.ones((1, 2, 2), dtype=torch.float32)
    intrinsics = torch.tensor([[[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]]], dtype=torch.float32)
    identity_world_to_camera = torch.tensor([[[1.0, 0.0, 0.0, 0.0],
                                               [0.0, 1.0, 0.0, 0.0],
                                               [0.0, 0.0, 1.0, 0.0]]], dtype=torch.float32)

    points, _, _ = VGGTOmegaRunner._unproject_depth_points(
        depth,
        confidence,
        intrinsics,
        identity_world_to_camera,
    )
    np.testing.assert_allclose(points, np.array([[-0.5, -0.5, 1.0], [0.5, -0.5, 1.0],
                                                  [-0.5, 0.5, 1.0], [0.5, 0.5, 1.0]]), atol=1e-6)

    translated_world_to_camera = identity_world_to_camera.clone()
    translated_world_to_camera[..., 0, 3] = 1.0
    translated_points, _, _ = VGGTOmegaRunner._unproject_depth_points(
        depth,
        confidence,
        intrinsics,
        translated_world_to_camera,
    )
    np.testing.assert_allclose(translated_points, points - np.array([1.0, 0.0, 0.0]), atol=1e-6)


def test_omega_known_rotated_and_combined_camera_geometry():
    depth = torch.ones((1, 1, 1), dtype=torch.float32)
    confidence = torch.ones((1, 1, 1), dtype=torch.float32)
    intrinsics = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]], dtype=torch.float32)

    rotation_world_to_camera = torch.tensor([[[0.0, -1.0, 0.0, 1.0],
                                               [1.0, 0.0, 0.0, 2.0],
                                               [0.0, 0.0, 1.0, 3.0]]], dtype=torch.float32)
    points, _, _ = VGGTOmegaRunner._unproject_depth_points(
        depth,
        confidence,
        intrinsics,
        rotation_world_to_camera,
    )

    np.testing.assert_allclose(points, np.array([[-2.0, 1.0, -2.0]]), atol=1e-6)


def test_omega_invalid_rotation_is_rejected():
    depth = torch.ones((1, 1, 1), dtype=torch.float32)
    confidence = torch.ones((1, 1, 1), dtype=torch.float32)
    intrinsics = torch.eye(3).reshape(1, 3, 3)
    extrinsics = torch.tensor([[[2.0, 0.0, 0.0, 0.0],
                                [0.0, 1.0, 0.0, 0.0],
                                [0.0, 0.0, 1.0, 0.0]]], dtype=torch.float32)

    with pytest.raises(ValueError, match="rotation is not orthonormal"):
        VGGTOmegaRunner._unproject_depth_points(depth, confidence, intrinsics, extrinsics)


def test_omega_nan_inf_depth_rejected():
    depth = torch.tensor([[[[np.nan, 1.0], [1.0, 1.0]]]], dtype=torch.float32)
    confidence = torch.ones((1, 1, 2, 2), dtype=torch.float32)
    intrinsics = torch.eye(3).reshape(1, 1, 3, 3)
    extrinsics = torch.eye(4).reshape(1, 1, 4, 4)[:, :, :3, :4]

    with pytest.raises(ValueError, match="NaN or Inf"):
        VGGTOmegaRunner._unproject_depth_points(depth, confidence, intrinsics, extrinsics)


@pytest.mark.parametrize("bad_depth", [-1.0, 0.0])
def test_omega_nonpositive_depth_rejected_or_filtered(bad_depth):
    depth = torch.full((1, 2, 2), bad_depth, dtype=torch.float32)
    confidence = torch.ones((1, 2, 2), dtype=torch.float32)
    intrinsics = torch.eye(3).reshape(1, 3, 3)
    extrinsics = torch.eye(4).reshape(1, 4, 4)[:, :3, :4]

    with pytest.raises(ValueError, match="has no valid positive depth points"):
        VGGTOmegaRunner._unproject_depth_points(depth, confidence, intrinsics, extrinsics)


def test_omega_run_mocks_preprocessing_and_preserves_result_contract(monkeypatch):
    runner = VGGTOmegaRunner.__new__(VGGTOmegaRunner)
    runner.device = "cpu"
    runner.checkpoint = "checkpoints/vggt-omega/vggt_omega_1b_512.pt"
    runner.image_resolution = 512
    runner.preprocessing_mode = "balanced"
    runner._time_block = lambda: 0.0
    runner._elapsed = lambda start: 0.1

    load_module = ModuleType("vggt_omega.utils.load_fn")
    load_module.load_and_preprocess_images = lambda paths, mode="balanced", image_resolution=512, patch_size=16: torch.zeros(
        (len(paths), 3, 2, 2), dtype=torch.float32
    )
    pose_module = ModuleType("vggt_omega.utils.pose_enc")

    def decoder(encoding, image_hw, build_intrinsics=True):
        frames = encoding.shape[1]
        extrinsics = torch.eye(4, dtype=torch.float32).reshape(1, 1, 4, 4).repeat(1, frames, 1, 1)
        extrinsics = extrinsics[:, :, :3, :4]
        intrinsics = torch.eye(3, dtype=torch.float32).reshape(1, 1, 3, 3).repeat(1, frames, 1, 1)
        return extrinsics, intrinsics

    pose_module.encoding_to_camera = decoder

    omega_utils = ModuleType("vggt_omega.utils")
    omega_utils.load_fn = load_module
    omega_utils.pose_enc = pose_module

    monkeypatch.setitem(sys.modules, "vggt_omega.utils", omega_utils)
    monkeypatch.setitem(sys.modules, "vggt_omega.utils.load_fn", load_module)
    monkeypatch.setitem(sys.modules, "vggt_omega.utils.pose_enc", pose_module)

    runner.model = lambda images: {
        "pose_enc": torch.zeros((1, images.shape[0], 9), dtype=torch.float32),
        "depth": torch.ones((1, images.shape[0], 2, 2, 1), dtype=torch.float32),
        "depth_conf": torch.ones((1, images.shape[0], 2, 2), dtype=torch.float32),
        "images": images,
    }

    samples = [
        SimpleNamespace(frame_id=3, image_path=Path("3.jpg")),
        SimpleNamespace(frame_id=1, image_path=Path("1.jpg")),
    ]

    result = runner.run(samples)

    assert result.frame_ids == [3, 1]
    assert result.camera_poses.shape == (2, 4, 4)
    assert len(result.frame_ids) == len(result.camera_poses)
    assert result.point_cloud.shape == (8, 3)
    assert result.confidence.shape == (8,)
    assert result.point_frame_ids.shape == (8,)
    np.testing.assert_array_equal(result.point_frame_ids, np.array([3] * 4 + [1] * 4, dtype=np.int64))
