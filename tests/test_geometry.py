import numpy as np
import pytest

from drone3d.geometry import (
    SE3,
    Sim3,
    normalize_quaternion,
    project_points,
    quaternion_to_rotation_matrix,
    rotation_matrix_to_quaternion,
    se3_compose,
    se3_from_rotation_translation,
    se3_inverse,
    se3_transform_points,
    sim3_transform_points,
    umeyama_alignment,
    unproject_pixels_depth,
    validate_homogeneous_transform,
    validate_intrinsics,
)


def test_se3_identity_inverse_and_point_transform():
    transform = SE3.identity()
    np.testing.assert_array_equal(transform.matrix, np.eye(4))

    rotation = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    translation = np.array([1.0, 2.0, 3.0])
    transform = SE3.from_rotation_translation(rotation, translation)

    np.testing.assert_allclose(transform.inverse().matrix @ transform.matrix, np.eye(4), atol=1e-12)
    points = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    expected = (rotation @ points.T).T + translation
    np.testing.assert_allclose(transform.transform_points(points), expected, atol=1e-12)


def test_se3_composition():
    left = SE3.from_rotation_translation(np.eye(3), np.array([1.0, 0.0, 0.0]))
    right = SE3.from_rotation_translation(np.eye(3), np.array([0.0, 2.0, 0.0]))
    composed = left.compose(right)

    np.testing.assert_allclose(composed.translation, [1.0, 2.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(composed.matrix, se3_compose(left.matrix, right.matrix), atol=1e-12)


def test_se3_invalid_rotation_shape_and_nonfinite():
    with pytest.raises(ValueError, match="shape"):
        validate_homogeneous_transform(np.eye(3))
    with pytest.raises(ValueError, match="orthonormal"):
        SE3.from_rotation_translation(np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), np.zeros(3))
    with pytest.raises(ValueError, match="NaN|Inf"):
        se3_from_rotation_translation(np.eye(3), np.array([np.nan, 0.0, 0.0]))


def test_se3_det_minus_one_is_rejected():
    reflection = np.diag([-1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="determinant"):
        SE3.from_rotation_translation(reflection, np.zeros(3))


def test_sim3_identity_inverse_composition_and_point_transform():
    identity = Sim3.identity()
    np.testing.assert_allclose(identity.transform_points(np.array([[1.0, 2.0, 3.0]])), [[1.0, 2.0, 3.0]])

    transform = Sim3(2.0, np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), np.array([1.0, 2.0, 3.0]))
    points = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    transformed = transform.transform_points(points)

    np.testing.assert_allclose(transform.inverse().transform_points(transformed), points, atol=1e-12)

    left = Sim3(2.0, np.eye(3), np.array([1.0, 0.0, 0.0]))
    right = Sim3(3.0, np.eye(3), np.array([0.0, 1.0, 0.0]))
    composed = left.compose(right)
    assert composed.scale == 6.0
    np.testing.assert_allclose(composed.transform_points(points), left.transform_points(right.transform_points(points)), atol=1e-12)


def test_sim3_invalid_scale():
    with pytest.raises(ValueError, match="positive"):
        Sim3(0.0, np.eye(3), np.zeros(3))
    with pytest.raises(ValueError, match="finite"):
        Sim3(np.inf, np.eye(3), np.zeros(3))


def test_umeyama_exact_known_scale_and_translation():
    source = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ])
    scale = 2.98
    rotation = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    translation = np.array([10.0, -5.0, 2.0])
    target = scale * (source @ rotation.T) + translation

    result = umeyama_alignment(source, target, with_scale=True)

    assert result.scale == pytest.approx(scale, abs=1e-10)
    np.testing.assert_allclose(result.rotation, rotation, atol=1e-10)
    np.testing.assert_allclose(result.translation, translation, atol=1e-10)
    assert result.residual_rmse == pytest.approx(0.0, abs=1e-10)
    np.testing.assert_allclose(result.residual_errors, np.zeros(5), atol=1e-10)


def test_umeyama_noise_tolerance():
    source = np.random.default_rng(7).normal(size=(20, 3))
    scale = 1.7
    rotation = np.eye(3)
    translation = np.array([2.0, -1.0, 0.5])
    target = scale * (source @ rotation.T) + translation
    target += np.random.default_rng(11).normal(scale=0.002, size=target.shape)

    result = umeyama_alignment(source, target, with_scale=True)

    assert result.scale == pytest.approx(scale, abs=0.02)
    assert result.residual_rmse < 0.02


@pytest.mark.parametrize("magnitude", [1e-9, 1e-6, 1.0, 1e6, 1e9])
def test_umeyama_scale_invariant_rank(magnitude):
    rank_3_source = magnitude * np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    rank_3_result = umeyama_alignment(rank_3_source, rank_3_source.copy())
    assert rank_3_result.source_rank == 3

    rank_2_source = magnitude * np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ])
    rank_2_result = umeyama_alignment(rank_2_source, rank_2_source.copy())
    assert rank_2_result.source_rank == 2

    rank_1_source = magnitude * np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
    ])
    with pytest.raises(ValueError, match="rank 1"):
        umeyama_alignment(rank_1_source, rank_1_source.copy())


def test_umeyama_nearly_degenerate_full_rank_is_not_weakened():
    source = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 1e-12],
    ])
    result = umeyama_alignment(source, source.copy())
    assert result.source_rank == 3
    assert result.target_rank == 3
    assert result.reflection_ambiguous is False


def test_umeyama_highly_anisotropic_rank_3():
    source = np.array([
        [0.0, 0.0, 0.0],
        [1e6, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1e-3],
    ])
    result = umeyama_alignment(source, source.copy())
    assert result.source_rank == 3


def test_umeyama_rank_cases_and_reflection_diagnostics():
    rank_3_source = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    rank_3_target = rank_3_source.copy()
    result = umeyama_alignment(rank_3_source, rank_3_target)
    assert result.source_rank == 3
    assert result.target_rank == 3

    rank_2_source = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ])
    rank_2_target = rank_2_source.copy()
    planar = umeyama_alignment(rank_2_source, rank_2_target)
    assert planar.source_rank == 2
    assert planar.target_rank == 2
    assert planar.reflection_ambiguous is True

    rank_1_source = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=float)
    rank_1_target = np.array([[0, 0, 0], [1, 1, 0], [2, 2, 0]], dtype=float)
    with pytest.raises(ValueError, match="rank 1"):
        umeyama_alignment(rank_1_source, rank_1_target)

    rank_0_source = np.zeros((4, 3))
    with pytest.raises(ValueError, match="rank 0"):
        umeyama_alignment(rank_0_source, rank_0_source.copy())


def test_umeyama_full_rank_reflection_is_corrected_and_reported():
    source = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    reflection = np.diag([-1.0, 1.0, 1.0])
    target = 2.0 * (source @ reflection.T) + np.array([1.0, -2.0, 3.0])

    result = umeyama_alignment(source, target)

    assert np.isclose(np.linalg.det(result.rotation), 1.0, atol=1e-7)
    assert result.reflection_detected is True
    assert result.reflection_corrected is True


def test_umeyama_rejects_degenerate_and_invalid_inputs():
    with pytest.raises(ValueError, match="at least 3"):
        umeyama_alignment(np.zeros((2, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="Degenerate"):
        umeyama_alignment(np.zeros((4, 3)), np.zeros((4, 3)))
    with pytest.raises(ValueError, match="shape"):
        umeyama_alignment(np.ones((3, 2)), np.ones((3, 2)))
    with pytest.raises(ValueError, match="NaN|Inf"):
        umeyama_alignment(np.array([[0, 0, 0], [1, 0, 0], [np.nan, 1, 0]], dtype=float), np.ones((3, 3)))


def test_camera_projection_unprojection_round_trip():
    intrinsics = np.array([
        [500.0, 0.0, 320.0],
        [0.0, 500.0, 240.0],
        [0.0, 0.0, 1.0],
    ])
    pixels = np.array([[320.0, 240.0], [420.0, 340.0]])
    depth = np.array([1.0, 2.0])

    points = unproject_pixels_depth(pixels, depth, intrinsics)
    projected = project_points(points, intrinsics)

    np.testing.assert_allclose(projected, pixels, atol=1e-12)


def test_sim3_defensive_copies_and_mutation_behavior():
    rotation = np.eye(3)
    translation = np.array([1.0, 2.0, 3.0])
    transform = Sim3(2.0, rotation, translation)

    rotation[0, 0] = -1.0
    translation[0] = 99.0
    np.testing.assert_array_equal(transform.rotation, np.eye(3))
    np.testing.assert_array_equal(transform.translation, [1.0, 2.0, 3.0])

    with pytest.raises(ValueError):
        transform.rotation[0, 0] = -2.0
    with pytest.raises(ValueError):
        transform.translation[0] = 99.0


def test_camera_projection_rejects_invalid_inputs():
    intrinsics = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="positive"):
        project_points(np.array([[0.0, 0.0, 0.0]]), intrinsics)
    with pytest.raises(ValueError, match="positive"):
        unproject_pixels_depth(np.array([[320.0, 240.0]]), np.array([-1.0]), intrinsics)
    with pytest.raises(ValueError, match="shape"):
        validate_intrinsics(np.eye(4))
    with pytest.raises(ValueError, match="NaN|Inf"):
        validate_intrinsics(np.array([[np.inf, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]))
    with pytest.raises(ValueError, match="positive"):
        unproject_pixels_depth(np.array([[320.0, 240.0]]), np.array([0.0]), intrinsics)
    with pytest.raises(ValueError, match="NaN|Inf"):
        unproject_pixels_depth(np.array([[320.0, 240.0]]), np.array([np.nan]), intrinsics)


def test_quaternion_normalization_and_rotation_round_trip_xyzw():
    quaternion = normalize_quaternion(np.array([0.0, 0.0, 0.0, 2.0]), ordering="xyzw")
    np.testing.assert_allclose(quaternion, [0.0, 0.0, 0.0, 1.0], atol=1e-12)

    original = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    round_trip_quaternion = rotation_matrix_to_quaternion(original, ordering="xyzw")
    round_trip_rotation = quaternion_to_rotation_matrix(round_trip_quaternion, ordering="xyzw")

    np.testing.assert_allclose(round_trip_rotation, original, atol=1e-7)


def test_quaternion_explicit_wxyz_and_zero_rejection():
    wxyz = normalize_quaternion(np.array([2.0, 0.0, 0.0, 0.0]), ordering="wxyz")
    np.testing.assert_allclose(wxyz, [1.0, 0.0, 0.0, 0.0], atol=1e-12)

    with pytest.raises(ValueError, match="zero"):
        normalize_quaternion(np.zeros(4), ordering="xyzw")
    with pytest.raises(ValueError, match="NaN|Inf"):
        normalize_quaternion(np.array([np.nan, 0.0, 0.0, 1.0]), ordering="xyzw")
    with pytest.raises(ValueError, match="ordering"):
        normalize_quaternion(np.array([0.0, 0.0, 0.0, 1.0]), ordering="invalid")
