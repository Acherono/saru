import os
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.skipif(
    os.environ.get("RUN_DUST3R_SMOKE") != "1",
    reason="Set RUN_DUST3R_SMOKE=1 to run local-checkpoint DUSt3R inference.",
)
def test_dust3r_local_checkpoint_two_frame_smoke():
    workspace = Path(__file__).resolve().parents[1]
    dust3r_repo = workspace / "repos" / "dust3r"
    checkpoint = (
        workspace
        / "checkpoints"
        / "dust3r"
        / "DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth"
    )
    if not checkpoint.is_file():
        pytest.fail(f"Local DUSt3R checkpoint not found: {checkpoint}")
    sys.path.insert(0, str(dust3r_repo))

    from scripts.dataset_loader import ZurichMAVLoader
    from scripts.inference import DUSt3RRunner

    samples = ZurichMAVLoader(workspace / "data" / "zurich_mav").get_sequence(
        max_frames=2
    )
    assert len(samples) == 2

    runner = DUSt3RRunner(
        device="cpu",
        model_name=str(checkpoint),
        n_iter=1,
    )
    result = runner.run(samples)

    assert result.frame_ids == [sample.frame_id for sample in samples]
    assert result.camera_poses is not None
    assert result.camera_poses.shape == (2, 4, 4)
    assert len(result.frame_ids) == len(result.camera_poses)
    assert np.all(np.isfinite(result.camera_poses))
    np.testing.assert_allclose(
        result.camera_poses[:, 3, :],
        np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)),
        atol=1e-6,
    )
    assert result.point_cloud is not None
    assert result.point_cloud.ndim == 2
    assert result.point_cloud.shape[1] == 3