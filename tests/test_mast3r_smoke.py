import os
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.skipif(
    os.environ.get("RUN_MAST3R_SMOKE") != "1",
    reason="Set RUN_MAST3R_SMOKE=1 to run local-checkpoint MASt3R inference.",
)
def test_mast3r_local_checkpoint_two_frame_smoke():
    workspace = Path(__file__).resolve().parents[1]
    mast3r_repo = workspace / "repos" / "mast3r"
    checkpoint = (
        workspace
        / "checkpoints"
        / "mast3r"
        / "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
    )
    if not checkpoint.is_file():
        pytest.fail(f"Local MASt3R checkpoint not found: {checkpoint}")
    sys.path.insert(0, str(mast3r_repo))

    from scripts.dataset_loader import ZurichMAVLoader
    from scripts.inference import MASt3RRunner

    samples = ZurichMAVLoader(workspace / "data" / "zurich_mav").get_sequence(
        max_frames=2
    )
    assert len(samples) == 2

    runner = MASt3RRunner(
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