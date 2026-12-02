"""
PyTorch integration tests for the pose estimation operator via TorchWrapper.
"""

import numpy as np
import pytest
import tensorflow as tf

import xplique
from xplique.attributions import IntegratedGradients, Occlusion


def test_torch_wrapper_pose_integration():
    """Verify TorchWrapper compatibility with a mock PyTorch pose module."""
    torch = pytest.importorskip("torch")
    from xplique.wrappers import TorchWrapper

    class MockTorchPoseModel(torch.nn.Module):
        def __init__(self, nb_keypoints=4):
            super().__init__()
            self.conv = torch.nn.Conv2d(1, 2, kernel_size=3, padding=1)
            self.fc = torch.nn.Linear(2 * 8 * 8, 5 + 3 * nb_keypoints)
            self.nb_keypoints = nb_keypoints

        def forward(self, x):
            feat = torch.relu(self.conv(x)).flatten(1)
            raw = torch.sigmoid(self.fc(feat))
            boxes = torch.stack(
                [
                    raw[:, 0] * 20.0,
                    raw[:, 1] * 20.0,
                    raw[:, 2] * 20.0 + 30.0,
                    raw[:, 3] * 20.0 + 30.0,
                ],
                dim=-1,
            )
            det_conf = 0.1 + 0.9 * raw[:, 4:5]
            kpts = raw[:, 5:].view(-1, self.nb_keypoints, 3)
            kpts_out = torch.cat([kpts[:, :, :2] * 50.0, 0.1 + 0.9 * kpts[:, :, 2:3]], dim=-1)
            return torch.cat([boxes, det_conf, kpts_out.flatten(1)], dim=-1).unsqueeze(1)

    torch.manual_seed(0)
    torch_model = MockTorchPoseModel(nb_keypoints=4).eval()
    x_nhwc = np.random.default_rng(0).random((1, 8, 8, 1)).astype(np.float32)

    previous_eager = tf.config.functions_run_eagerly()
    try:
        wrapped = TorchWrapper(torch_model, device="cpu", is_channel_first=True, requires_grad=True)
        targets = wrapped(x_nhwc)[:, 0, :]

        occ = Occlusion(
            wrapped, operator=xplique.Tasks.POSE_ESTIMATION, patch_size=4, patch_stride=4
        )
        ig = IntegratedGradients(wrapped, operator=xplique.Tasks.POSE_ESTIMATION_KEYPOINTS, steps=5)
        phi_occ = occ(x_nhwc, targets)
        phi_ig = ig(x_nhwc, targets)
    finally:
        tf.config.run_functions_eagerly(previous_eager)

    assert phi_occ.shape == (1, 8, 8, 1)
    assert phi_ig.shape == (1, 8, 8, 1)
    assert np.all(np.isfinite(phi_occ.numpy()))
    assert np.all(np.isfinite(phi_ig.numpy()))
