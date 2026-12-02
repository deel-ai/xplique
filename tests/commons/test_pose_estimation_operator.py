"""
Tests for the pose estimation operator and OKS utilities.
"""

from functools import partial

import numpy as np
import pytest
import tensorflow as tf

import xplique
from xplique.attributions import (
    HsicAttributionMethod,
    IntegratedGradients,
    Occlusion,
    Rise,
    Saliency,
    SmoothGrad,
    SobolAttributionMethod,
    SquareGrad,
    VarGrad,
)
from xplique.commons.operators import pose_estimation_operator
from xplique.metrics import Deletion, Insertion, MuFidelity
from xplique.utils_functions.pose_estimation import (
    COCO_SIGMAS,
    DEFAULT_AREA_SCALE,
    select_keypoints,
)


def _make_pose_row(box, det_conf, keypoints):
    """Build a single `(5 + 3 * K,)` pose row from box XYXY, det_conf, and `(K, 3)` keypoints."""
    row = list(box) + [det_conf]
    for x, y, c in keypoints:
        row.extend([x, y, c])
    return np.array(row, dtype=np.float32)


def _make_pose_model(input_shape=(8, 8, 1), max_nb_poses=3, nb_keypoints=4, seed=42):
    """Create a small deterministic differentiable Keras pose model."""
    tf.keras.utils.set_random_seed(seed)
    output_dim = 5 + 3 * nb_keypoints
    inp = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Conv2D(4, kernel_size=2, activation="relu")(inp)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(max_nb_poses * output_dim, activation="sigmoid")(x)
    x = tf.keras.layers.Reshape((max_nb_poses, output_dim))(x)

    def format_plausible_poses(raw):
        # Ensure x1 < x2 and y1 < y2 in [0, 100] with valid confidences in [0.1, 1.0].
        x_coords = tf.sort(raw[:, :, 0:2], axis=-1) * 100.0
        y_coords = tf.sort(raw[:, :, 2:4], axis=-1) * 100.0
        boxes = tf.stack(
            [
                x_coords[:, :, 0],
                y_coords[:, :, 0],
                x_coords[:, :, 1] + 5.0,
                y_coords[:, :, 1] + 5.0,
            ],
            axis=-1,
        )
        det_conf = 0.1 + 0.9 * raw[:, :, 4:5]
        kpts = tf.reshape(raw[:, :, 5:], (-1, max_nb_poses, nb_keypoints, 3))
        kpts_xy = kpts[:, :, :, :2] * 100.0
        kpts_conf = 0.1 + 0.9 * kpts[:, :, :, 2:3]
        kpts_flat = tf.reshape(
            tf.concat([kpts_xy, kpts_conf], axis=-1), (-1, max_nb_poses, 3 * nb_keypoints)
        )
        return tf.concat([boxes, det_conf, kpts_flat], axis=-1)

    out = tf.keras.layers.Lambda(format_plausible_poses)(x)
    return tf.keras.Model(inputs=inp, outputs=out)


def test_oks_analytical_oracle_coco_and_custom_sigmas():
    """Verify exact analytical OKS values for COCO-17 default sigmas and custom K."""
    # COCO 17 keypoints: displace only nose (index 0) and left_hip (index 11)
    ref_kpts = [(10.0 + i, 20.0 + i, 2.0) for i in range(17)]
    pred_kpts = list(ref_kpts)
    pred_kpts[0] = (10.0 + 3.0, 20.0 + 4.0, 1.0)  # d = 5.0
    pred_kpts[11] = (21.0 + 6.0, 31.0 + 8.0, 1.0)  # d = 10.0

    box = [0.0, 0.0, 100.0, 200.0]  # raw area = 20000
    ref = tf.constant([_make_pose_row(box, 1.0, ref_kpts)])
    pred = tf.constant([[_make_pose_row(box, 1.0, pred_kpts)]])
    inputs = tf.zeros((1, 4, 4, 1), dtype=tf.float32)

    # Default area_scale = 0.53
    area_coco = DEFAULT_AREA_SCALE * 100.0 * 200.0
    expected_terms = np.ones(17, dtype=np.float64)
    expected_terms[0] = np.exp(-(5.0**2) / (2.0 * (2.0 * COCO_SIGMAS[0]) ** 2 * area_coco))
    expected_terms[11] = np.exp(-(10.0**2) / (2.0 * (2.0 * COCO_SIGMAS[11]) ** 2 * area_coco))
    expected_coco = float(np.mean(expected_terms))

    score_coco = pose_estimation_operator(
        lambda _: pred,
        inputs,
        ref,
        include_detection_probability=False,
        include_keypoint_confidence=False,
    )
    np.testing.assert_allclose(score_coco.numpy(), [expected_coco], rtol=1e-5, atol=1e-6)

    # Raw bbox area (area_scale = 1.0)
    area_raw = 100.0 * 200.0
    expected_raw_terms = np.ones(17, dtype=np.float64)
    expected_raw_terms[0] = np.exp(-(5.0**2) / (2.0 * (2.0 * COCO_SIGMAS[0]) ** 2 * area_raw))
    expected_raw_terms[11] = np.exp(-(10.0**2) / (2.0 * (2.0 * COCO_SIGMAS[11]) ** 2 * area_raw))
    expected_raw = float(np.mean(expected_raw_terms))

    score_raw = pose_estimation_operator(
        lambda _: pred,
        inputs,
        ref,
        area_scale=1.0,
        include_detection_probability=False,
        include_keypoint_confidence=False,
    )
    np.testing.assert_allclose(score_raw.numpy(), [expected_raw], rtol=1e-5, atol=1e-6)

    # Custom K = 4 with explicit sigmas and default uniform 1/K
    ref_4 = tf.constant(
        [
            _make_pose_row(
                [0.0, 0.0, 20.0, 50.0], 1.0, [(5, 5, 1), (10, 10, 1), (15, 25, 1), (5, 40, 1)]
            )
        ]
    )
    pred_4 = tf.constant(
        [
            [
                _make_pose_row(
                    [0.0, 0.0, 20.0, 50.0], 1.0, [(8, 9, 1), (10, 10, 1), (15, 25, 1), (5, 40, 1)]
                )
            ]
        ]
    )
    custom_sigmas = [0.05, 0.1, 0.1, 0.1]
    area_4 = DEFAULT_AREA_SCALE * 1000.0
    expected_custom = float((np.exp(-(25.0) / (2.0 * (2.0 * 0.05) ** 2 * area_4)) + 3.0) / 4.0)
    score_custom = pose_estimation_operator(
        lambda _: pred_4,
        inputs,
        ref_4,
        sigmas=custom_sigmas,
        include_detection_probability=False,
        include_keypoint_confidence=False,
    )
    np.testing.assert_allclose(score_custom.numpy(), [expected_custom], rtol=1e-5, atol=1e-6)

    expected_uniform = float((np.exp(-(25.0) / (2.0 * (2.0 * 0.25) ** 2 * area_4)) + 3.0) / 4.0)
    score_uniform = pose_estimation_operator(
        lambda _: pred_4,
        inputs,
        ref_4,
        sigmas=None,
        include_detection_probability=False,
        include_keypoint_confidence=False,
    )
    np.testing.assert_allclose(score_uniform.numpy(), [expected_uniform], rtol=1e-5, atol=1e-6)


def test_oks_scale_invariance():
    """Uniformly scaling boxes and keypoint coordinates leaves OKS invariant (pixel vs [0, 1])."""
    box = np.array([10.0, 20.0, 110.0, 220.0], dtype=np.float32)
    ref_xy = np.array([[20.0, 40.0], [50.0, 80.0], [80.0, 160.0], [100.0, 200.0]], dtype=np.float32)
    pred_xy = ref_xy + np.array(
        [[3.0, -4.0], [-2.0, 5.0], [1.0, 1.0], [-6.0, 2.0]], dtype=np.float32
    )
    vis = np.ones((4, 1), dtype=np.float32)

    inputs = tf.zeros((1, 4, 4, 1), dtype=tf.float32)
    scores = []
    for scale in (0.005, 1.0, 25.0):
        ref = tf.constant([_make_pose_row(box * scale, 1.0, np.hstack([ref_xy * scale, vis]))])
        pred = tf.constant([[_make_pose_row(box * scale, 1.0, np.hstack([pred_xy * scale, vis]))]])
        score = pose_estimation_operator(
            lambda _, p=pred: p,
            inputs,
            ref,
            include_detection_probability=False,
            include_keypoint_confidence=False,
        )
        scores.append(float(score.numpy()[0]))

    np.testing.assert_allclose(scores[0], scores[1], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(scores[1], scores[2], rtol=1e-5, atol=1e-6)


def test_visibility_masking_and_select_keypoints():
    """Invisible keypoints have zero effect; `select_keypoints` isolates single/group keypoints."""
    box = [0.0, 0.0, 100.0, 100.0]
    ref_kpts = [(10.0, 10.0, 1.0), (50.0, 50.0, 1.0), (80.0, 80.0, 1.0), (90.0, 20.0, 0.0)]
    pred_kpts_a = [(10.0, 10.0, 0.8), (60.0, 50.0, 0.9), (80.0, 80.0, 0.7), (90.0, 20.0, 0.9)]
    # Perturb keypoint 3 drastically (it has v=0 in ref)
    pred_kpts_b = [(10.0, 10.0, 0.8), (60.0, 50.0, 0.9), (80.0, 80.0, 0.7), (999.0, -999.0, 0.0)]

    ref = tf.constant([_make_pose_row(box, 1.0, ref_kpts)])
    pred_a = tf.constant([[_make_pose_row(box, 0.9, pred_kpts_a)]])
    pred_b = tf.constant([[_make_pose_row(box, 0.9, pred_kpts_b)]])
    inputs = tf.zeros((1, 4, 4, 1), dtype=tf.float32)

    score_a = pose_estimation_operator(lambda _: pred_a, inputs, ref)
    score_b = pose_estimation_operator(lambda _: pred_b, inputs, ref)
    np.testing.assert_allclose(score_a.numpy(), score_b.numpy(), rtol=1e-6, atol=1e-6)

    # Single-keypoint selection: select only keypoint 1 (displaced by dx=10, conf=0.9)
    single_target = select_keypoints(ref, 1)
    assert single_target.shape == ref.shape
    # Box and det_conf are preserved for scale normalization
    np.testing.assert_allclose(single_target.numpy()[0, :5], ref.numpy()[0, :5])
    # Only keypoint 1 keeps non-zero visibility
    np.testing.assert_allclose(single_target.numpy()[0, 5 + 2 :: 3], [0.0, 1.0, 0.0, 0.0])

    area = DEFAULT_AREA_SCALE * 100.0 * 100.0
    sigma = 1.0 / 4.0
    expected_single = 0.9 * 0.9 * np.exp(-(10.0**2) / (2.0 * (2.0 * sigma) ** 2 * area))
    score_single = pose_estimation_operator(lambda _: pred_a, inputs, single_target)
    np.testing.assert_allclose(score_single.numpy(), [expected_single], rtol=1e-5, atol=1e-6)

    # Limb-group selection: keypoints [0, 2] are exact matches with confidences 0.8 and 0.7
    group_target = select_keypoints(ref, [0, 2])
    expected_group = 0.9 * (0.8 * 1.0 + 0.7 * 1.0) / 2.0
    score_group = pose_estimation_operator(lambda _: pred_a, inputs, group_target)
    np.testing.assert_allclose(score_group.numpy(), [expected_group], rtol=1e-5, atol=1e-6)

    # All-zero padded rows stay all-zero under select_keypoints
    padded_ref = tf.stack([ref[0], tf.zeros_like(ref[0])], axis=0)[tf.newaxis, ...]
    masked_padded = select_keypoints(padded_ref, [0, 2])
    np.testing.assert_allclose(masked_padded.numpy()[0, 1], 0.0)

    # Rank-1 target input is supported and preserves shape
    single_rank1 = select_keypoints(ref[0], 1)
    assert single_rank1.shape == ref[0].shape
    np.testing.assert_allclose(single_rank1.numpy()[5 + 2 :: 3], [0.0, 1.0, 0.0, 0.0])

    # Non-zero visibility_threshold filters reference keypoints with v_k <= threshold
    ref_thresh = tf.constant(
        [
            _make_pose_row(
                box,
                1.0,
                [(10.0, 10.0, 0.9), (50.0, 50.0, 0.4), (80.0, 80.0, 0.9), (90.0, 20.0, 0.0)],
            )
        ]
    )
    score_thresh = pose_estimation_operator(
        lambda _: pred_a, inputs, ref_thresh, visibility_threshold=0.5
    )
    np.testing.assert_allclose(score_thresh.numpy(), [expected_group], rtol=1e-5, atol=1e-6)

    # Validation errors on select_keypoints
    with pytest.raises(ValueError):
        select_keypoints(ref, [])
    with pytest.raises(ValueError):
        select_keypoints(ref, 4)
    with pytest.raises(ValueError):
        select_keypoints(ref, -1)
    with pytest.raises(ValueError):
        select_keypoints(tf.zeros((1, 1, 1, 17)), [0])


def test_multi_person_matching_and_variants():
    """Verify multi-person best-match, multi-reference averaging, and operator flag ablations."""
    box_a = [0.0, 0.0, 100.0, 100.0]
    box_b = [200.0, 200.0, 300.0, 300.0]
    kpts_a = [(10.0, 10.0, 1.0), (90.0, 90.0, 1.0)]
    kpts_b = [(210.0, 210.0, 1.0), (290.0, 290.0, 1.0)]

    ref_a = _make_pose_row(box_a, 1.0, kpts_a)
    ref_b = _make_pose_row(box_b, 1.0, kpts_b)
    # Predicted person A: exact keypoints, det_conf=0.8, kpt_confs=[0.5, 0.9], shifted box (IoU < 1)
    pred_a = _make_pose_row([50.0, 0.0, 150.0, 100.0], 0.8, [(10.0, 10.0, 0.5), (90.0, 90.0, 0.9)])
    # Predicted person B: exact keypoints, det_conf=0.6, kpt_confs=[0.4, 0.6], exact box
    pred_b = _make_pose_row(box_b, 0.6, [(210.0, 210.0, 0.4), (290.0, 290.0, 0.6)])

    preds = tf.constant([[pred_a, pred_b]])
    inputs = tf.zeros((1, 4, 4, 1), dtype=tf.float32)

    # Exact values for ref_a matched to pred_a:
    # OKS = 1.0, mean kpt_conf = 0.7, det_conf = 0.8, box_iou = 5000 / 15000 = 1/3
    ref_single = tf.constant([ref_a])
    full_score = xplique.Tasks.POSE_ESTIMATION(lambda _: preds, inputs, ref_single)
    kpts_only = xplique.Tasks.POSE_ESTIMATION_KEYPOINTS(lambda _: preds, inputs, ref_single)
    kpts_proba = xplique.Tasks.POSE_ESTIMATION_KEYPOINTS_PROBA(lambda _: preds, inputs, ref_single)
    with_box = pose_estimation_operator(lambda _: preds, inputs, ref_single, include_box_iou=True)

    np.testing.assert_allclose(kpts_only.numpy(), [1.0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(kpts_proba.numpy(), [0.7], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(full_score.numpy(), [0.8 * 0.7], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(with_box.numpy(), [0.8 * 0.7 * (1.0 / 3.0)], rtol=1e-4, atol=1e-5)

    # Multi-reference averaging: mean of ref_a (0.8 * 0.7 = 0.56) and ref_b (0.6 * 0.5 = 0.30)
    ref_both = tf.constant([[ref_a, ref_b]])
    both_score = xplique.Tasks.POSE_ESTIMATION(lambda _: preds, inputs, ref_both)
    np.testing.assert_allclose(both_score.numpy(), [0.5 * (0.56 + 0.30)], rtol=1e-5, atol=1e-6)

    # Inactive reference poses (no keypoints above visibility_threshold) are dropped rather
    # than diluting the average over active reference poses.
    ref_b_low_vis = _make_pose_row(box_b, 1.0, [(210.0, 210.0, 0.2), (290.0, 290.0, 0.2)])
    ref_mixed_vis = tf.constant([[ref_a, ref_b_low_vis]])
    mixed_score = pose_estimation_operator(
        lambda _: preds,
        inputs,
        ref_mixed_vis,
        visibility_threshold=0.5,
    )
    np.testing.assert_allclose(mixed_score.numpy(), [0.56], rtol=1e-5, atol=1e-6)

    # Custom keypoint similarity callable (e.g., PCK with threshold 15px) on displaced predictions
    # where PCK (1 of 2 keypoints within 15px -> 0.5) disagrees with default OKS.
    pred_displaced = tf.constant(
        [
            [
                _make_pose_row(
                    box_a, 1.0, [(20.0, 10.0, 1.0), (110.0, 90.0, 1.0)]
                )  # d = [10px, 20px]
            ]
        ]
    )

    def pck_similarity(ref_xy, pred_xy, _ref_area, _sigmas):
        dist = tf.sqrt(
            tf.reduce_sum(
                tf.square(tf.expand_dims(ref_xy, 1) - tf.expand_dims(pred_xy, 0)), axis=-1
            )
            + 1e-12
        )
        return tf.cast(dist <= 15.0, tf.float32)

    pck_score = pose_estimation_operator(
        lambda _: pred_displaced,
        inputs,
        ref_single,
        keypoint_similarity_fn=pck_similarity,
        include_detection_probability=False,
        include_keypoint_confidence=False,
    )
    oks_displaced = pose_estimation_operator(
        lambda _: pred_displaced,
        inputs,
        ref_single,
        include_detection_probability=False,
        include_keypoint_confidence=False,
    )
    np.testing.assert_allclose(pck_score.numpy(), [0.5], rtol=1e-6, atol=1e-6)
    assert not np.isclose(pck_score.numpy()[0], oks_displaced.numpy()[0], atol=1e-2)


def test_gradient_properties_and_ig_completeness():
    """Check zero peak gradient of pure OKS, exact off-peak gradient, and IG completeness."""
    box = tf.constant([0.0, 0.0, 100.0, 100.0], dtype=tf.float32)
    ref_row = tf.constant(
        [_make_pose_row([0.0, 0.0, 100.0, 100.0], 1.0, [(20.0, 30.0, 1.0), (80.0, 70.0, 1.0)])]
    )

    # Model maps a 3D input [dx, dy, conf_delta] to shifted keypoint 0 and shifted det_conf.
    def toy_model(x):
        dx = x[:, 0:1]
        dy = x[:, 1:2]
        dc = x[:, 2:3]
        batch = tf.shape(x)[0]
        boxes = tf.tile(box[tf.newaxis, :], (batch, 1))
        det_conf = 0.8 + dc
        k0_x = 20.0 + dx
        k0_y = 30.0 + dy
        k0_c = tf.ones_like(dx) * 0.9
        k1_x = tf.ones_like(dx) * 80.0
        k1_y = tf.ones_like(dx) * 70.0
        k1_c = tf.ones_like(dx) * 0.9
        pose = tf.concat([boxes, det_conf, k0_x, k0_y, k0_c, k1_x, k1_y, k1_c], axis=-1)
        return tf.expand_dims(pose, axis=1)

    # 1. At dx=0, dy=0: pure OKS gradient is identically zero
    x_peak = tf.constant([[0.0, 0.0, 0.0]], dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(x_peak)
        s_peak = xplique.Tasks.POSE_ESTIMATION_KEYPOINTS(toy_model, x_peak, ref_row)
    grad_peak = tape.gradient(s_peak, x_peak).numpy()[0]
    np.testing.assert_allclose(grad_peak, [0.0, 0.0, 0.0], atol=1e-7)

    # 2. At dx=0, dy=0 with full operator: confidence gradient is non-zero (0.9)
    with tf.GradientTape() as tape:
        tape.watch(x_peak)
        s_full = xplique.Tasks.POSE_ESTIMATION(toy_model, x_peak, ref_row)
    grad_full = tape.gradient(s_full, x_peak).numpy()[0]
    np.testing.assert_allclose(grad_full, [0.0, 0.0, 0.9], rtol=1e-5, atol=1e-6)

    # 3. Off-peak (dx=6, dy=-8): pure OKS gradient matches analytical derivative
    x_off = tf.constant([[6.0, -8.0, 0.0]], dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(x_off)
        s_off = xplique.Tasks.POSE_ESTIMATION_KEYPOINTS(toy_model, x_off, ref_row)
    grad_off = tape.gradient(s_off, x_off).numpy()[0]

    area = DEFAULT_AREA_SCALE * 100.0 * 100.0
    sigma = 0.5  # default 1 / K for K = 2
    denom = 2.0 * (2.0 * sigma) ** 2 * area
    oks_0 = np.exp(-(6.0**2 + (-8.0) ** 2) / denom)
    # d/dx [0.5 * exp(-(dx^2 + dy^2)/denom)] = -dx / denom * oks_0
    expected_gx = -(6.0 / denom) * oks_0
    expected_gy = -((-8.0) / denom) * oks_0
    np.testing.assert_allclose(grad_off, [expected_gx, expected_gy, 0.0], rtol=1e-5, atol=1e-6)

    # 4. IntegratedGradients completeness on pure OKS from displaced baseline to x_peak
    ig = IntegratedGradients(
        toy_model,
        operator=xplique.Tasks.POSE_ESTIMATION_KEYPOINTS,
        steps=100,
        baseline_value=50.0,
        reducer=None,
    )
    attrs = ig(x_peak, ref_row).numpy()[0]
    baseline = tf.ones_like(x_peak) * 50.0
    score_diff = (
        xplique.Tasks.POSE_ESTIMATION_KEYPOINTS(toy_model, x_peak, ref_row)
        - xplique.Tasks.POSE_ESTIMATION_KEYPOINTS(toy_model, baseline, ref_row)
    ).numpy()[0]
    assert score_diff > 0.1
    np.testing.assert_allclose(np.sum(attrs), score_diff, rtol=1e-2, atol=1e-3)


def test_zero_padded_and_empty_poses_in_graph_mode():
    """Ignore all-zero padded rows and handle empty poses identically in eager and graph mode."""
    valid_pose = _make_pose_row([0.0, 0.0, 20.0, 20.0], 0.8, [(5.0, 5.0, 0.9), (15.0, 15.0, 0.7)])
    second_pose = _make_pose_row(
        [30.0, 30.0, 50.0, 50.0], 0.6, [(35.0, 35.0, 0.8), (45.0, 45.0, 0.5)]
    )
    zero_pose = np.zeros_like(valid_pose)

    predictions = tf.constant(
        [
            [valid_pose, zero_pose, zero_pose],
            [valid_pose, second_pose, zero_pose],
            [zero_pose, zero_pose, zero_pose],
        ],
        dtype=tf.float32,
    )
    targets = tf.constant(
        [
            [valid_pose, zero_pose],
            [valid_pose, second_pose],
            [valid_pose, zero_pose],
        ],
        dtype=tf.float32,
    )
    inputs = tf.zeros((3, 4, 4, 1), dtype=tf.float32)

    expected = tf.concat(
        [
            pose_estimation_operator(lambda _: predictions[0:1, :1], inputs[:1], targets[0:1, :1]),
            pose_estimation_operator(lambda _: predictions[1:2, :2], inputs[1:2], targets[1:2]),
            tf.constant([0.0], dtype=tf.float32),
        ],
        axis=0,
    )

    eager_score = pose_estimation_operator(lambda _: predictions, inputs, targets)
    np.testing.assert_allclose(eager_score.numpy(), expected.numpy(), rtol=1e-6, atol=1e-6)

    previous_eager = tf.config.functions_run_eagerly()
    try:
        tf.config.run_functions_eagerly(False)

        @tf.function
        def graph_op(op_inputs, op_targets):
            assert tf.inside_function()
            return pose_estimation_operator(lambda _: predictions, op_inputs, op_targets)

        @tf.function
        def graph_empty_targets(op_inputs, op_targets):
            assert tf.inside_function()
            return pose_estimation_operator(lambda _: predictions, op_inputs, op_targets)

        graph_score = graph_op(inputs, targets)
        empty_ref_score = graph_empty_targets(inputs, tf.zeros_like(targets))
    finally:
        tf.config.run_functions_eagerly(previous_eager)

    np.testing.assert_allclose(graph_score.numpy(), expected.numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(empty_ref_score.numpy(), [0.0, 0.0, 0.0], atol=1e-7)


def test_all_invisible_keypoints_and_zero_bbox_fallback():
    """Handle all-invisible reference keypoints and zero-bbox area fallback without NaNs."""
    inputs = tf.zeros((1, 4, 4, 1), dtype=tf.float32)

    # 1. All keypoints invisible (v_k = 0) -> exact 0.0 and finite zero gradient
    ref_invis = tf.constant(
        [_make_pose_row([0.0, 0.0, 50.0, 50.0], 1.0, [(10.0, 10.0, 0.0), (40.0, 40.0, 0.0)])]
    )
    pred_var = tf.Variable(
        [[_make_pose_row([0.0, 0.0, 50.0, 50.0], 0.9, [(12.0, 12.0, 0.8), (38.0, 38.0, 0.7)])]]
    )
    with tf.GradientTape() as tape:
        score_invis = pose_estimation_operator(lambda _: pred_var, inputs, ref_invis)
    grad_invis = tape.gradient(score_invis, pred_var)
    np.testing.assert_allclose(score_invis.numpy(), [0.0], atol=1e-7)
    assert np.all(np.isfinite(grad_invis.numpy()))
    np.testing.assert_allclose(grad_invis.numpy(), 0.0, atol=1e-7)

    # 2. Zero bbox [0, 0, 0, 0] falls back to enclosing box of visible keypoints ONLY,
    # ignoring an invisible (0, 0, 0) keypoint.
    ref_nobox = tf.constant(
        [
            _make_pose_row(
                [0.0, 0.0, 0.0, 0.0],
                1.0,
                [(100.0, 100.0, 1.0), (200.0, 150.0, 1.0), (0.0, 0.0, 0.0)],
            )
        ]
    )
    ref_with_enclosing = tf.constant(
        [
            _make_pose_row(
                [100.0, 100.0, 200.0, 150.0],
                1.0,
                [(100.0, 100.0, 1.0), (200.0, 150.0, 1.0), (0.0, 0.0, 0.0)],
            )
        ]
    )
    pred_nobox = tf.constant(
        [
            [
                _make_pose_row(
                    [0.0, 0.0, 0.0, 0.0],
                    1.0,
                    [(105.0, 100.0, 1.0), (200.0, 155.0, 1.0), (0.0, 0.0, 0.0)],
                )
            ]
        ]
    )
    score_nobox = xplique.Tasks.POSE_ESTIMATION_KEYPOINTS(lambda _: pred_nobox, inputs, ref_nobox)
    score_enclosing = xplique.Tasks.POSE_ESTIMATION_KEYPOINTS(
        lambda _: pred_nobox, inputs, ref_with_enclosing
    )
    np.testing.assert_allclose(score_nobox.numpy(), score_enclosing.numpy(), rtol=1e-6, atol=1e-6)

    # 3. Single visible keypoint + zero bbox has zero fallback area: exact match -> 1.0,
    # displaced -> 0.0 (no NaN/Inf).
    ref_point = tf.constant(
        [_make_pose_row([0.0, 0.0, 0.0, 0.0], 1.0, [(50.0, 50.0, 1.0), (0.0, 0.0, 0.0)])]
    )
    pred_point_exact = tf.constant(
        [[_make_pose_row([0.0, 0.0, 0.0, 0.0], 1.0, [(50.0, 50.0, 1.0), (0.0, 0.0, 0.0)])]]
    )
    pred_point_displaced = tf.constant(
        [[_make_pose_row([0.0, 0.0, 0.0, 0.0], 1.0, [(51.0, 50.0, 1.0), (0.0, 0.0, 0.0)])]]
    )
    score_point_exact = xplique.Tasks.POSE_ESTIMATION_KEYPOINTS(
        lambda _: pred_point_exact, inputs, ref_point
    )
    score_point_displaced = xplique.Tasks.POSE_ESTIMATION_KEYPOINTS(
        lambda _: pred_point_displaced, inputs, ref_point
    )
    np.testing.assert_allclose(score_point_exact.numpy(), [1.0], atol=1e-6)
    np.testing.assert_allclose(score_point_displaced.numpy(), [0.0], atol=1e-6)

    # 4. Zero bbox + select_keypoints anchors OKS scale to the full-person enclosing box
    # computed before masking, matching an explicitly boxed reference even for a single keypoint.
    single_nobox = select_keypoints(ref_nobox, 0)
    single_boxed = select_keypoints(ref_with_enclosing, 0)
    np.testing.assert_allclose(single_nobox.numpy()[0, :4], [100.0, 100.0, 200.0, 150.0], atol=1e-6)
    score_single_nobox = xplique.Tasks.POSE_ESTIMATION_KEYPOINTS(
        lambda _: pred_nobox, inputs, single_nobox
    )
    score_single_boxed = xplique.Tasks.POSE_ESTIMATION_KEYPOINTS(
        lambda _: pred_nobox, inputs, single_boxed
    )
    assert score_single_nobox.numpy()[0] > 0.9
    np.testing.assert_allclose(
        score_single_nobox.numpy(), score_single_boxed.numpy(), rtol=1e-6, atol=1e-6
    )


def test_validation_errors():
    """Invalid feature dimensions, area_scale, or sigmas raise ValueError early."""
    inputs = tf.zeros((1, 4, 4, 1), dtype=tf.float32)
    valid_pose = tf.constant(
        [[_make_pose_row([0.0, 0.0, 10.0, 10.0], 0.9, [(2.0, 2.0, 1.0), (8.0, 8.0, 1.0)])]]
    )
    valid_ref = valid_pose[:, 0, :]

    with pytest.raises(ValueError, match="area_scale"):
        pose_estimation_operator(lambda _: valid_pose, inputs, valid_ref, area_scale=0.0)

    with pytest.raises(ValueError, match="5 \\+ 3 \\* K"):
        pose_estimation_operator(lambda _: tf.zeros((1, 1, 7)), inputs, tf.zeros((1, 7)))

    with pytest.raises(ValueError, match="5 \\+ 3 \\* K"):
        pose_estimation_operator(lambda _: tf.zeros((1, 1, 9)), inputs, tf.zeros((1, 9)))

    with pytest.raises(ValueError, match="same number of keypoints"):
        pose_estimation_operator(lambda _: valid_pose, inputs, tf.zeros((1, 14)))

    with pytest.raises(ValueError, match="length"):
        pose_estimation_operator(lambda _: valid_pose, inputs, valid_ref, sigmas=[0.1, 0.1, 0.1])

    with pytest.raises(ValueError, match="1D"):
        pose_estimation_operator(lambda _: valid_pose, inputs, valid_ref, sigmas=[[0.1, 0.1]])

    with pytest.raises(ValueError, match="positive"):
        pose_estimation_operator(lambda _: valid_pose, inputs, valid_ref, sigmas=[0.1, 0.0])


def test_single_vs_multi_rank_targets_and_batching():
    """Rank-2 and rank-3 single-pose targets match; batch sizes including remainder match."""
    rng = np.random.default_rng(0)
    x = rng.random((3, 8, 8, 1)).astype(np.float32)
    model = _make_pose_model(input_shape=(8, 8, 1), max_nb_poses=3, nb_keypoints=4)
    preds = model(x)
    targets_2d = preds[:, 0, :]  # (3, 17)
    targets_3d = preds[:, 0:1, :]  # (3, 1, 17)

    occ_full = Occlusion(
        model, operator=xplique.Tasks.POSE_ESTIMATION, patch_size=4, patch_stride=4, batch_size=None
    )
    occ_rem = Occlusion(
        model, operator=xplique.Tasks.POSE_ESTIMATION, patch_size=4, patch_stride=4, batch_size=2
    )

    phi_2d = occ_full(x, targets_2d)
    phi_3d = occ_full(x, targets_3d)
    phi_rem = occ_rem(x, targets_2d)

    assert phi_2d.shape == (3, 8, 8, 1)
    assert np.all(np.isfinite(phi_2d.numpy()))
    np.testing.assert_allclose(phi_2d.numpy(), phi_3d.numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(phi_2d.numpy(), phi_rem.numpy(), rtol=1e-5, atol=1e-6)


def test_explainers_and_fidelity_metrics_integration():
    """Exercise pose operators end-to-end across black-box, white-box explainers, and metrics."""
    rng = np.random.default_rng(1)
    x = rng.random((2, 8, 8, 1)).astype(np.float32)
    model = _make_pose_model(input_shape=(8, 8, 1), max_nb_poses=3, nb_keypoints=4)
    targets = model(x)[:, 0, :]

    explainers = [
        Occlusion(model, operator="pose estimation", patch_size=4, patch_stride=4),
        Rise(model, operator=xplique.Tasks.POSE_ESTIMATION_KEYPOINTS, nb_samples=4, grid_size=2),
        SobolAttributionMethod(
            model, operator="pose estimation keypoints proba", grid_size=2, nb_design=2
        ),
        HsicAttributionMethod(
            model, operator=xplique.Tasks.POSE_ESTIMATION, grid_size=2, nb_design=2
        ),
        IntegratedGradients(model, operator=xplique.Tasks.POSE_ESTIMATION_KEYPOINTS, steps=5),
        SmoothGrad(model, operator=xplique.Tasks.POSE_ESTIMATION, nb_samples=4),
        SquareGrad(model, operator=xplique.Tasks.POSE_ESTIMATION_KEYPOINTS, nb_samples=4),
        VarGrad(model, operator=xplique.Tasks.POSE_ESTIMATION_KEYPOINTS, nb_samples=4),
        Saliency(model, operator=xplique.Tasks.POSE_ESTIMATION),
        Occlusion(
            model,
            operator=partial(pose_estimation_operator, include_box_iou=True, area_scale=1.0),
            patch_size=4,
            patch_stride=4,
        ),
    ]

    explanations = None
    for explainer in explainers:
        phi = explainer(x, targets)
        assert phi.shape == (2, 8, 8, 1)
        assert np.all(np.isfinite(phi.numpy()))
        if explanations is None:
            explanations = phi

    # Single-keypoint attribution via select_keypoints
    single_kpt_targets = select_keypoints(targets, 0)
    phi_kpt = Occlusion(
        model, operator=xplique.Tasks.POSE_ESTIMATION_KEYPOINTS, patch_size=4, patch_stride=4
    )(x, single_kpt_targets)
    assert phi_kpt.shape == (2, 8, 8, 1)
    assert np.all(np.isfinite(phi_kpt.numpy()))

    # Fidelity metrics with pose operators
    for metric_cls in (Deletion, Insertion):
        metric = metric_cls(model, x, targets, operator=xplique.Tasks.POSE_ESTIMATION, steps=4)
        score = metric(explanations)
        assert np.isfinite(score)

    mu = MuFidelity(
        model,
        x,
        targets,
        operator=xplique.Tasks.POSE_ESTIMATION_KEYPOINTS,
        grid_size=2,
        nb_samples=6,
    )
    assert np.isfinite(mu(explanations))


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
