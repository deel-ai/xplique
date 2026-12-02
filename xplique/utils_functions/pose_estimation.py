"""
Utilities and OKS helpers for pose estimation attributions.
"""

from collections.abc import Sequence

import numpy as np
import tensorflow as tf

from ..types import Tuple, Union

# Small constant matching Ultralytics KeypointLoss to prevent zero division in OKS
# without distorting scores when coordinates are normalized to [0, 1].
_OKS_EPSILON = 1e-9

# Default COCO bounding-box to segmentation-mask area ratio used when only
# bounding boxes (not instance segmentation masks) are available for OKS scale.
DEFAULT_AREA_SCALE = 0.53

# Standard per-keypoint annotator standard deviations for the 17 COCO human keypoints:
# [nose, left_eye, right_eye, left_ear, right_ear, left_shoulder, right_shoulder,
#  left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip,
#  left_knee, right_knee, left_ankle, right_ankle].
COCO_SIGMAS = (
    0.026,
    0.025,
    0.025,
    0.035,
    0.035,
    0.079,
    0.079,
    0.072,
    0.072,
    0.062,
    0.062,
    0.107,
    0.107,
    0.087,
    0.087,
    0.089,
    0.089,
)


def _validate_pose_last_dim(last_dim: int) -> int:
    """
    Validate that the pose feature dimension matches `5 + 3 * K` with `K >= 1`.

    Parameters
    ----------
    last_dim
        Size of the trailing axis of a pose tensor.

    Returns
    -------
    nb_keypoints
        Number of keypoints `K` encoded in each pose row.
    """
    if last_dim < 8 or (last_dim - 5) % 3 != 0:
        raise ValueError(
            "Pose tensors must have trailing dimension `5 + 3 * K` with `K >= 1` "
            "encoding `[x1, y1, x2, y2, det_conf, x_0, y_0, c_0, ...]`, "
            f"got {last_dim}."
        )
    return (last_dim - 5) // 3


def _format_poses(
    predictions: tf.Tensor,
) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
    """
    Split pose predictions into boxes, detection confidence, keypoint coordinates,
    and keypoint confidences/visibilities.

    Parameters
    ----------
    predictions
        Pose tensor of shape `(nb_poses, 5 + 3 * K)`.
        Each row encodes `[x1, y1, x2, y2, det_conf, x_0, y_0, c_0, ...]`.

    Returns
    -------
    boxes
        Bounding boxes of shape `(nb_poses, 4)` in XYXY format.
    proba_detection
        Instance detection confidences of shape `(nb_poses, 1)`.
    keypoints_xy
        Keypoint coordinates of shape `(nb_poses, K, 2)`.
    keypoints_conf
        Keypoint confidences or visibility flags of shape `(nb_poses, K)`.
    """
    static_dim = predictions.shape[-1]
    if static_dim is not None:
        nb_keypoints = _validate_pose_last_dim(int(static_dim))
    else:
        dyn_dim = tf.shape(predictions)[-1]
        tf.debugging.assert_greater_equal(
            dyn_dim,
            8,
            message="Pose trailing dimension must be at least 8 (`5 + 3 * K` with `K >= 1`).",
        )
        tf.debugging.assert_equal(
            (dyn_dim - 5) % 3,
            0,
            message="Pose trailing dimension must satisfy `(D - 5) % 3 == 0`.",
        )
        nb_keypoints = (dyn_dim - 5) // 3

    boxes = predictions[:, :4]
    proba_detection = predictions[:, 4:5]
    keypoints = tf.reshape(predictions[:, 5:], (-1, nb_keypoints, 3))
    keypoints_xy = keypoints[:, :, :2]
    keypoints_conf = keypoints[:, :, 2]

    return boxes, proba_detection, keypoints_xy, keypoints_conf


def _resolve_sigmas(
    sigmas: Union[tf.Tensor, np.ndarray, Sequence[float], None],
    nb_keypoints: Union[int, tf.Tensor],
) -> tf.Tensor:
    """
    Resolve and validate per-keypoint OKS standard deviations.

    When `sigmas` is None, defaults to `COCO_SIGMAS` for `K = 17` and uniform
    `1 / K` for other keypoint counts.

    Parameters
    ----------
    sigmas
        Optional 1D sequence/tensor of strictly positive per-keypoint sigmas.
    nb_keypoints
        Number of keypoints `K` (static int or scalar int tensor).

    Returns
    -------
    sigmas_tensor
        1D `tf.float32` tensor of shape `(K,)`.
    """
    if sigmas is None:
        if isinstance(nb_keypoints, int):
            if nb_keypoints == len(COCO_SIGMAS):
                return tf.constant(COCO_SIGMAS, dtype=tf.float32)
            return tf.fill((nb_keypoints,), tf.cast(1.0 / nb_keypoints, tf.float32))

        return tf.cond(
            tf.equal(nb_keypoints, len(COCO_SIGMAS)),
            lambda: tf.constant(COCO_SIGMAS, dtype=tf.float32),
            lambda: tf.fill((nb_keypoints,), 1.0 / tf.cast(nb_keypoints, tf.float32)),
        )

    sigmas_tensor = tf.cast(tf.convert_to_tensor(sigmas), tf.float32)

    if sigmas_tensor.shape.rank is not None and sigmas_tensor.shape.rank != 1:
        raise ValueError(
            f"`sigmas` must be a 1D sequence of length K, got shape {sigmas_tensor.shape}."
        )
    tf.debugging.assert_rank(sigmas_tensor, 1, message="`sigmas` must be 1D.")

    if isinstance(nb_keypoints, int) and sigmas_tensor.shape[0] is not None:
        if int(sigmas_tensor.shape[0]) != nb_keypoints:
            raise ValueError(
                f"`sigmas` length ({int(sigmas_tensor.shape[0])}) must match the number of "
                f"keypoints ({nb_keypoints})."
            )
    tf.debugging.assert_equal(
        tf.shape(sigmas_tensor)[0],
        nb_keypoints,
        message="`sigmas` length must match the number of keypoints.",
    )

    static_sigmas = tf.get_static_value(sigmas_tensor)
    if static_sigmas is not None:
        if np.any(static_sigmas <= 0.0):
            raise ValueError("All values in `sigmas` must be strictly positive.")
    else:
        tf.debugging.assert_positive(
            sigmas_tensor,
            message="All values in `sigmas` must be strictly positive.",
        )

    return sigmas_tensor


def _enclosing_keypoint_boxes(
    keypoints_xy: tf.Tensor,
    valid_mask: tf.Tensor,
) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Compute the tight enclosing XYXY bounding box of valid keypoints for each pose.

    Parameters
    ----------
    keypoints_xy
        Keypoint coordinates of shape `(M, K, 2)`.
    valid_mask
        Binary mask of shape `(M, K)` with `1.0` for active keypoints and `0.0` otherwise.

    Returns
    -------
    enclosing_boxes
        Bounding boxes of shape `(M, 4)` in XYXY format (`[0, 0, 0, 0]` when no keypoint is valid).
    has_valid
        Boolean tensor of shape `(M,)` indicating whether each pose has at least one valid keypoint.
    """
    # Anchor invalid keypoints to the masked mean so min/max ignore them without using +/-inf.
    valid_bool = tf.expand_dims(valid_mask > 0.0, axis=-1)
    has_valid = tf.reduce_any(valid_mask > 0.0, axis=-1)
    mask_exp = tf.expand_dims(valid_mask, axis=-1)
    valid_count = tf.reduce_sum(mask_exp, axis=1, keepdims=True)
    mean_xy = tf.math.divide_no_nan(
        tf.reduce_sum(keypoints_xy * mask_exp, axis=1, keepdims=True),
        valid_count,
    )
    safe_kpts_xy = tf.where(valid_bool, keypoints_xy, mean_xy)

    kpt_min = tf.reduce_min(safe_kpts_xy, axis=1)
    kpt_max = tf.reduce_max(safe_kpts_xy, axis=1)
    enclosing_boxes = tf.concat([kpt_min, kpt_max], axis=-1)
    enclosing_boxes = tf.where(
        tf.expand_dims(has_valid, axis=-1),
        enclosing_boxes,
        tf.zeros_like(enclosing_boxes),
    )
    return enclosing_boxes, has_valid


def _compute_pose_area(
    boxes: tf.Tensor,
    keypoints_xy: tf.Tensor,
    valid_mask: tf.Tensor,
    area_scale: float = DEFAULT_AREA_SCALE,
) -> tf.Tensor:
    """
    Compute the object area `s^2` used for OKS scale normalization.

    Uses the reference bounding box area scaled by `area_scale` when positive.
    Falls back to the enclosing bounding box of valid reference keypoints when
    no bounding box is provided (e.g., all-zero bbox from a keypoint-only model).

    Parameters
    ----------
    boxes
        Reference bounding boxes of shape `(M_ref, 4)` in XYXY format.
    keypoints_xy
        Reference keypoint coordinates of shape `(M_ref, K, 2)`.
    valid_mask
        Binary mask of shape `(M_ref, K)` with `1.0` for active keypoints and `0.0` otherwise.
    area_scale
        Multiplicative factor converting bounding-box area to object scale area.
        Defaults to `0.53` (COCO bounding-box to segmentation-mask ratio).

    Returns
    -------
    area
        Object scale area of shape `(M_ref,)`.
    """
    box_w = tf.maximum(boxes[:, 2] - boxes[:, 0], 0.0)
    box_h = tf.maximum(boxes[:, 3] - boxes[:, 1], 0.0)
    box_area = box_w * box_h * area_scale

    enclosing_boxes, has_valid = _enclosing_keypoint_boxes(keypoints_xy, valid_mask)
    kpt_w = tf.maximum(enclosing_boxes[:, 2] - enclosing_boxes[:, 0], 0.0)
    kpt_h = tf.maximum(enclosing_boxes[:, 3] - enclosing_boxes[:, 1], 0.0)
    kpt_area = kpt_w * kpt_h * area_scale
    kpt_area = tf.where(has_valid, kpt_area, tf.zeros_like(kpt_area))

    return tf.where(box_area > 0.0, box_area, kpt_area)


def _keypoint_oks(
    ref_kpts_xy: tf.Tensor,
    pred_kpts_xy: tf.Tensor,
    ref_area: tf.Tensor,
    sigmas: tf.Tensor,
) -> tf.Tensor:
    """
    Compute pairwise per-keypoint Object Keypoint Similarity (OKS) terms.

    Implements the COCO OKS kernel:
    `exp(-d_k^2 / (2 * (2 * sigma_k)^2 * (area + eps)))`.

    Parameters
    ----------
    ref_kpts_xy
        Reference keypoint coordinates of shape `(M_ref, K, 2)`.
    pred_kpts_xy
        Predicted keypoint coordinates of shape `(M_pred, K, 2)`.
    ref_area
        Reference object scale area `s^2` of shape `(M_ref,)`.
    sigmas
        Per-keypoint standard deviations of shape `(K,)`.

    Returns
    -------
    kpt_oks
        Pairwise per-keypoint OKS similarities of shape `(M_ref, M_pred, K)` in `[0, 1]`.
    """
    diff = tf.expand_dims(ref_kpts_xy, axis=1) - tf.expand_dims(pred_kpts_xy, axis=0)
    sq_dist = tf.reduce_sum(tf.square(diff), axis=-1)

    keypoint_vars = tf.square(2.0 * sigmas)
    denom = (
        2.0
        * tf.expand_dims(tf.expand_dims(ref_area + _OKS_EPSILON, axis=1), axis=2)
        * tf.reshape(keypoint_vars, (1, 1, -1))
    )

    return tf.exp(-sq_dist / denom)


def select_keypoints(
    targets: Union[tf.Tensor, np.ndarray],
    keypoint_indices: Union[int, Sequence[int]],
    visibility_threshold: float = 0.0,
) -> tf.Tensor:
    """
    Mask a pose target tensor to explain only a selected keypoint or subset of keypoints.

    Sets the visibility/confidence entry (`c_k`) of unselected keypoints to `0.0`
    while preserving the bounding box `[x1, y1, x2, y2]` and instance confidence so
    that OKS scale normalization remains anchored to the full person instance.
    If a reference pose has a missing or zero-area bounding box (such as `[0, 0, 0, 0]`
    from a keypoint-only model), its bounding box is first populated with the enclosing
    box of all keypoints with `c_k > visibility_threshold` before masking so that
    selecting a subset of keypoints does not shrink or collapse the OKS scale.

    Parameters
    ----------
    targets
        Reference pose tensor or array of shape `(5 + 3 * K,)`, `(N, 5 + 3 * K)`,
        or `(N, M_ref, 5 + 3 * K)`.
    keypoint_indices
        Index or sequence of keypoint indices in `[0, K - 1]` to retain.
        For COCO 17-keypoint models, e.g. `9` selects the left wrist and
        `[6, 8, 10]` selects the right arm (shoulder, elbow, wrist).
    visibility_threshold
        Minimum keypoint visibility/confidence `c_k` used to identify visible keypoints
        when populating a missing/zero-area bounding box before masking. Defaults to `0.0`.

    Returns
    -------
    masked_targets
        Float32 tensor with the same shape as `targets`, where only the selected
        keypoints retain non-zero visibility flags.
    """
    targets_tensor = tf.cast(tf.convert_to_tensor(targets), tf.float32)
    if targets_tensor.shape.rank not in (1, 2, 3):
        raise ValueError(
            "`targets` must have rank 1, 2, or 3 with trailing dimension `5 + 3 * K`, "
            f"got shape {targets_tensor.shape}."
        )

    last_dim = int(targets_tensor.shape[-1])
    nb_keypoints = _validate_pose_last_dim(last_dim)

    if isinstance(keypoint_indices, (int, np.integer)):
        indices = [int(keypoint_indices)]
    else:
        indices = [int(idx) for idx in keypoint_indices]

    if len(indices) == 0:
        raise ValueError("`keypoint_indices` must contain at least one keypoint index.")

    invalid = [idx for idx in indices if idx < 0 or idx >= nb_keypoints]
    if invalid:
        raise ValueError(
            f"Keypoint indices must be in [0, {nb_keypoints - 1}], got invalid indices: {invalid}."
        )

    orig_shape = tf.shape(targets_tensor)
    flat_targets = tf.reshape(targets_tensor, (-1, last_dim))
    boxes, _, keypoints_xy, keypoints_vis = _format_poses(flat_targets)
    valid_mask = tf.cast(keypoints_vis > visibility_threshold, tf.float32)

    box_area = tf.maximum(boxes[:, 2] - boxes[:, 0], 0.0) * tf.maximum(
        boxes[:, 3] - boxes[:, 1], 0.0
    )
    enclosing_boxes, _ = _enclosing_keypoint_boxes(keypoints_xy, valid_mask)
    enclosing_area = tf.maximum(enclosing_boxes[:, 2] - enclosing_boxes[:, 0], 0.0) * tf.maximum(
        enclosing_boxes[:, 3] - enclosing_boxes[:, 1], 0.0
    )
    use_enclosing = tf.logical_and(box_area <= 0.0, enclosing_area > 0.0)
    resolved_boxes = tf.where(tf.expand_dims(use_enclosing, axis=-1), enclosing_boxes, boxes)
    flat_targets = tf.concat([resolved_boxes, flat_targets[:, 4:]], axis=-1)

    selected = set(indices)
    mask = np.ones((last_dim,), dtype=np.float32)
    for kpt_idx in range(nb_keypoints):
        if kpt_idx not in selected:
            mask[5 + 3 * kpt_idx + 2] = 0.0

    masked = tf.reshape(flat_targets * tf.constant(mask, dtype=tf.float32), orig_shape)
    return tf.ensure_shape(masked, targets_tensor.shape)
