"""
Custom tensorflow operator for Attributions
"""

from collections.abc import Sequence

import numpy as np
import tensorflow as tf
from deprecated import deprecated

from ..types import Callable, Optional, Union
from ..utils_functions.object_detection import _EPSILON, _box_iou, _format_objects
from ..utils_functions.pose_estimation import (
    DEFAULT_AREA_SCALE,
    _compute_pose_area,
    _format_poses,
    _keypoint_oks,
    _resolve_sigmas,
    _validate_pose_last_dim,
)


@tf.function
def predictions_operator(model: Callable, inputs: tf.Tensor, targets: tf.Tensor) -> tf.Tensor:
    """
    Compute predictions scores, only for the label class, for a batch of samples.

    Parameters
    ----------
    model
        Model used for computing predictions.
    inputs
        Input samples to be explained.
    targets
        One-hot encoded labels or regression target (e.g {+1, -1}), one for each sample.

    Returns
    -------
    scores
        Predictions scores computed, only for the label class.
    """
    scores = tf.reduce_sum(model(inputs) * targets, axis=-1)
    return scores


@tf.function
@deprecated(version="1.0.0", reason="Gradient-based explanations are zeros with this operator.")
def regression_operator(model: Callable, inputs: tf.Tensor, targets: tf.Tensor) -> tf.Tensor:
    """
    Compute the the mean absolute error between model prediction and the target.
    Target should the model prediction on non-perturbed input.
    This operator can be used to compute attributions for all outputs of a regression model.

    Parameters
    ----------
    model
        Model used for computing predictions.
    inputs
        Input samples to be explained.
    targets
        Model prediction on non-perturbed inputs.

    Returns
    -------
    scores
        MAE between model prediction and targets.
    """
    scores = tf.reduce_mean(tf.abs(model(inputs) - targets), axis=-1)
    return scores


@tf.function
def semantic_segmentation_operator(model, inputs, targets):
    """
    Explain the class of a zone of interest.

    Parameters
    ----------
    model
        Model used for computing predictions.
        The model outputs should be between 0 and 1, otherwise, applying a softmax is recommended.
    inputs
        Input samples to be explained.
        Expected shape of (n, h, w, c_in), with c_in the number of channels of the input.
    targets
        Tensor, a mask indicating the zone and class to explain.
        It contains the model predictions limited to a certain zone and channel.
        The zone indicates the zone of interest and the channel the class of interest.
        For more detail and examples please refer to the documentation.
        https://deel-ai.github.io/xplique/latest/api/attributions/semantic_segmentation/
        Expected shape of (n, h, w, c_out), with c_out the number of classes.
        `targets` can also be designed to explain the border of a zone of interest.

    Returns
    -------
    scores
        Segmentation scores computed.
    """
    # compute absolute difference between prediction and target on targets zone
    scores = model(inputs) * targets

    # take mean over the zone and channel of interest
    return tf.reduce_sum(scores, axis=(1, 2, 3)) / tf.reduce_sum(
        tf.cast(tf.not_equal(targets, 0), tf.float32), axis=(1, 2, 3)
    )


@tf.function
def object_detection_operator(
    model: Callable,
    inputs: tf.Tensor,
    targets: tf.Tensor,
    intersection_score_fn: Optional[Callable] = _box_iou,
    include_detection_probability: Optional[bool] = True,
    include_classification_score: Optional[bool] = True,
) -> tf.Tensor:
    """
    Compute the object detection scores for a batch of samples.

    For a given image, there are two possibilities:
        - One box per image is provided: Then, in the case of perturbation-based methods,
        the model makes prediction on the perturbed image and choose the most similar predicted box.
        This similarity is computed following the DRise method.
        In the case of gradient-based methods, the gradient is computed from the same score.
        - Several boxes are provided for one image: The largest matching score for each
        reference box is computed, then these scores are averaged and attributed.

    Therefore, to explain each box separately, the easiest way is to call the attribution method
    with a batch of the same image tiled to match the number of predicted box.
    In this case, inputs and targets shapes should be: (nb_boxes, H, W, C) and (nb_boxes, (5 + nc)).

    This work is a generalization of the following article at any kind of attribution method.
    Ref. Petsiuk & al., Black-box Explanation of Object Detectors via Saliency Maps (2021).
    https://arxiv.org/pdf/2006.03204.pdf

    Parameters
    ----------
    model
        Model used for computing object detection prediction.
        The model should have input and output shapes of (N, H, W, C) and (N, nb_boxes, (4+1+nc)).
        Black-box methods can use postprocessed predictions, including NMS. Pre-NMS
        outputs provide more candidates for matching. Gradient-based methods require
        a prediction path connected to inputs; formatting does not restore lost gradients.
    inputs
        Batched input samples to be explained. Expected shape (N, H, W, C).
        More information in the documentation.
    targets
        Specify the reference box or boxes to explain for each input. Select them once
        on the unperturbed inputs, optionally after NMS, and keep them fixed.
        It should be of shape (N, (4 + 1 + nc)) or (N, nb_boxes, (4 + 1 + nc)),
        with nc the number of classes,
        N the number of samples in the batch (it should match `inputs`),
        and nb_boxes the number of boxes to explain simultaneously.

        (4 + 1 + nc) means: [XYXY_coordinates, detection_confidence, class_scores].
        Predictions and references must share coordinate conventions and class indexing.
        Class scores may be soft probabilities or one-hot labels; one-hot labels do not
        expose soft class gradients. Detection confidence is adapter-dependent.

        In the case the nb_boxes dimension is not 1,
        several boxes will be explained at the same time.
        The operator returns the mean of the best matching scores, not independently
        computed attribution maps.
    intersection_score_fn
        Function that computes the intersection score between two bounding boxes coordinates.
        This function is batched. The default value is `_box_iou` computing IOU scores.
    include_detection_probability
        Boolean encoding if the box objectness (or detection probability)
        should be included in DRise score.
    include_classification_score
        Boolean encoding if the class associated to the box should be included in DRise score.

    Returns
    -------
    scores
        Object detection scores computed following DRise definition:
        intersection_score * proba_detection * classification_similarity
        Shape (N,). An image with no valid predictions or references receives zero.

    Notes
    -----
    All-zero rows in predictions and references are ignored as padding. Detection
    wrappers from the optional ``xplique-adapters`` package return lists by default;
    set ``output_as_tensor = True`` for this operator. PyTorch detectors additionally
    use ``xplique.wrappers.TorchWrapper`` to bridge the shared attribution API.
    """

    def batch_loop(args):
        # function to loop on for `tf.map_fn`
        obj, obj_ref = args

        # Reshape instead of branching so TensorFlow retains a statically known rank.
        obj_ref = tf.reshape(obj_ref, (-1, tf.shape(obj_ref)[-1]))
        obj_ref = tf.ensure_shape(obj_ref, [None, None])

        # Tensor-mode detection outputs are zero-padded to equalize batch shapes.
        obj = tf.boolean_mask(obj, tf.reduce_any(tf.not_equal(obj, 0), axis=-1))
        obj_ref = tf.boolean_mask(obj_ref, tf.reduce_any(tf.not_equal(obj_ref, 0), axis=-1))

        def compute_score():
            # compute predicted boxes for a given image
            # (nb_box_pred, 4), (nb_box_pred, 1), (nb_box_pred, nb_classes)
            current_boxes, proba_detection, classification = _format_objects(obj)
            size = tf.shape(current_boxes)[0]

            # DRise consider the reference objectness to be 1
            # (nb_box_ref, 4), _, (nb_box_ref, nb_classes)
            boxes_refs, _, class_refs = _format_objects(obj_ref)

            # (nb_box_ref, nb_box_pred, 4)
            boxes_refs = tf.repeat(tf.expand_dims(boxes_refs, axis=1), repeats=size, axis=1)

            # (nb_box_ref, nb_box_pred)
            intersection_score = intersection_score_fn(boxes_refs, current_boxes)

            # (nb_box_pred,)
            detection_probability = tf.squeeze(proba_detection, axis=1)

            # set detection probability to 1 if it should be included
            detection_probability = tf.cond(
                tf.cast(include_detection_probability, tf.bool),
                true_fn=lambda: detection_probability,
                false_fn=lambda: tf.ones_like(detection_probability),
            )

            # (nb_box_ref, nb_box_pred, nb_classes)
            class_refs = tf.repeat(tf.expand_dims(class_refs, axis=1), repeats=size, axis=1)

            # (nb_box_ref, nb_box_pred)
            classification_score = tf.reduce_sum(class_refs * classification, axis=-1) / (
                tf.norm(classification, axis=-1) * tf.norm(class_refs, axis=-1) + _EPSILON
            )

            # set classification score to 1 if it should be included
            classification_score = tf.cond(
                tf.cast(include_classification_score, tf.bool),
                true_fn=lambda: classification_score,
                false_fn=lambda: tf.ones_like(classification_score),
            )

            # Compute score as defined in DRise for all possible pair of boxes
            # (nb_box_ref, nb_box_pred)
            boxes_pairwise_scores = (
                intersection_score * detection_probability * classification_score
            )

            # select for a reference box the most similar predicted box score
            # (nb_box_ref,)
            ref_boxes_scores = tf.reduce_max(boxes_pairwise_scores, axis=1)

            # get an attribution for several boxes in the same time
            return tf.reduce_mean(ref_boxes_scores)

        return tf.cond(
            tf.logical_and(tf.shape(obj)[0] > 0, tf.shape(obj_ref)[0] > 0),
            compute_score,
            lambda: tf.constant(0.0, dtype=inputs.dtype),
        )

    objects = model(inputs)
    return tf.map_fn(batch_loop, (objects, targets), fn_output_signature=tf.float32)


@tf.function
def pose_estimation_operator(
    model: Callable,
    inputs: tf.Tensor,
    targets: tf.Tensor,
    keypoint_similarity_fn: Optional[Callable] = _keypoint_oks,
    sigmas: Optional[Union[tf.Tensor, np.ndarray, Sequence[float]]] = None,
    area_scale: float = DEFAULT_AREA_SCALE,
    visibility_threshold: float = 0.0,
    include_detection_probability: bool = True,
    include_keypoint_confidence: bool = True,
    include_box_iou: bool = False,
) -> tf.Tensor:
    """
    Compute pose estimation similarity scores for a batch of samples using Object
    Keypoint Similarity (OKS) and D-RISE-style multi-instance matching.

    For each image, every active reference pose in `targets` (i.e. with at least one
    keypoint satisfying `v_k > visibility_threshold`) is matched to the predicted pose
    with the highest pairwise similarity, and the best-match scores are averaged across
    those active reference poses:

    - Single reference pose per image (`targets` shape `(N, 5 + 3 * K)`): attributes
      that pose instance (or a subset of its keypoints when unselected keypoints have
      `v_k <= visibility_threshold`, see `xplique.utils_functions.select_keypoints`).
    - Multiple reference poses per image (`targets` shape `(N, M_ref, 5 + 3 * K)`):
      computes the largest matching score for each active reference pose and averages
      them. Reference poses with no active keypoints are dropped from the average so
      that occluded or masked-out secondary poses do not dilute the active poses' score.

    Pairwise pose similarity combines per-keypoint OKS (optionally weighted by predicted
    keypoint confidence inside the masked keypoint average) with optional instance
    detection confidence and bounding-box IoU:

        pose_oks = sum_k(m_k * w_k * sim_k) / sum_k(m_k)
        score    = pose_oks * det_proba * box_iou

    where `m_k = 1` if `v_k > visibility_threshold` else `0`, `w_k` is the predicted
    keypoint confidence when `include_keypoint_confidence=True` else `1`, and `sim_k`
    defaults to the COCO OKS kernel:

        sim_k = exp(-d_k^2 / (2 * (2 * sigma_k)^2 * (area + eps)))

    Ref. COCO Keypoint Evaluation & YOLO-Pose (Maji et al., CVPRW 2022),
    D-RISE (Petsiuk et al., 2021), PoseIG (He et al., CVPR 2023).

    Parameters
    ----------
    model
        Model returning pose predictions of shape `(N, M_pred, 5 + 3 * K)`.
        Each row encodes
        `[x1, y1, x2, y2, det_conf, x_0, y_0, c_0, ..., x_{K-1}, y_{K-1}, c_{K-1}]`.
        For single-person models without bounding boxes, set `M_pred = 1`, `det_conf = 1.0`,
        and either the image/crop box `[0, 0, W, H]` (or `[0, 0, 1, 1]` for normalized
        coordinates) or `[0, 0, 0, 0]` to fall back to the visible-keypoint enclosing box
        (keep `include_box_iou=False` when using `[0, 0, 0, 0]`, as zero-area boxes
        always yield `0.0` IoU).
    inputs
        Batched input samples to be explained. Expected shape `(N, H, W, C)`.
    targets
        Reference pose(s) to explain for each input, typically selected once on the
        unperturbed inputs and kept fixed during attribution.
        Shape `(N, 5 + 3 * K)` or `(N, M_ref, 5 + 3 * K)`, using the same coordinate
        convention and keypoint ordering as `model(inputs)`.
        Reference keypoint confidence/visibility entries `c_k <= visibility_threshold`
        are excluded from the OKS average, enabling single-keypoint or limb-group
        attribution while keeping the person bounding box for scale normalization.
    keypoint_similarity_fn
        Callable computing pairwise per-keypoint similarity of shape `(M_ref, M_pred, K)`
        from `(ref_kpts_xy, pred_kpts_xy, ref_area, sigmas)`. Defaults to `_keypoint_oks`.
    sigmas
        Per-keypoint standard deviations of shape `(K,)`. When None, defaults to the
        17 COCO sigmas (`COCO_SIGMAS`) if `K == 17`, or uniform `1 / K` otherwise.
    area_scale
        Positive scalar multiplying the bounding-box area `w * h` to obtain the OKS
        scale area `s^2`. Defaults to `0.53`, matching the COCO `pycocotools` /
        `xtcocotools` bbox-to-segmentation-mask area ratio. Set to `1.0` to use raw
        bounding-box area (as in Ultralytics `KeypointLoss` or non-human skeletons).
    visibility_threshold
        Minimum reference keypoint visibility/confidence `v_k` required to include
        keypoint `k` in the OKS average (`v_k > visibility_threshold`). Defaults to `0.0`.
    include_detection_probability
        Whether to multiply the pose similarity by the predicted instance confidence
        `det_conf`. Defaults to True.
    include_keypoint_confidence
        Whether to weight each per-keypoint similarity term by its predicted keypoint
        confidence `c_k` inside the masked keypoint average. Defaults to True.
    include_box_iou
        Whether to also multiply pairwise pose similarity by bounding-box IoU between
        reference and predicted boxes. Defaults to False (COCO matches poses by OKS).
        Requires non-degenerate bounding boxes: zero-area boxes such as `[0, 0, 0, 0]`
        always yield `0.0` IoU.

    Returns
    -------
    scores
        Pose estimation similarity scores of shape `(N,)`, dtype `tf.float32`.
        An image with no valid predictions, no valid references, or no reference pose
        containing active keypoints receives `0.0`.

    Notes
    -----
    - All-zero rows in predictions and references are ignored as padding.
    - Reference poses with no active keypoints (`v_k <= visibility_threshold` for all `k`)
      are excluded from the per-image average rather than contributing `0.0`, so that
      applying `visibility_threshold` or `select_keypoints` to multi-person targets does
      not dilute the score of the remaining active reference poses.
    - Pure OKS (`include_detection_probability=False, include_keypoint_confidence=False`)
      has a smooth maximum at zero displacement (`d_k = 0`), so single-point gradient
      methods (`Saliency`, `GradientInput`) evaluated at the unperturbed prediction have
      zero gradient with respect to keypoint coordinates. Use perturbation methods
      (`Rise`, `Occlusion`, `SobolAttributionMethod`, `HsicAttributionMethod`), path
      methods (`IntegratedGradients`), variance methods (`SquareGrad`, `VarGrad`), or
      keep confidence terms enabled for non-zero single-point confidence gradients.
    """
    if area_scale <= 0.0:
        raise ValueError(f"`area_scale` must be strictly positive, got {area_scale}.")

    similarity_fn = _keypoint_oks if keypoint_similarity_fn is None else keypoint_similarity_fn

    predictions = tf.cast(model(inputs), tf.float32)
    targets_tensor = tf.cast(targets, tf.float32)

    pred_static_dim = predictions.shape[-1]
    target_static_dim = targets_tensor.shape[-1]
    if pred_static_dim is not None:
        nb_keypoints_static = _validate_pose_last_dim(int(pred_static_dim))
    else:
        nb_keypoints_static = None

    if target_static_dim is not None:
        target_kpts_static = _validate_pose_last_dim(int(target_static_dim))
        if nb_keypoints_static is not None and nb_keypoints_static != target_kpts_static:
            raise ValueError(
                f"Predictions ({int(pred_static_dim)}) and targets ({int(target_static_dim)}) "
                "must encode the same number of keypoints."
            )
        nb_keypoints_static = target_kpts_static

    nb_keypoints: Union[int, tf.Tensor] = (
        nb_keypoints_static
        if nb_keypoints_static is not None
        else (tf.shape(predictions)[-1] - 5) // 3
    )
    resolved_sigmas = _resolve_sigmas(sigmas, nb_keypoints)

    def batch_loop(args):
        poses, poses_ref = args

        # Reshape instead of branching so TensorFlow retains a statically known rank.
        poses_ref = tf.reshape(poses_ref, (-1, tf.shape(poses_ref)[-1]))
        poses_ref = tf.ensure_shape(poses_ref, [None, target_static_dim])

        # Tensor-mode pose outputs are zero-padded to equalize batch shapes.
        poses = tf.boolean_mask(poses, tf.reduce_any(tf.not_equal(poses, 0.0), axis=-1))
        poses_ref = tf.boolean_mask(poses_ref, tf.reduce_any(tf.not_equal(poses_ref, 0.0), axis=-1))

        def compute_score():
            pred_boxes, pred_det_proba, pred_kpts_xy, pred_kpts_conf = _format_poses(poses)
            ref_boxes, _, ref_kpts_xy, ref_kpts_vis = _format_poses(poses_ref)

            # Active keypoints in reference pose: (M_ref, K)
            valid_mask = tf.cast(ref_kpts_vis > visibility_threshold, tf.float32)
            ref_area = _compute_pose_area(ref_boxes, ref_kpts_xy, valid_mask, area_scale=area_scale)

            # Pairwise per-keypoint similarity: (M_ref, M_pred, K)
            kpt_sim = similarity_fn(ref_kpts_xy, pred_kpts_xy, ref_area, resolved_sigmas)

            # Optionally weight per-keypoint similarity by predicted keypoint confidence
            weighted_kpt_sim = tf.cond(
                tf.cast(include_keypoint_confidence, tf.bool),
                true_fn=lambda: kpt_sim * tf.expand_dims(pred_kpts_conf, axis=0),
                false_fn=lambda: kpt_sim,
            )

            # Masked average over active keypoints: (M_ref, M_pred)
            mask_expanded = tf.expand_dims(valid_mask, axis=1)
            valid_count = tf.reduce_sum(mask_expanded, axis=-1)
            pose_similarity = tf.math.divide_no_nan(
                tf.reduce_sum(weighted_kpt_sim * mask_expanded, axis=-1),
                valid_count,
            )

            # Optional instance detection probability: (M_pred,)
            detection_probability = tf.squeeze(pred_det_proba, axis=1)
            detection_probability = tf.cond(
                tf.cast(include_detection_probability, tf.bool),
                true_fn=lambda: detection_probability,
                false_fn=lambda: tf.ones_like(detection_probability),
            )

            # Optional bounding-box IoU: (M_ref, M_pred)
            box_iou = tf.cond(
                tf.cast(include_box_iou, tf.bool),
                true_fn=lambda: _box_iou(
                    tf.expand_dims(ref_boxes, axis=1),
                    tf.expand_dims(pred_boxes, axis=0),
                ),
                false_fn=lambda: tf.ones_like(pose_similarity),
            )

            pairwise_scores = (
                pose_similarity * tf.expand_dims(detection_probability, axis=0) * box_iou
            )

            # Select the highest-scoring predicted pose for each reference pose, then average
            # only over reference poses that have at least one active keypoint so inactive
            # references do not dilute the image score.
            active_refs = tf.cast(tf.reduce_any(valid_mask > 0.0, axis=-1), tf.float32)
            ref_pose_scores = tf.reduce_max(pairwise_scores, axis=1)
            return tf.math.divide_no_nan(
                tf.reduce_sum(ref_pose_scores * active_refs),
                tf.reduce_sum(active_refs),
            )

        return tf.cond(
            tf.logical_and(tf.shape(poses)[0] > 0, tf.shape(poses_ref)[0] > 0),
            compute_score,
            lambda: tf.constant(0.0, dtype=tf.float32),
        )

    return tf.map_fn(batch_loop, (predictions, targets_tensor), fn_output_signature=tf.float32)
