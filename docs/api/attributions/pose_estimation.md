# Pose estimation with Xplique

## Which kind of tasks are supported by Xplique?

With the [operator's api](api_attributions.md#tasks-and-operator) you can treat many different problems with Xplique. There is one operator for each task.

| Task and Documentation link                        | `operator` parameter value <br/> from `xplique.Tasks` Enum  | Tutorial link |
| :------------------------------------------------- | :---------------------------------------------------------- | :------------ |
| [Classification](classification.md)               | `CLASSIFICATION`        | <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1XproaVxXjO9nrBSyyy7BuKJ1vy21iHs2) </sub> |
| [Object Detection](object_detection.md)           | `OBJECT_DETECTION`      | <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1X3Yq7BduMKqTA0XEheoVIpOo3IvOrzWL) </sub> |
| **Pose Estimation**                                | `POSE_ESTIMATION`       | — |
| [Regression](regression.md)                       | `REGRESSION`            | <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1pjDJmAa9oeSquYtbYh6tksU6eTmObIcq) </sub> |
| [Semantic Segmentation](semantic_segmentation.md) | `SEMANTIC_SEGMENTATION` | <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1AHg7KO1fCOX5nZLGZfxkZ2-DLPPdSfbX) </sub> |

!!!info
    They all share the [API for Xplique attribution methods](api_attributions.md).


## Simple example

```python
import xplique
import tensorflow as tf
from xplique.attributions import Rise
from xplique.metrics import Deletion
from xplique.utils_functions import select_keypoints

# load images and a pose model returning (N, M_pred, 5 + 3 * K) tensors
# ...

predictions = model(images)
explainer = Rise(model, operator=xplique.Tasks.POSE_ESTIMATION, nb_samples=1000)

# explain the first detected person in the first image
reference_pose = predictions[:1, 0, :]  # shape (1, 5 + 3 * K)
full_pose_map = explainer(images[:1], reference_pose)

# explain only the left wrist (COCO keypoint index 9) while keeping the person bbox for OKS scale
wrist_target = select_keypoints(reference_pose, keypoint_indices=9)
wrist_map = explainer(images[:1], wrist_target)

# evaluate faithfulness using Deletion with the same pose operator
deletion = Deletion(model, images[:1], reference_pose, operator=xplique.Tasks.POSE_ESTIMATION)
score = deletion(full_pose_map)
```


## The `operator`

### How to specify it

Specify the pose estimation task via the `operator` parameter using either a string or `xplique.Tasks`:

```python
Method(model, operator="pose estimation")
# or
Method(model, operator=xplique.Tasks.POSE_ESTIMATION)
```

### The computation

The pose estimation operator combines **Object Keypoint Similarity (OKS)** (from COCO keypoint evaluation and OKS-based pose losses such as YOLO-Pose[^1]) with **D-RISE-style multi-instance matching**[^2]:

- **Multi-person matching**: Multi-person pose detectors predict an unordered, variable number of person instances under perturbation. For each active reference pose $r$ (having at least one keypoint with $v_{r,k} > \text{visibility\_threshold}$), the operator selects the predicted pose $\hat{r}$ with the largest pairwise similarity score, then averages over active reference poses in the image. Reference poses with no active keypoints are dropped from the average (rather than contributing `0.0`) so that occluded or masked-out secondary poses do not dilute the active poses' score.
- **Pairwise pose similarity**:

$$
\text{pose\_score}(\hat{r}, r) = \underbrace{\frac{\sum_{k=1}^{K} m_{r,k} \, w_{\hat{r},k} \, \text{sim}_k(\hat{p}_k, p_{r,k})}{\sum_{k=1}^{K} m_{r,k}}}_{\text{masked keypoint similarity}} \times \underbrace{c_{\text{det}}}_{\text{instance conf.}} \times \underbrace{\text{IoU}_{\text{box}}}_{\text{optional}}
$$

where:

- $m_{r,k} = \mathbb{I}(v_{r,k} > \text{visibility\_threshold})$ selects active reference keypoints (default threshold `0.0`).
- $w_{\hat{r},k}$ is the predicted keypoint confidence $\hat{q}_k$ when `include_keypoint_confidence=True`, or $1$ otherwise.
- $\text{sim}_k$ defaults to the COCO OKS kernel:

$$
\text{OKS}_k = \exp\!\left(-\frac{(\hat{x}_k - x_{r,k})^2 + (\hat{y}_k - y_{r,k})^2}{2 \, (2\sigma_k)^2 \, (A_r + \varepsilon)}\right)
$$

- $\sigma_k$ defaults to the 17 COCO standard deviations (`COCO_SIGMAS`) when $K = 17$, and uniform $1 / K$ for other keypoint counts. Custom per-keypoint sigmas can be passed via `sigmas`.
- $A_r = \text{area\_scale} \times w_r \times h_r$ is the reference object scale area.

!!!note "Default `area_scale = 0.53`"
    In COCO evaluation (`pycocotools` / `xtcocotools`), OKS scales distances by the person's segmentation mask area rather than the raw bounding box. When only bounding boxes are available, COCO approximates mask area as `0.53 * bbox_width * bbox_height`. Xplique defaults to `area_scale=0.53` (`DEFAULT_AREA_SCALE`) to stay consistent with COCO evaluation. For raw bounding-box scaling (as used in Ultralytics `KeypointLoss` or non-human skeletons such as hands/objects), pass `area_scale=1.0`.

### Black-box vs. gradient-based behavior

- **Perturbation-based methods** (`Rise`, `Occlusion`, `SobolAttributionMethod`, `HsicAttributionMethod`) and **fidelity metrics** (`Deletion`, `Insertion`, `MuFidelity`) work with both full and pure-OKS variants, including post-NMS predictions.
- **Gradient-based methods** require a differentiable prediction path connected to the inputs (e.g., pre-NMS outputs or differentiable soft-argmax decoding in an adapter):
  - **Important mathematical property**: pure OKS (`Tasks.POSE_ESTIMATION_KEYPOINTS`) has a smooth global maximum at zero keypoint displacement ($d_k = 0$), so its first derivative with respect to predicted coordinates is **identically zero** at the unperturbed prediction.
  - Consequently, single-point gradient explainers (`Saliency`, `GradientInput`, `GuidedBackprop`, `DeconvNet`) evaluated on the unperturbed prediction receive zero gradients from pure OKS, and receive confidence gradients ($\nabla_x \hat{c}, \nabla_x \hat{q}_k$) when confidence terms are enabled (`Tasks.POSE_ESTIMATION` or `Tasks.POSE_ESTIMATION_KEYPOINTS_PROBA`).
  - **Path and variance gradient methods** (`IntegratedGradients`—analogous to PoseIG[^3]—as well as `SquareGrad` and `VarGrad`) evaluate gradients at displaced inputs along the baseline path or perturbations and therefore capture coordinate localization sensitivity with pure OKS.
  - Note: `GradCAM` currently applies a dot product directly to model outputs rather than invoking custom task operators.


## Model's output

`pose_estimation_operator` expects `model(inputs)` to return a `(N, M_pred, 5 + 3 * K)` tensor where each row encodes:

```text
[x1, y1, x2, y2, det_conf, kpt_0_x, kpt_0_y, kpt_0_c, ..., kpt_{K-1}_x, kpt_{K-1}_y, kpt_{K-1}_c]
```

- `x1, y1, x2, y2`: bounding box in XYXY format (pixel or normalized coordinates, consistent with `targets`).
- `det_conf`: instance detection confidence in `[0, 1]`.
- `kpt_k_x, kpt_k_y, kpt_k_c`: keypoint $k$ coordinates and predicted confidence in `[0, 1]`.

All-zero rows are ignored as padding to accommodate variable detection counts across images in a batch. If an image has no valid predictions, no valid references, or no visible reference keypoints, its score is `0.0`.

### Single-person and heatmap models (adapters)

- **Single-person coordinate models** (e.g., MoveNet SinglePose): output `(N, 1, 5 + 3 * K)` with `det_conf = 1.0` and either the image/crop box (`[0, 0, W, H]` or `[0, 0, 1, 1]`) or `[0, 0, 0, 0]` (the operator falls back to the enclosing box of visible reference keypoints when the reference bbox area is zero; keep `include_box_iou=False` in this case because zero-area boxes always yield `0.0` IoU).
- **Multi-person PyTorch detectors** (e.g., Ultralytics YOLO11-pose, Torchvision Keypoint R-CNN, YOLO-NAS-Pose): wrap the model in a thin adapter returning padded `(N, M_pred, 5 + 3 * K)` tensors and bridge it with [`TorchWrapper`](pytorch.md). Use raw pre-NMS outputs when gradients are needed.
- **Top-down heatmap / SimCC models** (e.g., HuggingFace ViTPose, MMPose RTMPose): either decode heatmaps/SimCC to `(N, 1, 5 + 3 * K)` inside an adapter (using differentiable soft-argmax if gradients are required), or pass NHWC heatmaps `(N, H_hm, W_hm, K)` directly to [`Tasks.SEMANTIC_SEGMENTATION`](semantic_segmentation.md) with a peak/Gaussian keypoint target mask.


## The `targets` parameter

Each target pose uses the exact same `5 + 3 * K` encoding as `model(inputs)`:

- Shape `(N, 5 + 3 * K)` to explain one reference pose per input image.
- Shape `(N, M_ref, 5 + 3 * K)` to explain a group of reference poses simultaneously (returns the attribution of their mean best-match score).

Select reference poses once on the unperturbed inputs and keep them fixed throughout attribution.

### Explaining a single keypoint or limb group

Use `xplique.utils_functions.select_keypoints` to zero out unselected keypoint visibility entries while keeping the person's bounding box intact for OKS scale normalization (when a reference pose has a missing/zero box such as `[0, 0, 0, 0]`, `select_keypoints` first fills its bounding box with the enclosing box of all visible keypoints before masking so that scale remains anchored to the full person):

```python
from xplique.utils_functions import select_keypoints

# Single keypoint (e.g., COCO index 9 = left wrist)
left_wrist_target = select_keypoints(reference_poses, 9)

# Limb group (e.g., COCO indices [6, 8, 10] = right shoulder, elbow, wrist)
right_arm_target = select_keypoints(reference_poses, [6, 8, 10])
```


## Operator variants and customization

Xplique provides three presets in `xplique.Tasks`:

- `"pose estimation"` (`Tasks.POSE_ESTIMATION`): full pose similarity (`OKS * kpt_conf * det_conf`).
- `"pose estimation keypoints"` (`Tasks.POSE_ESTIMATION_KEYPOINTS`): pure OKS localization (`OKS`).
- `"pose estimation keypoints proba"` (`Tasks.POSE_ESTIMATION_KEYPOINTS_PROBA`): keypoint localization weighted by keypoint confidence (`OKS * kpt_conf`), ignoring instance box confidence.

For custom `sigmas`, raw bbox area (`area_scale=1.0`), joint bounding-box IoU (`include_box_iou=True`), or a custom `keypoint_similarity_fn`:

```python
from xplique.attributions import Rise
from xplique.commons.operators import pose_estimation_operator

custom_operator = lambda model, inputs, targets: pose_estimation_operator(
    model,
    inputs,
    targets,
    area_scale=1.0,
    include_box_iou=True,
)

explainer = Rise(model, operator=custom_operator)
```

[^1]: Maji et al., *YOLO-Pose: Enhancing YOLO for Multi Person Pose Estimation Using Object Keypoint Similarity Loss* (CVPRW 2022).
[^2]: Petsiuk et al., *Black-box Explanation of Object Detectors via Saliency Maps* (CVPRW 2021).
[^3]: He et al., *Analyzing and Diagnosing Pose Estimation with Attributions* (CVPR 2023).
