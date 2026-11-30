<div align="center">
    <img src="./assets/banner.png" width="75%" alt="Xplique banner" align="center" />
</div>
<br>

<div align="center">
    <a href="#">
        <img src="https://img.shields.io/badge/Python-3.10, 3.11, 3.12, 3.13-efefef">
    </a>
    <a href="#">
        <img src="https://img.shields.io/badge/Tensorflow-2.18, 2.19, 2.20-00008b">
    </a>
    <a href="https://github.com/deel-ai/xplique/actions/workflows/python-lints.yml">
        <img alt="PyLint" src="https://github.com/deel-ai/xplique/actions/workflows/python-lints.yml/badge.svg">
    </a>
    <a href="https://github.com/deel-ai/xplique/actions/workflows/python-tests.yml">
        <img alt="Tests" src="https://github.com/deel-ai/xplique/actions/workflows/python-tests.yml/badge.svg">
    </a>
    <a href="https://github.com/deel-ai/xplique/actions/workflows/python-publish.yml">
        <img alt="Pypi" src="https://github.com/deel-ai/xplique/actions/workflows/python-publish.yml/badge.svg">
    </a>
    <a href="https://pepy.tech/project/xplique">
        <img alt="Pepy" src="https://static.pepy.tech/badge/xplique">
    </a>
    <a href="#">
        <img src="https://img.shields.io/badge/License-MIT-efefef">
    </a>
</div>
<br>

<div class="central">
    🦊 <b>Xplique</b> (pronounced <i>\ɛks.plik\</i>) is a Python toolkit dedicated to explainability. The goal of this library is to gather the state of the art of Explainable AI to help you understand your complex neural network models. Originally built for Tensorflow's model it also works for PyTorch models partially.

  <br>
  <a href="https://deel-ai.github.io/xplique/">📘 <strong>Explore Xplique docs</strong></a>
    |
  <a href="./tutorials/"><strong>Explore Xplique tutorials</strong> 🔥</a>
  <br>
  <br>
  <a href="api/attributions/api_attributions/">Attributions</a>
  ·
  <a href="api/concepts/cav/">Concept</a>
  ·
  <a href="api/feature_viz/feature_viz/">Feature Visualization</a>
  ·
  <a href="api/attributions/metrics/api_metrics/">Metrics</a>
  .
  <a href="api/example_based/api_example_based/">Example-based</a>
</div>

!!! info "What's new in v2.0"
    Holistic CRAFT can extract, attribute, and localize concepts (`attribute_concepts_to_inputs`) across classification and object detection models through `HolisticCraftTf` and `HolisticCraftTorch`. The 2.0 series also introduces framework-specific latent extractors, `LayeredModelExtractorBuilder`, `PartialExplainer`, and `EncodedData`, and supports Python 3.10-3.13, TensorFlow 2.18-2.20, and optional PyTorch 2.5-2.10. The optional [`xplique-adapters`](https://github.com/deel-ai/xplique-adapters) companion package is available on PyPI for detector-specific pixel attribution and concept explanations.

The library is composed of several modules, the _Attributions Methods_ module implements various methods (e.g Saliency, Grad-CAM, FEM, Integrated-Gradients...), with explanations, examples and links to official papers.
The _Feature Visualization_ module allows to see how neural networks build their understanding of images by finding inputs that maximize neurons, channels, layers or compositions of these elements.
The _Concepts_ module allows you to extract human concepts from a model and to test their usefulness with respect to a class. Holistic CRAFT extends concept extraction to full activation maps, including object detection models.
Finally, the _Metrics_ module covers the current metrics used in explainability. Used in conjunction with the _Attribution Methods_ module, it allows you to test the different methods or evaluate the explanations of a model. The _Example-based_ module explains predictions by retrieving relevant examples from a dataset.

<p align="center" width="100%">
    <img width="95%" src="./assets/modules.png">
</p>

<br>

## 🔥 Tutorials

??? example "We propose some Hands-on tutorials to get familiar with the library and its api"

    - [**Attribution Methods**: Getting started](https://colab.research.google.com/drive/1XproaVxXjO9nrBSyyy7BuKJ1vy21iHs2) <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1XproaVxXjO9nrBSyyy7BuKJ1vy21iHs2) </sub>

    <p align="center" width="100%">
        <a href="https://colab.research.google.com/drive/1XproaVxXjO9nrBSyyy7BuKJ1vy21iHs2">
            <img width="95%" src="assets/attributions.jpeg">
        </a>
    </p>

    - [**Attribution Methods**: Sanity checks paper](https://colab.research.google.com/drive/1uJOmAg6RjlOIJj6SWN9sYRamBdHAuyaS) <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1uJOmAg6RjlOIJj6SWN9sYRamBdHAuyaS) </sub>
    - [**Attribution Methods**: Tabular data and Regression](https://colab.research.google.com/drive/1pjDJmAa9oeSquYtbYh6tksU6eTmObIcq) <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1pjDJmAa9oeSquYtbYh6tksU6eTmObIcq) </sub>
    - [**Attribution Methods**: Object Detection](https://colab.research.google.com/drive/1X3Yq7BduMKqTA0XEheoVIpOo3IvOrzWL) <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1X3Yq7BduMKqTA0XEheoVIpOo3IvOrzWL) </sub>
    - [**Attribution Methods**: Object Detection on YOLO with adapters (PyTorch)](https://colab.research.google.com/drive/1c4yeQfmjE6-LNg9dFYyWCxqbfiGpcomM) <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1c4yeQfmjE6-LNg9dFYyWCxqbfiGpcomM) </sub>
    - [**Attribution Methods**: Semantic Segmentation](https://colab.research.google.com/drive/1AHg7KO1fCOX5nZLGZfxkZ2-DLPPdSfbX) <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1AHg7KO1fCOX5nZLGZfxkZ2-DLPPdSfbX) </sub>
    - [**FORGRad**: Gradient strikes back with FORGrad](https://colab.research.google.com/drive/1ibLzn7r9QQIEmZxApObowzx8n9ukinYB) <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1ibLzn7r9QQIEmZxApObowzx8n9ukinYB) </sub>
    - [**Attribution Methods**: Metrics](https://colab.research.google.com/drive/1WEpVpFSq-oL1Ejugr8Ojb3tcbqXIOPBg) <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1WEpVpFSq-oL1Ejugr8Ojb3tcbqXIOPBg) </sub>
    - [**Attribution Methods**: Complexity Metrics](https://colab.research.google.com/drive/13boAsXGVKS0LaNzslOdjSkYIrpBJdh7K) <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/13boAsXGVKS0LaNzslOdjSkYIrpBJdh7K) </sub>
    - [**Attribution Methods**: Randomization Metrics](https://colab.research.google.com/drive/13lNkZqKajRJ63XllkQddgrPOYF1Xv9-Y) <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/13lNkZqKajRJ63XllkQddgrPOYF1Xv9-Y) </sub>
    - [**Attribution Methods**: Average Drop/Increase/Gain Fidelity Metrics](https://colab.research.google.com/drive/1nGP13qiQrsJMBx8TXgA69D-5ALoP3l9p) <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1nGP13qiQrsJMBx8TXgA69D-5ALoP3l9p) </sub>

    <p align="center" width="100%">
        <a href="https://colab.research.google.com/drive/1WEpVpFSq-oL1Ejugr8Ojb3tcbqXIOPBg">
            <img width="95%" src="assets/metrics.jpeg">
        </a>
    </p>

    - [**PyTorch models**: Getting started](https://colab.research.google.com/drive/1bMlO29_0K3YnTQBbbyKQyRfo8YjvDbhe)<sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1bMlO29_0K3YnTQBbbyKQyRfo8YjvDbhe) </sub>

    - [**Concepts Methods**: Testing with Concept Activation Vectors](https://colab.research.google.com/drive/1iuEz46ZjgG97vTBH8p-vod3y14UETvVE) <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1iuEz46ZjgG97vTBH8p-vod3y14UETvVE) </sub>

    <p align="center" width="100%">
        <a href="https://colab.research.google.com/drive/1iuEz46ZjgG97vTBH8p-vod3y14UETvVE">
            <img width="95%" src="assets/concepts.jpeg">
        </a>
    </p>

    - [**Concepts Methods**: CRAFT: Getting started on Tensorflow](https://colab.research.google.com/drive/1jmyhb89Bdz7H4G2KfK8uEVbSC-C_aht_)
    <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1jmyhb89Bdz7H4G2KfK8uEVbSC-C_aht_) </sub>
    - [**Concepts Methods**: CRAFT: Getting started on Pytorch](https://colab.research.google.com/drive/16Jn2pQy4gi2qQYZFnuW6ZNtVAYiNyJHO)
    <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/16Jn2pQy4gi2qQYZFnuW6ZNtVAYiNyJHO) </sub>
    - [**Concepts Methods**: Holistic CRAFT concept localization (TensorFlow)](https://colab.research.google.com/drive/19eg2uU95A_LW1hQ1ENrhGI41lLK35UHu) <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/19eg2uU95A_LW1hQ1ENrhGI41lLK35UHu) </sub>
    - [**Concepts Methods**: Holistic CRAFT for Object Detection on DETR (PyTorch)](https://colab.research.google.com/drive/1_6NiU5eCjtwCbLz_HfJrCnHM-qC1iVos) <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1_6NiU5eCjtwCbLz_HfJrCnHM-qC1iVos) </sub>

    <p align="center" width="100%">
        <a href="https://colab.research.google.com/drive/1jmyhb89Bdz7H4G2KfK8uEVbSC-C_aht_">
            <img width="95%" src="./assets/craft.jpeg">
        </a>
    </p>

    - [**Feature Visualization**: Getting started](https://colab.research.google.com/drive/1st43K9AH-UL4eZM1S4QdyrOi7Epa5K8v) <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1st43K9AH-UL4eZM1S4QdyrOi7Epa5K8v) </sub>

    <p align="center" width="100%">
        <a href="https://colab.research.google.com/drive/1st43K9AH-UL4eZM1S4QdyrOi7Epa5K8v">
            <img width="95%" src="assets/feature_viz.jpeg">
        </a>
    </p>
    - [**Modern Feature Visualization with MaCo**: Getting started](https://colab.research.google.com/drive/1l0kag1o-qMY4NCbWuAwnuzkzd9sf92ic) <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1l0kag1o-qMY4NCbWuAwnuzkzd9sf92ic) </sub>
    - [**Example-based Methods**: Getting started](https://colab.research.google.com/drive/1gA7mhWhWzdKholZWkTvAg4FzFnzS8NHF) <sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1gA7mhWhWzdKholZWkTvAg4FzFnzS8NHF) </sub>

    You can find a certain number of [**other practical tutorials just here**](tutorials.md). This section is actively developed and more contents will be
    included. We will try to cover all the possible usage of the library, feel free to contact us if you have any suggestions or recommendations towards tutorials you would like to see.


## 🚀 Quick Start

Xplique supports Python 3.10 through 3.13. Installation includes TensorFlow, NumPy, and other
runtime dependencies:

```bash
pip install xplique
```

Install the optional PyTorch dependencies for PyTorch models and concept methods:

```bash
pip install "xplique[torch]"
```

Now that Xplique is installed, here are some basic examples of what you can do with the available modules.

??? example "Attributions Methods"
    Let's start with a simple example, by computing Grad-CAM for several images (or a complete dataset) on a trained model.

    ```python
    from xplique.attributions import GradCAM

    # load images, labels and model
    # ...

    explainer = GradCAM(model)
    explanations = explainer.explain(images, labels)
    # or just `explainer(images, labels)`
    ```

    All attributions methods share a common API described [in the attributions API documentation](api/attributions/api_attributions.md).

??? example "Attributions Metrics"

    In order to measure if the explanations provided by our method are faithful (it reflects well the functioning of the model) we can use a fidelity metric such as Deletion

    ```python
    from xplique.attributions import GradCAM
    from xplique.metrics import Deletion

    # load images, labels and model
    # ...

    explainer = GradCAM(model)
    explanations = explainer(inputs, labels)
    metric = Deletion(model, inputs, labels)

    score_grad_cam = metric(explanations)
    ```

    All attributions metrics share a common API. You can find out more about it [here](api/attributions/metrics/api_metrics.md).

??? example "Concepts Extraction"

    ### CAV

    Concerning the concept-based methods, we can for example extract a concept vector from a layer of a model. In order to do this, we use two datasets, one containing inputs containing the concept: `positive_samples`, the other containing other entries which do not contain the concept: `negative_samples`.

    ```python
    from xplique.concepts import Cav

    # load a model, samples that contain a concept
    # (positive) and samples who don't (negative)
    # ...

    extractor = Cav(model, 'mixed3')
    concept_vector = extractor(positive_samples,
                            negative_samples)
    ```

    More information on CAV [here](api/concepts/cav.md) and on TCAV [here](api/concepts/tcav.md).

    ### CRAFT

    Use Craft to investigate a single class.

    ```python
    from xplique.concepts import CraftTf as Craft

    # Cut the model in two parts: g and h
    # Create a Craft concept extractor from these 2 models
    craft = Craft(input_to_latent_model = g,
                latent_to_logit_model = h)

    # Use Craft to compute the concepts for a specific class
    craft.fit(images_preprocessed, class_id=rabbit_class_id)

    # Compute Sobol indices to understand which concept matters
    importances = craft.estimate_importance()

    # Display those concepts by showing the 10 best crops for each concept
    craft.plot_concepts_crops(nb_crops=10)

    ```

    More information in the [CRAFT documentation](api/concepts/craft.md).

    ### Holistic CRAFT

    Holistic CRAFT works directly with full activation maps and can be used with classification models through the built-in layered extractor. Detector-specific extractors are provided by the optional [`xplique-adapters`](https://github.com/deel-ai/xplique-adapters) package.

    ```python
    from xplique.concepts import HolisticCraftTf
    from xplique.concepts.tf.layered_model_latent_extractor import LayeredModelExtractorBuilder

    latent_extractor = LayeredModelExtractorBuilder.build(
        model,
        split_layer=-3,
        batch_size=8,
    )
    craft = HolisticCraftTf(latent_extractor, number_of_concepts=10)
    craft.fit(images)
    ```

    For object detection, install the extra for your model ecosystem:

    ```bash
    pip install "xplique-adapters[torchvision]"  # RetinaNet, FCOS, Faster R-CNN, SSD
    pip install "xplique-adapters[yolo]"        # Ultralytics YOLO 11 / YOLO 26
    pip install "xplique-adapters[detr]"        # HuggingFace DETR
    pip install "xplique-adapters[retinanet]"   # TensorFlow / KerasCV RetinaNet
    ```

    Adapters 0.1.0 require Xplique >=2.0.0 and Python 3.10-3.13. Their PyTorch extra
    requires PyTorch >=2.6; HuggingFace DETR requires >=2.7 and Transformers 5.x.
    See the [adapter integration guide](api/attributions/object_detection_adapters.md).

    ```python
    import torch
    from torchvision.models.detection import retinanet_resnet50_fpn
    from xplique.concepts import HolisticCraftTorch
    from xplique_adapters.concepts.torch.latent_data_retinanet import RetinaNetExtractorBuilder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = retinanet_resnet50_fpn(weights="DEFAULT").eval()
    latent_extractor = RetinaNetExtractorBuilder.build(
        model,
        device=device,
        nb_classes=91,
        extraction_location="resnet",
        extraction_layer=-1,
    )
    craft = HolisticCraftTorch(latent_extractor, number_of_concepts=10, device=device)
    # images: model-ready float32 tensors shaped (N, C, H, W), in [0, 1].
    craft.fit(images, class_id=1)  # COCO person; fitting stores this as metadata.
    ```


??? example "Feature Visualization"

    Finally, in order to find an image that maximizes a neuron and at the same time a layer, we build two objectives that we combine together. We then call the optimizer which returns our images

    ```python
    from xplique.features_visualizations import Objective
    from xplique.features_visualizations import optimize

    # load a model...

    neuron_obj = Objective.neuron(model, "logits", 200)
    channel_obj = Objective.layer(model, "mixed3", 10)

    obj = neuron_obj + 2.0 * channel_obj
    images, obj_names = optimize(obj)
    ```

    Want to know more ? Check the Feature Viz [documentation](api/feature_viz/feature_viz.md)

??? example "PyTorch with Xplique"

    Even though the library was mainly designed to be a Tensorflow toolbox we have been working on a very practical wrapper to facilitate the integration of your PyTorch models into Xplique's framework!

    ```python
    import torch

    from xplique.wrappers import TorchWrapper
    from xplique.attributions import Saliency
    from xplique.metrics import Deletion

    # load images, targets and model
    # ...

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    wrapped_model = TorchWrapper(torch_model, device)

    explainer = Saliency(wrapped_model)
    explanations = explainer(inputs, targets)

    metric = Deletion(wrapped_model, inputs, targets)
    score_saliency = metric(explanations)
    ```

    Want to know more ? Check the [PyTorch documentation](api/attributions/pytorch.md).

## 📦 What's Included

There are 5 modules in Xplique: [Attribution methods](api/attributions/api_attributions.md), [Attribution metrics](api/attributions/metrics/api_metrics.md), [Concepts](api/concepts/cav.md), [Feature visualization](api/feature_viz/feature_viz.md), and [Example-based methods](api/example_based/api_example_based.md). In particular, the attribution methods module supports a huge diversity of tasks: [Classification](api/attributions/classification.md), [Regression](api/attributions/regression.md), [Object Detection](api/attributions/object_detection.md), and [Semantic Segmentation](api/attributions/semantic_segmentation.md). For diverse data types: [Images, Time Series, and Tabular data](api/attributions/api_attributions.md). Holistic CRAFT additionally supports concept-based explanations for object detection models. The methods compatible with such task and methods compatible with TensorFlow or PyTorch are highlighted in the following table:

??? abstract "Table of attributions available"

    | **Attribution Method** | Type of Model            | Source                                    | Images                    | Time Series and Tabular Data | Tutorial |
    | :--------------------- | :----------------------- | :---------------------------------------- | :-----------------------: | :--------------------------: | :------: |
    | Deconvolution          | TF                       | [Paper](https://arxiv.org/abs/1311.2901)  | C:✔️<br/>OD:❌<br/>SS:❌ | C:✔️<br/>R:✔️  | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/19eB3uwAtCKZgkoWtMzrF0LTJ-htF_KE7) |
    | FEM                    | TF                       | [Paper](https://hal.science/hal-02963298/document) | C:✔️<br/>OD:❌<br/>SS:❌ | ❌             | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://drive.google.com/file/d/1fghFJylXtM18VCxoqYbOhvkXLUPHalBf/view?usp=sharing) |
    | Grad-CAM               | TF                       | [Paper](https://arxiv.org/abs/1610.02391) | C:✔️<br/>OD:❌<br/>SS:❌ | ❌             | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1nsB7xdQbU0zeYQ1-aB_D-M67-RAnvt4X) |
    | Grad-CAM++             | TF                       | [Paper](https://arxiv.org/abs/1710.11063) | C:✔️<br/>OD:❌<br/>SS:❌ | ❌             | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1nsB7xdQbU0zeYQ1-aB_D-M67-RAnvt4X) |
    | Gradient Input         | TF, PyTorch**            | [Paper](https://arxiv.org/abs/1704.02685) | C:✔️<br/>OD:✔️<br/>SS:✔️ | C:✔️<br/>R:✔️  | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/19eB3uwAtCKZgkoWtMzrF0LTJ-htF_KE7) |
    | Guided Backprop        | TF                       | [Paper](https://arxiv.org/abs/1412.6806)  | C:✔️<br/>OD:❌<br/>SS:❌ | C:✔️<br/>R:✔️  | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/19eB3uwAtCKZgkoWtMzrF0LTJ-htF_KE7) |
    | Integrated Gradients   | TF, PyTorch**            | [Paper](https://arxiv.org/abs/1703.01365) | C:✔️<br/>OD:✔️<br/>SS:✔️ | C:✔️<br/>R:✔️  | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1UXJYVebDVIrkTOaOl-Zk6pHG3LWkPcLo) |
    | Kernel SHAP            | TF, PyTorch**, Callable* | [Paper](https://arxiv.org/abs/1705.07874) | C:✔️<br/>OD:✔️<br/>SS:✔️ | C:✔️<br/>R:✔️  | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1frholXRE4XQQ3W5yZuPQ2-xqc-LTczfT) |
    | Lime                   | TF, PyTorch**, Callable* | [Paper](https://arxiv.org/abs/1602.04938) | C:✔️<br/>OD:✔️<br/>SS:✔️ | C:✔️<br/>R:✔️  | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1frholXRE4XQQ3W5yZuPQ2-xqc-LTczfT) |
    | Occlusion              | TF, PyTorch**, Callable* | [Paper](https://arxiv.org/abs/1311.2901)  | C:✔️<br/>OD:✔️<br/>SS:✔️ | C:✔️<br/>R:✔️  | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/15xmmlxQkNqNuXgHO51eKogXvLgs-sG4q) |
    | Rise                   | TF, PyTorch**, Callable* | [Paper](https://arxiv.org/abs/1806.07421) | C:✔️<br/>OD:✔️<br/>SS:✔️ | C:✔️<br/>R:✔️  | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1icu2b1JGfpTRa-ic8tBSXnqqfuCGW2mO) |
    | Saliency               | TF, PyTorch**            | [Paper](https://arxiv.org/abs/1312.6034)  | C:✔️<br/>OD:✔️<br/>SS:✔️ | C:✔️<br/>R:✔️  | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/19eB3uwAtCKZgkoWtMzrF0LTJ-htF_KE7) |
    | SmoothGrad             | TF, PyTorch**            | [Paper](https://arxiv.org/abs/1706.03825) | C:✔️<br/>OD:✔️<br/>SS:✔️ | C:✔️<br/>R:✔️  | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/12-tlM_TdZ12oc5lNL2S2g-hcMJV8tZUD) |
    | SquareGrad             | TF, PyTorch**            | [Paper](https://arxiv.org/abs/1806.10758) | C:✔️<br/>OD:✔️<br/>SS:✔️ | C:✔️<br/>R:✔️  | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/12-tlM_TdZ12oc5lNL2S2g-hcMJV8tZUD) |
    | VarGrad                | TF, PyTorch**            | [Paper](https://arxiv.org/abs/1810.03292) | C:✔️<br/>OD:✔️<br/>SS:✔️ | C:✔️<br/>R:✔️  | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/12-tlM_TdZ12oc5lNL2S2g-hcMJV8tZUD) |
    | Sobol Attribution      | TF, PyTorch**            | [Paper](https://arxiv.org/abs/2111.04138) | C:✔️<br/>OD:✔️<br/>SS:✔️ | 🔵             | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1XproaVxXjO9nrBSyyy7BuKJ1vy21iHs2) |
    | Hsic Attribution       | TF, PyTorch**            | [Paper](https://arxiv.org/abs/2206.06219) | C:✔️<br/>OD:✔️<br/>SS:✔️ | 🔵             | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1XproaVxXjO9nrBSyyy7BuKJ1vy21iHs2) |
    | FORGrad enhancement    | TF, PyTorch**            | [Paper](https://arxiv.org/abs/2307.09591) | C:✔️<br/>OD:✔️<br/>SS:✔️ | ❌             | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1ibLzn7r9QQIEmZxApObowzx8n9ukinYB) |

    TF : Tensorflow compatible

    C : [Classification](api/attributions/classification.md) | R : [Regression](api/attributions/regression.md) |
    OD : [Object Detection](api/attributions/object_detection.md) | SS : [Semantic Segmentation](api/attributions/semantic_segmentation.md)

    \* : See the [Callable documentation](api/attributions/callable.md)

    ** : See the [Xplique for PyTorch documentation](api/attributions/pytorch.md), and the [**PyTorch models**: Getting started](https://colab.research.google.com/drive/1bMlO29_0K3YnTQBbbyKQyRfo8YjvDbhe) notebook.

    ✔️ : Supported by Xplique | ❌ : Not applicable | 🔵 : Work in Progress


??? abstract "Table of attribution's metric available"

    | **Attribution Metrics** | Type of Model | Property         | Source                                    |
    | :---------------------- | :------------ | :--------------- | :---------------------------------------- |
    | MuFidelity              | TF, PyTorch** | Fidelity         | [Paper](https://arxiv.org/abs/2005.00631) |
    | Deletion                | TF, PyTorch** | Fidelity         | [Paper](https://arxiv.org/abs/1806.07421) |
    | Insertion               | TF, PyTorch** | Fidelity         | [Paper](https://arxiv.org/abs/1806.07421) |
    | AverageDropMetric       | TF, PyTorch** | Fidelity         | [Paper](https://arxiv.org/abs/1710.11063) |
    | AverageIncreaseMetric   | TF, PyTorch** | Fidelity         | [Paper](https://arxiv.org/abs/1710.11063) |
    | AverageGainMetric       | TF, PyTorch** | Fidelity         | [Paper](https://arxiv.org/abs/2301.07002) |
    | Average Stability       | TF, PyTorch** | Stability        | [Paper](https://arxiv.org/abs/2005.00631) |
    | MeGe                    | TF, PyTorch** | Representativity | [Paper](https://arxiv.org/abs/2009.04521) |
    | ReCo                    | TF, PyTorch** | Consistency      | [Paper](https://arxiv.org/abs/2009.04521) |
    | Complexity              | TF, PyTorch** | Complexity       | [Paper](https://arxiv.org/abs/2005.00631) |
    | Sparseness              | TF, PyTorch** | Complexity       | [Paper](https://proceedings.mlr.press/v119/chalasani20a.html) |
    | RandomLogitMetric       | TF, PyTorch** | Randomization    | [Paper](https://arxiv.org/abs/1810.03292) |
    | ModelRandomizationMetric| TF, PyTorch** | Randomization    | [Paper](https://arxiv.org/abs/1810.03292) |

    TF : Tensorflow compatible

    ** : See the [Xplique for PyTorch documentation](api/attributions/pytorch.md), and the [**PyTorch models**: Getting started](https://colab.research.google.com/drive/1bMlO29_0K3YnTQBbbyKQyRfo8YjvDbhe) notebook.

??? abstract "Table of concept methods available"

    | **Concepts method**             | Type of Model | Source                                        | Tutorial       |
    | :------------------------------ | :------------ | :-------------------------------------------- | :------------  |
    | Concept Activation Vector (CAV) | TF            | [Paper](https://arxiv.org/pdf/1711.11279.pdf) | |
    | Testing CAV (TCAV)              | TF            | [Paper](https://arxiv.org/pdf/1711.11279.pdf) | |
    | CRAFT Tensorflow | TF | [Paper](https://arxiv.org/pdf/2211.10154.pdf) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1jmyhb89Bdz7H4G2KfK8uEVbSC-C_aht_) |
    | CRAFT PyTorch  | PyTorch** | [Paper](https://arxiv.org/pdf/2211.10154.pdf) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/16Jn2pQy4gi2qQYZFnuW6ZNtVAYiNyJHO) |
    | Holistic CRAFT TensorFlow | TF | [Holistic paper](https://arxiv.org/pdf/2306.07304.pdf) | [Documentation](api/concepts/holistic_craft.md) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/19eg2uU95A_LW1hQ1ENrhGI41lLK35UHu) |
    | Holistic CRAFT PyTorch | PyTorch** | [Holistic paper](https://arxiv.org/pdf/2306.07304.pdf) | [Documentation](api/concepts/holistic_craft.md) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1_6NiU5eCjtwCbLz_HfJrCnHM-qC1iVos) |
    | (WIP) Robust TCAV               |               | | |
    | (WIP) Automatic Concept Extraction (ACE)        | | |
    TF : Tensorflow compatible

    ** : See the [Xplique for PyTorch documentation](api/attributions/pytorch.md), and the [**PyTorch's model**: Getting started](https://colab.research.google.com/drive/1bMlO29_0K3YnTQBbbyKQyRfo8YjvDbhe)<sub> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1bMlO29_0K3YnTQBbbyKQyRfo8YjvDbhe) </sub> notebook

??? abstract "Table of Feature Visualization methods available"

    | **Feature Visualization** [(Paper)](https://distill.pub/2017/feature-visualization/) | Type of Model | Details                                                                                                            |
    | :----------------------------------------------------------------------------------- | :------------ | :----------------------------------------------------------------------------------------------------------------- |
    | Neurons                                                                              | TF            | Optimizes for specific neurons                                                                              |
    | Layer                                                                                | TF            | Optimizes for specific layers                                                                               |
    | Channel                                                                              | TF            | Optimizes for specific channels                                                                             |
    | Direction                                                                            | TF            | Optimizes for specific vector                                                                               |
    | Fourrier Preconditioning                                                             | TF            | Optimize in Fourier basis (see [preconditioning](https://distill.pub/2017/feature-visualization/#preconditioning)) |
    | Objective combination                                                                | TF            | Allows to combine objectives                                                                                       |
    | MaCo                                                                                 | TF            | Fixed Magnitude optimisation, see [Paper](https://arxiv.org/pdf/2306.06805.pdf)                                                                                       |

    TF : Tensorflow compatible

The [Example-based methods](api/example_based/api_example_based.md) module provides several families of example-based explanations. Feedback and contributions are welcome. The currently available methods are summarized in the following table:

??? abstract "Table of example-based methods available"

    | Method | Family | Documentation | Tutorial |
    | --- | --- | --- | --- |
    | `SimilarExamples` | Similar Examples | [SimilarExamples](api/example_based/similar_examples/similar_examples.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1gA7mhWhWzdKholZWkTvAg4FzFnzS8NHF) |
    | `Cole` | Similar Examples | [Cole](api/example_based/similar_examples/cole.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1gA7mhWhWzdKholZWkTvAg4FzFnzS8NHF) |
    |  |  |  |
    | `NaiveCounterFactuals` | Counter Factuals | [NaiveCounterFactuals](api/example_based/counterfactuals/naive_counter_factuals.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1gA7mhWhWzdKholZWkTvAg4FzFnzS8NHF) |
    | `LabelAwareCounterFactuals` | Counter Factuals | [LabelAwareCounterFactuals](api/example_based/counterfactuals/label_aware_counter_factuals.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1gA7mhWhWzdKholZWkTvAg4FzFnzS8NHF) |
    ||||
    | `KLEORSimMiss` | Semi Factuals | [KLEOR](api/example_based/semifactuals/kleor.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1gA7mhWhWzdKholZWkTvAg4FzFnzS8NHF) |
    | `KLEORGlobalSim` | Semi Factuals | [KLEOR](api/example_based/semifactuals/kleor.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1gA7mhWhWzdKholZWkTvAg4FzFnzS8NHF) |
    ||||
    | `ProtoGreedy` | Prototypes | [ProtoGreedy](api/example_based/prototypes/proto_greedy.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1OI3oa884GwGbXlzn3Y9NH-1j4cSaQb0w) |
    | `ProtoDash` | Prototypes | [ProtoDash](api/example_based/prototypes/proto_dash.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1OI3oa884GwGbXlzn3Y9NH-1j4cSaQb0w) |
    | `MMDCritic` | Prototypes | [MMDCritic](api/example_based/prototypes/mmd_critic.md) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1OI3oa884GwGbXlzn3Y9NH-1j4cSaQb0w) |

## 👍 Contributing

Feel free to propose your ideas or come and contribute with us on the Xplique toolbox! We have a specific document where we describe in a simple way how to make your first pull request: [just here](contributing.md).

## 👀 See Also

This library is one approach of many to explain your model. We don't expect it to be the perfect
 solution; we create it to explore one point in the space of possibilities.

??? info "Other interesting tools to explain your model:"

    - [Lucid](https://github.com/tensorflow/lucid) the wonderful library specialized in feature visualization from OpenAI.
    - [Captum](https://captum.ai/) the PyTorch library for Interpretability research
    - [Tf-explain](https://github.com/sicara/tf-explain) that implement multiples attribution methods and propose callbacks API for tensorflow.
    - [Alibi Explain](https://github.com/SeldonIO/alibi) for model inspection and interpretation
    - [SHAP](https://github.com/slundberg/shap) a very popular library to compute local explanations using the classic Shapley values from game theory and their related extensions

??? info "To learn more about Explainable AI in general:"

    - [Interpretable Machine Learning](https://christophm.github.io/interpretable-ml-book/) by Christophe Molnar.
    - [Interpretability Beyond Feature Attribution](https://www.youtube.com/watch?v=Ff-Dx79QEEY) by Been Kim.
    - [Explaining ML Predictions: State-of-the-art, Challenges, and Opportunities](https://www.youtube.com/watch?v=7dpOSmQ89L8) by Himabindu Lakkaraju, Julius Adebayo and Sameer Singh.
    - [A Roadmap for the Rigorous Science of Interpretability](https://www.youtube.com/watch?v=MMxZlr_L6YE) by Finale Doshi-Velez.
    - [DEEL White paper](https://arxiv.org/abs/2103.10529) a summary of the DEEL team on the challenges of certifiable AI and the role of explainability for this purpose

??? info "More from the DEEL project:"

    - [deel-lip](https://github.com/deel-ai/deel-lip) a Python library for training k-Lipschitz neural networks on TF.
    - [deel-torchlip](https://github.com/deel-ai/deel-torchlip) a Python library for training k-Lipschitz neural networks on PyTorch.
    - [Influenciae](https://github.com/deel-ai/influenciae) Python toolkit dedicated to computing influence values for the discovery of potentially problematic samples in a dataset.
    - [LARD](https://github.com/deel-ai/LARD) Landing Approach Runway Detection (LARD) is a dataset of aerial front view images of runways designed for aircraft landing phase
    - [PUNCC](https://github.com/deel-ai/puncc) Puncc (Predictive uncertainty calibration and conformalization) is an open-source Python library that integrates a collection of state-of-the-art conformal prediction algorithms and related techniques for regression and classification problems
    - [OODEEL](https://github.com/deel-ai/oodeel) OODeel is a library that performs post-hoc deep OOD detection on already trained neural network image classifiers. The philosophy of the library is to favor quality over quantity and to foster easy adoption
    - [DEEL White paper](https://arxiv.org/abs/2103.10529) a summary of the DEEL team on the challenges of certifiable AI and the role of data quality, representativity and explainability for this purpose.


## 🙏 Acknowledgments

<img align="right" src="./assets/deel_light.png#only-light" width="25%" alt="DEEL Logo" />
<img align="right" src="./assets/deel_dark.png#only-dark" width="25%" alt="DEEL Logo" />
This project received funding from the French ”Investing for the Future – PIA3” program within the Artificial and Natural Intelligence Toulouse Institute (ANITI). The authors gratefully acknowledge the support of the <a href="https://www.deel.ai/"> DEEL </a> project.

## 👨‍🎓 Creators

This library was started as a side-project by [Thomas FEL](http://thomasfel.fr) who is
currently a graduate student at the Artificial and Natural Intelligence Toulouse Institute under
the direction of [Thomas SERRE](https://serre-lab.clps.brown.edu). His thesis work focuses on
explainability for deep neural networks.

He then received help from some members of the <a href="https://www.deel.ai/"> DEEL </a> team
to enhance the library namely from [Lucas Hervier](https://github.com/lucashervier) and [Antonin Poché](https://github.com/AntoninPoche).


## 🗞️ Citation

If you use Xplique as part of your workflow in a scientific publication, please consider citing the 🗞️ [Xplique official paper](https://arxiv.org/abs/2206.04394):

```
@article{fel2022xplique,
  title={Xplique: A Deep Learning Explainability Toolbox},
  author={Fel, Thomas and Hervier, Lucas and Vigouroux, David and Poche, Antonin and Plakoo, Justin and Cadene, Remi and Chalvidal, Mathieu and Colin, Julien and Boissin, Thibaut and Bethune, Louis and Picard, Agustin and Nicodeme, Claire
          and Gardes, Laurent and Flandin, Gregory and Serre, Thomas},
  journal={Workshop on Explainable Artificial Intelligence for Computer Vision (CVPR)},
  year={2022}
}
```

## 📝 License

The package is released under <a href="https://choosealicense.com/licenses/mit"> MIT license</a>.
