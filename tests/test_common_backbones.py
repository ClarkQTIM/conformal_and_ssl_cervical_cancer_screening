"""
Tests of the three backbones (common/backbones.py).

Two groups:
  * tests that need no download: the networks' shapes and names;
  * tests marked `needs_internet`: the starting weights equal the library's, and
    equal what the 2024 runs recorded. These download ImageNet weights, so they
    run on the server (and are skipped with:  pytest -m "not needs_internet").
"""

import json
import re

import numpy as np
import pytest
import torch
import torchvision

from common.backbones import (
    ARCHITECTURE_DENSENET121,
    ARCHITECTURE_EFFICIENTNET_V2_S,
    ARCHITECTURE_RESNET50,
    build_backbone,
    first_row_of_first_convolution_kernel,
)

EXPECTED_FEATURE_SIZE = {
    ARCHITECTURE_DENSENET121: 1024,
    ARCHITECTURE_RESNET50: 2048,
    ARCHITECTURE_EFFICIENTNET_V2_S: 1280,
}


def monai_name_of_torchvision_densenet_tensor(torchvision_name):
    """Translate a torchvision DenseNet tensor name into MONAI's name for the same tensor.

    MONAI puts the layers of each dense layer inside a sub-module called `layers`:
        torchvision  features.denseblock1.denselayer1.norm1.weight
        MONAI        features.denseblock1.denselayer1.layers.norm1.weight
    Every other name is the same in both.
    """
    parts = torchvision_name.split(".")
    if len(parts) > 3 and parts[2].startswith("denselayer"):
        return ".".join(parts[:3] + ["layers"] + parts[3:])
    return torchvision_name


def recorded_first_row_2024(repo_root, architecture_folder):
    """Read the first kernel row that a 2024 DINO run recorded at its start (`training_records`)."""
    record_path = repo_root / "provenance" / "dino_runs_2024" / architecture_folder / "training_records"
    with open(record_path) as record_file:
        record = json.load(record_file)
    numbers = re.findall(r"-?\d+\.\d+", record["str(param_data[0][0][0])"])
    return record["Param_Name"], [float(number) for number in numbers]


# ------------------------------------------------------------------ no download needed

@pytest.mark.parametrize("architecture", [ARCHITECTURE_DENSENET121, ARCHITECTURE_RESNET50, ARCHITECTURE_EFFICIENTNET_V2_S])
def test_backbone_returns_features_for_both_crop_sizes(architecture):
    built = build_backbone(architecture, load_imagenet_weights=False)
    backbone = built["backbone"]
    backbone.eval()

    assert built["feature_size"] == EXPECTED_FEATURE_SIZE[architecture]
    with torch.no_grad():
        features_of_global_crops = backbone(torch.zeros(2, 3, 224, 224))
        features_of_local_crops = backbone(torch.zeros(2, 3, 96, 96))
    assert tuple(features_of_global_crops.shape) == (2, built["feature_size"])
    assert tuple(features_of_local_crops.shape) == (2, built["feature_size"])


@pytest.mark.parametrize("architecture", [ARCHITECTURE_DENSENET121, ARCHITECTURE_RESNET50, ARCHITECTURE_EFFICIENTNET_V2_S])
def test_first_convolution_takes_three_colour_channels(architecture):
    built = build_backbone(architecture, load_imagenet_weights=False)
    kernel = built["backbone"].state_dict()[built["first_convolution_name"]]
    assert kernel.shape[1] == 3
    first_row = first_row_of_first_convolution_kernel(built["backbone"], built["first_convolution_name"])
    assert len(first_row) == kernel.shape[3]


def test_architecture_name_must_match_exactly():
    for wrong_name in ["dino_resnet50", "ResNet50", "resnet", "densenet121_pt", "eff_v2_s", ""]:
        with pytest.raises(ValueError):
            build_backbone(wrong_name, load_imagenet_weights=False)


def test_monai_and_torchvision_densenet_have_the_same_tensors_under_the_name_translation():
    # Shapes only (random weights): this checks the translation used by the weight test below.
    monai_tensors = build_backbone(ARCHITECTURE_DENSENET121, load_imagenet_weights=False)["backbone"].state_dict()
    torchvision_tensors = torchvision.models.densenet121(weights=None).state_dict()

    translated_names = []
    for torchvision_name, torchvision_tensor in torchvision_tensors.items():
        if torchvision_name.startswith("classifier."):
            continue  # the ImageNet classifier is removed from our backbone
        monai_name = monai_name_of_torchvision_densenet_tensor(torchvision_name)
        assert monai_name in monai_tensors
        assert tuple(monai_tensors[monai_name].shape) == tuple(torchvision_tensor.shape)
        translated_names.append(monai_name)

    # one to one: every tensor of our backbone is accounted for, none twice
    assert sorted(translated_names) == sorted(monai_tensors.keys())


# ------------------------------------------------------------------ downloads ImageNet weights

@pytest.mark.needs_internet
def test_densenet121_starting_weights_equal_torchvision_and_the_2024_record(repo_root):
    built = build_backbone(ARCHITECTURE_DENSENET121, load_imagenet_weights=True)
    our_tensors = built["backbone"].state_dict()
    library_tensors = torchvision.models.densenet121(weights=torchvision.models.DenseNet121_Weights.IMAGENET1K_V1).state_dict()

    number_compared = 0
    for torchvision_name, library_tensor in library_tensors.items():
        if torchvision_name.startswith("classifier."):
            continue
        our_tensor = our_tensors[monai_name_of_torchvision_densenet_tensor(torchvision_name)]
        assert torch.allclose(our_tensor.float(), library_tensor.float(), atol=1e-4), torchvision_name
        number_compared += 1
    assert number_compared == len(our_tensors)

    # the 2024 DINO DenseNet121 also started from these weights, and recorded this row
    recorded_name, recorded_row = recorded_first_row_2024(repo_root, "densenet121")
    assert recorded_name == built["first_convolution_name"]
    our_row = first_row_of_first_convolution_kernel(built["backbone"], built["first_convolution_name"])
    np.testing.assert_allclose(our_row[: len(recorded_row)], recorded_row, atol=1e-4)


@pytest.mark.needs_internet
def test_resnet50_starting_weights_equal_torchvision_supervised_imagenet(repo_root):
    built = build_backbone(ARCHITECTURE_RESNET50, load_imagenet_weights=True)
    our_tensors = built["backbone"].state_dict()
    library_tensors = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1).state_dict()

    number_compared = 0
    for name, library_tensor in library_tensors.items():
        if name.startswith("fc."):
            continue  # the ImageNet classifier is removed from our backbone
        assert torch.allclose(our_tensors[name].float(), library_tensor.float(), atol=1e-4), name
        number_compared += 1
    assert number_compared == len(our_tensors)

    # In 2024 the DINO ResNet50 did NOT start from these weights (finding T5): it
    # started from Facebook's DINO-ImageNet weights, and recorded this other row.
    recorded_name, recorded_row_of_dino_imagenet = recorded_first_row_2024(repo_root, "resnet50")
    assert recorded_name == built["first_convolution_name"]
    our_row = first_row_of_first_convolution_kernel(built["backbone"], built["first_convolution_name"])
    assert not np.allclose(our_row[: len(recorded_row_of_dino_imagenet)], recorded_row_of_dino_imagenet, atol=1e-4)


@pytest.mark.needs_internet
def test_efficientnet_v2_s_starting_weights_equal_torchvision_and_the_2024_record(repo_root):
    built = build_backbone(ARCHITECTURE_EFFICIENTNET_V2_S, load_imagenet_weights=True)
    our_tensors = built["backbone"].state_dict()
    library_tensors = torchvision.models.efficientnet_v2_s(
        weights=torchvision.models.EfficientNet_V2_S_Weights.IMAGENET1K_V1
    ).state_dict()

    number_compared = 0
    for name, library_tensor in library_tensors.items():
        if name.startswith("classifier."):
            continue
        assert torch.allclose(our_tensors[name].float(), library_tensor.float(), atol=1e-4), name
        number_compared += 1
    assert number_compared == len(our_tensors)

    recorded_name, recorded_row = recorded_first_row_2024(repo_root, "efficientnet_v2_s")
    assert recorded_name == built["first_convolution_name"]
    our_row = first_row_of_first_convolution_kernel(built["backbone"], built["first_convolution_name"])
    np.testing.assert_allclose(our_row[: len(recorded_row)], recorded_row, atol=1e-4)
