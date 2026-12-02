"""
The three network backbones and their starting weights.

Why this file exists
--------------------
In 2024 the starting weights differed between arms: the SSL ResNet50 began from
Facebook's self-supervised DINO-ImageNet weights, while everything else began
from supervised ImageNet weights (audit finding T5). And the 2024 fine-tuning
code chose its behaviour from pieces of the architecture name (finding T1).

Here there is one plain function per architecture. Each one builds the network
from a named library class, loads supervised ImageNet weights, and removes the
ImageNet classification layer. The same functions will build the fine-tuning
networks in Stage 2, so both arms start from the same weights and the only
difference between them is the cervical DINO pretraining.

Architecture names must match exactly. Nothing is decided from part of a name.
"""

import monai.networks.nets
import torch
import torchvision

ARCHITECTURE_DENSENET121 = "densenet121"
ARCHITECTURE_RESNET50 = "resnet50"
ARCHITECTURE_EFFICIENTNET_V2_S = "efficientnet_v2_s"
KNOWN_ARCHITECTURES = [ARCHITECTURE_DENSENET121, ARCHITECTURE_RESNET50, ARCHITECTURE_EFFICIENTNET_V2_S]

# The supervised ImageNet file that the 2024 SL ResNet50 started from
# (the address is in gray_zone/models/dropout_resnet.py; verified by the audit, R-044).
RESNET50_SUPERVISED_IMAGENET_URL = "https://download.pytorch.org/models/resnet50-19c8e357.pth"


def build_densenet121(load_imagenet_weights):
    """Build MONAI's DenseNet121, as Model 36 and the 2024 DINO DenseNet121 did.

    With `pretrained=True`, MONAI downloads torchvision's supervised ImageNet
    weights for DenseNet121 and renames them to its own layer names. A test
    (tests/test_common_backbones.py) checks that every tensor arrived.

    The arguments are the fork's (main_dino.py lines 361-374). The last layer,
    which maps 1024 features to 1000 ImageNet classes, is replaced by a layer
    that does nothing, so the network returns the 1024 features.
    """
    backbone = monai.networks.nets.densenet121(
        spatial_dims=2,
        in_channels=3,
        out_channels=1000,
        dropout_prob=0.0,
        pretrained=load_imagenet_weights,
    )
    backbone.class_layers.out = torch.nn.Identity()
    return {
        "backbone": backbone,
        "feature_size": 1024,
        "first_convolution_name": "features.conv0.weight",
        "starting_weights": "supervised ImageNet, torchvision densenet121 weights loaded by MONAI (pretrained=True)",
    }


def build_resnet50(load_imagenet_weights):
    """Build torchvision's ResNet-50 with the supervised ImageNet weights of the 2024 SL ResNet50.

    The weight file is named explicitly (not "whatever torchvision's default is
    today"), and `check_hash=True` makes torch verify the downloaded file against
    the hash in its name. `load_state_dict` is strict: every tensor must match.

    The final `fc` layer (2048 features to 1000 classes) is replaced by a layer
    that does nothing, so the network returns the 2048 features.
    """
    backbone = torchvision.models.resnet50(weights=None)
    if load_imagenet_weights:
        state_dict = torch.hub.load_state_dict_from_url(
            RESNET50_SUPERVISED_IMAGENET_URL,
            map_location="cpu",
            check_hash=True,
        )
        backbone.load_state_dict(state_dict)
    backbone.fc = torch.nn.Identity()
    return {
        "backbone": backbone,
        "feature_size": 2048,
        "first_convolution_name": "conv1.weight",
        "starting_weights": f"supervised ImageNet, {RESNET50_SUPERVISED_IMAGENET_URL}",
    }


def build_efficientnet_v2_s(load_imagenet_weights):
    """Build torchvision's EfficientNetV2-S with its supervised ImageNet weights (IMAGENET1K_V1).

    These are the weights the 2024 runs used for this architecture (fork
    main_dino.py lines 399-402; verified by the audit, R-044). The classifier
    (1280 features to 1000 classes) is replaced by a layer that does nothing.
    """
    if load_imagenet_weights:
        backbone = torchvision.models.efficientnet_v2_s(
            weights=torchvision.models.EfficientNet_V2_S_Weights.IMAGENET1K_V1
        )
    else:
        backbone = torchvision.models.efficientnet_v2_s(weights=None)
    backbone.classifier = torch.nn.Identity()
    return {
        "backbone": backbone,
        "feature_size": 1280,
        "first_convolution_name": "features.0.0.weight",
        "starting_weights": "supervised ImageNet, torchvision EfficientNet_V2_S_Weights.IMAGENET1K_V1",
    }


def build_backbone(architecture, load_imagenet_weights):
    """Build one of the three backbones by its exact name.

    `load_imagenet_weights` is True for every real run. It is False only in tests
    that check the network's shape on a machine without internet access.

    Returns a dictionary with the keys 'backbone', 'feature_size',
    'first_convolution_name' and 'starting_weights'.
    """
    if architecture == ARCHITECTURE_DENSENET121:
        return build_densenet121(load_imagenet_weights)
    if architecture == ARCHITECTURE_RESNET50:
        return build_resnet50(load_imagenet_weights)
    if architecture == ARCHITECTURE_EFFICIENTNET_V2_S:
        return build_efficientnet_v2_s(load_imagenet_weights)
    raise ValueError(f"unknown architecture {architecture!r}; it must be one of {KNOWN_ARCHITECTURES}")


def first_row_of_first_convolution_kernel(backbone, first_convolution_name):
    """Return the first row of the first convolution kernel as a list of numbers.

    Why: the 2024 runs recorded exactly this row (`training_records`), so it is a
    fingerprint that can be compared by eye across runs and against the library.
    """
    kernel = backbone.state_dict()[first_convolution_name]
    return [float(value) for value in kernel[0][0][0]]
