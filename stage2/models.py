"""
Build the network that is fine-tuned, and give it its starting weights.

Why this file exists
--------------------
It replaces the model factory of the 2024 code (`gray_zone/models/model.py`
lines 531-762), which chose what to build by looking for pieces of text in the
architecture name, built the two arms of an architecture in different ways, and
loaded checkpoints with `strict=False` (handoff T8; code review F2 and F6).

Here:
  * a network is built from the architecture's exact name and from nothing else.
    The arm (supervised or DINO) is not even an argument of the building
    function, so the two arms of an architecture cannot differ;
  * the starting weights are loaded in a separate step that refuses to continue
    unless every backbone tensor is supplied, with the right name and shape,
    and nothing else is supplied.

The three networks (dropout rate 0.1 in all; analysis plan section 4):
  * DenseNet121: MONAI's, with its own dropout. This is Model 36's network.
  * ResNet50: the 2024 package's `dropout_resnet.resnet50`, one dropout layer
    after each of the 16 blocks. In 2024 only the supervised arm used it.
  * EfficientNetV2-S: torchvision's, with a dropout layer put into 38 of its 40
    blocks by the 2024 function, now of the kind that zeroes whole feature maps.

The head is one linear layer to the classes. It starts from random values, which
come from the run's seed because the seed is set before the network is built.
"""

import hashlib
import json
import os

import monai.networks.nets
import torch
import torchvision

from common.backbones import (
    ARCHITECTURE_DENSENET121,
    ARCHITECTURE_EFFICIENTNET_V2_S,
    ARCHITECTURE_RESNET50,
    KNOWN_ARCHITECTURES,
    build_backbone,
)
from common.run_records import sha256_of_file
from finetune_core import dropout_resnet
from finetune_core.efficientnet_dropout import add_dropout2d_to_efficientnet_second_attempt, set_dropout_rate

# The tensors of the head: the only tensors that do not come from the starting weights.
HEAD_TENSOR_NAMES = {
    ARCHITECTURE_DENSENET121: ["class_layers.out.weight", "class_layers.out.bias"],
    ARCHITECTURE_RESNET50: ["fc.weight", "fc.bias"],
    ARCHITECTURE_EFFICIENTNET_V2_S: ["classifier.1.weight", "classifier.1.bias"],
}

FIRST_CONVOLUTION_NAME = {
    ARCHITECTURE_DENSENET121: "features.conv0.weight",
    ARCHITECTURE_RESNET50: "conv1.weight",
    ARCHITECTURE_EFFICIENTNET_V2_S: "features.0.0.weight",
}

# How Stage 1 names the tensors of the DINO teacher inside a checkpoint: the teacher is the
# backbone plus the DINO head, wrapped once by torch's DistributedDataParallel ("module.").
TEACHER_BACKBONE_PREFIX = "module.backbone."
TEACHER_HEAD_PREFIX = "module.head."


def build_finetuning_model(architecture, dropout_rate, number_of_classes):
    """Build the network for one architecture. Its weights are random until `load_backbone_tensors` is called."""
    if architecture == ARCHITECTURE_DENSENET121:
        # as gray_zone/models/model.py lines 584-589, without the download (pretrained=False)
        model = monai.networks.nets.densenet121(spatial_dims=2,
                                                in_channels=3,
                                                out_channels=number_of_classes,
                                                dropout_prob=float(dropout_rate),
                                                pretrained=False)
    elif architecture == ARCHITECTURE_RESNET50:
        # as gray_zone/models/model.py lines 573-576, without the download
        model = dropout_resnet.resnet50(pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, number_of_classes)
    elif architecture == ARCHITECTURE_EFFICIENTNET_V2_S:
        # as gray_zone/models/model.py lines 691-698, without the download
        model = torchvision.models.efficientnet_v2_s(weights=None)
        model.classifier[-1] = torch.nn.Linear(
            model.classifier[-1].in_features, number_of_classes)
        add_dropout2d_to_efficientnet_second_attempt(model, dropout=dropout_rate)
        set_dropout_rate(model, dropout=dropout_rate)
    else:
        raise ValueError(f"unknown architecture {architecture!r}; it must be one of {KNOWN_ARCHITECTURES}")

    check_every_dropout_layer_has_the_rate(model, dropout_rate)
    return model


def dropout_layers(model):
    """Return (name, layer) for every dropout layer of a network, by the rule the 2024 code used to find them."""
    return [(name, layer) for name, layer in model.named_modules() if layer.__class__.__name__.startswith("Dropout")]


def check_every_dropout_layer_has_the_rate(model, dropout_rate):
    """Stop unless every dropout layer has the rate the config asks for.

    Why: `dropout_resnet.py` fixes its rate at 0.1 inside the file and ignores what it is
    asked for. With a config that asks for 0.1 that is right; with any other value the
    network would quietly use 0.1 anyway. This check turns that into an error.
    """
    layers_with_another_rate = [name for name, layer in dropout_layers(model) if abs(layer.p - float(dropout_rate)) > 1e-12]
    if len(layers_with_another_rate) > 0:
        raise ValueError(
            f"{len(layers_with_another_rate)} dropout layers do not have the rate {dropout_rate} that the config asks for"
        )


def count_dropout_layers_by_kind(model):
    """For the run records: how many dropout layers of each kind the network holds."""
    counts = {}
    for _name, layer in dropout_layers(model):
        kind = layer.__class__.__name__
        counts[kind] = counts.get(kind, 0) + 1
    return counts


def sha256_of_tensors(tensors_by_name):
    """One SHA-256 over a set of named tensors, taken in name order.

    The recipe is the one of `common.run_records.sha256_of_model_weights`, so the hash of the
    supervised starting weights here can be compared with the one Stage 1 wrote down for its
    own starting weights (`starting_weights.json` of a pretraining run).
    """
    hasher = hashlib.sha256()
    for tensor_name in sorted(tensors_by_name.keys()):
        hasher.update(tensor_name.encode("utf-8"))
        hasher.update(tensors_by_name[tensor_name].detach().cpu().numpy().tobytes())
    return hasher.hexdigest()


def supervised_imagenet_backbone_tensors(architecture):
    """The supervised ImageNet weights, built by the very function Stage 1 started its pretraining from.

    Returns (the backbone tensors by name, a record of where they came from).
    """
    built = build_backbone(architecture, load_imagenet_weights=True)
    backbone_tensors = built["backbone"].state_dict()
    record = {
        "source": built["starting_weights"],
        "sha256_of_backbone_tensors": sha256_of_tensors(backbone_tensors),
    }
    return backbone_tensors, record


def dino_teacher_backbone_tensors(checkpoint_path, expected_completed_epochs, architecture):
    """Take the teacher's backbone out of a numbered Stage 1 checkpoint.

    Returns (the backbone tensors by name, a record of where they came from). Stops if
      * the file is not the one Stage 1 wrote down (its SHA-256 is compared with the entry
        in `checkpoint_hashes.json`, which Stage 1 keeps next to its numbered checkpoints);
      * the checkpoint is not from the expected epoch, or not of this architecture;
      * the teacher holds a tensor whose name is neither a backbone nor a DINO-head tensor.
    """
    checkpoint_sha256 = sha256_of_file(checkpoint_path)
    hashes_path = os.path.join(os.path.dirname(checkpoint_path), "checkpoint_hashes.json")
    with open(hashes_path) as hashes_file:
        hashes_written_by_stage1 = json.load(hashes_file)
    checkpoint_name = os.path.basename(checkpoint_path)
    if checkpoint_name not in hashes_written_by_stage1:
        raise ValueError(f"{checkpoint_name} is not listed in {hashes_path}; use a numbered checkpoint of a Stage 1 run")
    if hashes_written_by_stage1[checkpoint_name]["sha256"] != checkpoint_sha256:
        raise ValueError(f"{checkpoint_name} is not the file Stage 1 wrote: its SHA-256 differs from checkpoint_hashes.json")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != expected_completed_epochs:
        raise ValueError(
            f"the checkpoint says {checkpoint['epoch']} completed epochs, but {expected_completed_epochs} were expected"
        )
    architecture_of_the_checkpoint = checkpoint["config"]["run"]["architecture"]
    if architecture_of_the_checkpoint != architecture:
        raise ValueError(f"the checkpoint is of a {architecture_of_the_checkpoint} network, not of a {architecture} network")

    backbone_tensors = {}
    number_of_dino_head_tensors = 0
    for tensor_name, tensor in checkpoint["teacher"].items():
        if tensor_name.startswith(TEACHER_BACKBONE_PREFIX):
            backbone_tensors[tensor_name[len(TEACHER_BACKBONE_PREFIX):]] = tensor
        elif tensor_name.startswith(TEACHER_HEAD_PREFIX):
            number_of_dino_head_tensors += 1   # the DINO head is not part of the classifier
        else:
            raise ValueError(f"the teacher holds a tensor with an unexpected name: {tensor_name!r}")

    record = {
        "source": f"DINO teacher backbone after {checkpoint['epoch']} epochs of Stage 1 pretraining",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_completed_epochs": checkpoint["epoch"],
        "stage1_run_name": checkpoint["config"]["run"]["run_name"],
        "dino_head_tensors_left_out": number_of_dino_head_tensors,
        "sha256_of_backbone_tensors": sha256_of_tensors(backbone_tensors),
    }
    return backbone_tensors, record


def load_backbone_tensors(model, backbone_tensors, architecture):
    """Put starting weights into every tensor of the network except the head. All or nothing.

    Stops, without changing the network, if a backbone tensor of the network is not
    supplied, if a tensor is supplied that the network does not have, or if a shape differs.
    Returns a small record of what was loaded.
    """
    head_names = HEAD_TENSOR_NAMES[architecture]
    tensors_of_the_network = model.state_dict()
    names_the_network_needs = set(tensors_of_the_network.keys()) - set(head_names)
    names_supplied = set(backbone_tensors.keys())

    not_supplied = sorted(names_the_network_needs - names_supplied)
    not_in_the_network = sorted(names_supplied - names_the_network_needs)
    if len(not_supplied) > 0 or len(not_in_the_network) > 0:
        raise ValueError(
            f"the starting weights do not fit: {len(not_supplied)} tensors of the network are not supplied "
            f"(first: {not_supplied[:3]}), and {len(not_in_the_network)} supplied tensors are not in the network "
            f"(first: {not_in_the_network[:3]})"
        )
    with_another_shape = sorted(
        name for name in names_the_network_needs if tensors_of_the_network[name].shape != backbone_tensors[name].shape
    )
    if len(with_another_shape) > 0:
        raise ValueError(f"{len(with_another_shape)} supplied tensors have another shape (first: {with_another_shape[:3]})")

    # The head keeps the values it was given when the network was built.
    complete_set_of_tensors = dict(backbone_tensors)
    for head_name in head_names:
        complete_set_of_tensors[head_name] = tensors_of_the_network[head_name]
    model.load_state_dict(complete_set_of_tensors, strict=True)

    return {
        "backbone_tensors_loaded": len(names_the_network_needs),
        "head_tensors_left_at_their_seeded_starting_values": list(head_names),
    }
