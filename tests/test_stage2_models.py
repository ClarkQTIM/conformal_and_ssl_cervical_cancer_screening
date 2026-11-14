"""
Tests of the fine-tuning networks and of how they get their starting weights (stage2/models.py).

Two groups:
  * tests that need no internet: the dropout layers that exist are the dropout layers
    that run; the two arms of an architecture are one and the same network; Stage 1's
    backbone tensors fit, by name and shape; loading is all or nothing;
  * tests marked `needs_internet`: the supervised arm starts from the very weights
    Stage 1 started from. They download pretrained weights, so they only run on the server.
"""

import inspect
import json

import pytest
import torch
import torchvision

from common.backbones import KNOWN_ARCHITECTURES, build_backbone
from common.run_records import sha256_of_file, sha256_of_model_weights
from finetune_core import dropout_resnet
from made_up_stage2_inputs import write_made_up_stage1_checkpoint
from stage2.models import (
    FIRST_CONVOLUTION_NAME,
    HEAD_TENSOR_NAMES,
    build_finetuning_model,
    count_dropout_layers_by_kind,
    dino_teacher_backbone_tensors,
    dropout_layers,
    load_backbone_tensors,
    sha256_of_tensors,
    supervised_imagenet_backbone_tensors,
)

# How many dropout layers each network has, by kind (analysis plan, section 4).
EXPECTED_DROPOUT_LAYERS = {
    "densenet121": {"Dropout2d": 58},                      # one per dense layer: 6 + 12 + 24 + 16
    "resnet50": {"Dropout2d": 16},                         # one per block: 3 + 4 + 6 + 3
    "efficientnet_v2_s": {"Dropout2d": 38, "Dropout": 1},  # 38 of the 40 blocks, and the classifier's own
}
FEATURES_INTO_THE_HEAD = {"densenet121": 1024, "resnet50": 2048, "efficientnet_v2_s": 1280}


def count_dropout_layers_that_run(model, images):
    """Run the network once and count the dropout layers that the images actually pass through."""
    layers_that_ran = []
    hooks = [
        layer.register_forward_hook(lambda module, inputs, output, name=name: layers_that_ran.append(name))
        for name, layer in dropout_layers(model)
    ]
    model(images)
    for hook in hooks:
        hook.remove()
    return layers_that_ran


# --------------------------------------------------------------------------- the networks

@pytest.mark.parametrize("architecture", KNOWN_ARCHITECTURES)
def test_every_dropout_layer_of_the_network_runs_exactly_once(architecture):
    """In 2024 the DINO ResNet50 had 16 dropout layers registered and only 4 that ran (code review, F2)."""
    torch.manual_seed(0)
    model = build_finetuning_model(architecture, dropout_rate=0.1, number_of_classes=3)
    assert count_dropout_layers_by_kind(model) == EXPECTED_DROPOUT_LAYERS[architecture]

    model.train()
    layers_that_ran = count_dropout_layers_that_run(model, torch.randn(2, 3, 64, 64))
    names_in_the_network = [name for name, _layer in dropout_layers(model)]
    assert sorted(layers_that_ran) == sorted(names_in_the_network)
    assert len(layers_that_ran) == sum(EXPECTED_DROPOUT_LAYERS[architecture].values())
    assert all(layer.p == 0.1 for _name, layer in dropout_layers(model))


@pytest.mark.parametrize("architecture", KNOWN_ARCHITECTURES)
def test_the_head_is_one_linear_layer_to_three_classes(architecture):
    torch.manual_seed(0)
    model = build_finetuning_model(architecture, dropout_rate=0.1, number_of_classes=3)
    tensors = model.state_dict()
    weight_name, bias_name = HEAD_TENSOR_NAMES[architecture]
    assert tuple(tensors[weight_name].shape) == (3, FEATURES_INTO_THE_HEAD[architecture])
    assert tuple(tensors[bias_name].shape) == (3,)

    model.eval()
    with torch.no_grad():
        outputs = model(torch.randn(2, 3, 64, 64))
    assert tuple(outputs.shape) == (2, 3)      # a plain tensor: one row per image, one raw output per class


def test_the_arm_is_not_even_an_argument_of_the_building_function():
    """So the supervised and the DINO arm of an architecture cannot be built differently."""
    assert list(inspect.signature(build_finetuning_model).parameters) == ["architecture", "dropout_rate", "number_of_classes"]


@pytest.mark.parametrize("architecture", KNOWN_ARCHITECTURES)
def test_the_same_seed_gives_the_same_network_head_included(architecture):
    torch.manual_seed(5)
    first = build_finetuning_model(architecture, dropout_rate=0.1, number_of_classes=3)
    torch.manual_seed(5)
    second = build_finetuning_model(architecture, dropout_rate=0.1, number_of_classes=3)
    torch.manual_seed(6)
    third = build_finetuning_model(architecture, dropout_rate=0.1, number_of_classes=3)

    head_names = HEAD_TENSOR_NAMES[architecture]
    head_of = lambda model: sha256_of_tensors({name: model.state_dict()[name] for name in head_names})
    assert sha256_of_model_weights(first) == sha256_of_model_weights(second)
    assert head_of(first) == head_of(second)
    assert head_of(first) != head_of(third)


def test_architecture_name_must_match_exactly():
    with pytest.raises(ValueError):
        build_finetuning_model("dino_resnet50", dropout_rate=0.1, number_of_classes=3)


def test_a_dropout_rate_the_network_would_ignore_is_refused():
    """`dropout_resnet.py` fixes its rate at 0.1 inside the file. Asking for another rate must not pass in silence."""
    with pytest.raises(ValueError, match="16 dropout layers do not have the rate"):
        build_finetuning_model("resnet50", dropout_rate=0.2, number_of_classes=3)


def test_the_2024_resnet_with_dropout_has_the_tensors_of_torchvisions_resnet50():
    """So the weights of a plain ResNet-50, ImageNet or DINO, fit it name for name."""
    with_dropout = dropout_resnet.resnet50(pretrained=False).state_dict()
    plain = torchvision.models.resnet50(weights=None).state_dict()
    assert list(with_dropout.keys()) == list(plain.keys())
    assert all(with_dropout[name].shape == plain[name].shape for name in plain)


@pytest.mark.parametrize("architecture", KNOWN_ARCHITECTURES)
def test_stage1_backbone_tensors_are_exactly_the_tensors_the_network_needs(architecture):
    """The backbone that Stage 1 pretrains has every tensor of the fine-tuning network except the head, and no other."""
    backbone_of_stage1 = build_backbone(architecture, load_imagenet_weights=False)["backbone"].state_dict()
    model = build_finetuning_model(architecture, dropout_rate=0.1, number_of_classes=3).state_dict()

    assert set(backbone_of_stage1.keys()) == set(model.keys()) - set(HEAD_TENSOR_NAMES[architecture])
    assert all(backbone_of_stage1[name].shape == model[name].shape for name in backbone_of_stage1)
    assert FIRST_CONVOLUTION_NAME[architecture] in backbone_of_stage1


# --------------------------------------------------------------------------- loading: all or nothing

def a_network_and_fitting_backbone_tensors(architecture):
    torch.manual_seed(1)
    model = build_finetuning_model(architecture, dropout_rate=0.1, number_of_classes=3)
    torch.manual_seed(2)
    backbone_tensors = build_backbone(architecture, load_imagenet_weights=False)["backbone"].state_dict()
    return model, backbone_tensors


@pytest.mark.parametrize("architecture", KNOWN_ARCHITECTURES)
def test_loading_puts_every_backbone_tensor_in_and_leaves_the_head(architecture):
    model, backbone_tensors = a_network_and_fitting_backbone_tensors(architecture)
    head_before = {name: model.state_dict()[name].clone() for name in HEAD_TENSOR_NAMES[architecture]}
    assert sha256_of_tensors({name: model.state_dict()[name] for name in backbone_tensors}) != sha256_of_tensors(backbone_tensors)

    record = load_backbone_tensors(model, backbone_tensors, architecture)

    tensors_now = model.state_dict()
    assert all(torch.equal(tensors_now[name], backbone_tensors[name]) for name in backbone_tensors)
    assert all(torch.equal(tensors_now[name], head_before[name]) for name in head_before)
    assert record["backbone_tensors_loaded"] == len(backbone_tensors) == len(tensors_now) - 2
    assert record["head_tensors_left_at_their_seeded_starting_values"] == HEAD_TENSOR_NAMES[architecture]


def test_loading_stops_and_changes_nothing_when_a_tensor_is_missing_extra_or_misshapen():
    model, backbone_tensors = a_network_and_fitting_backbone_tensors("resnet50")
    hash_before = sha256_of_model_weights(model)

    one_missing = dict(backbone_tensors)
    del one_missing["layer3.2.conv1.weight"]
    with pytest.raises(ValueError, match="1 tensors of the network are not supplied"):
        load_backbone_tensors(model, one_missing, "resnet50")

    one_extra = dict(backbone_tensors)
    one_extra["some.other.tensor"] = torch.zeros(3)
    with pytest.raises(ValueError, match="1 supplied tensors are not in the network"):
        load_backbone_tensors(model, one_extra, "resnet50")

    # In 2024, `strict=False` let a checkpoint whose names did not match load nothing at all, without a word.
    names_that_do_not_match = {"module.backbone." + name: tensor for name, tensor in backbone_tensors.items()}
    with pytest.raises(ValueError, match="318 tensors of the network are not supplied"):
        load_backbone_tensors(model, names_that_do_not_match, "resnet50")

    one_misshapen = dict(backbone_tensors)
    one_misshapen["conv1.weight"] = torch.zeros(64, 3, 3, 3)
    with pytest.raises(ValueError, match="1 supplied tensors have another shape"):
        load_backbone_tensors(model, one_misshapen, "resnet50")

    with_a_head = dict(backbone_tensors)
    with_a_head["fc.weight"] = torch.zeros(3, 2048)
    with pytest.raises(ValueError, match="1 supplied tensors are not in the network"):
        load_backbone_tensors(model, with_a_head, "resnet50")

    assert sha256_of_model_weights(model) == hash_before


def test_hash_of_named_tensors_follows_the_recipe_of_stage1():
    torch.manual_seed(3)
    backbone = build_backbone("resnet50", load_imagenet_weights=False)["backbone"]
    assert sha256_of_tensors(backbone.state_dict()) == sha256_of_model_weights(backbone)


# --------------------------------------------------------------------------- the DINO teacher from a Stage 1 checkpoint

@pytest.mark.parametrize("architecture", KNOWN_ARCHITECTURES)
def test_teacher_backbone_comes_out_of_a_stage1_checkpoint_and_fits_the_network(tmp_path, architecture):
    checkpoint_path = write_made_up_stage1_checkpoint(str(tmp_path), architecture, completed_epochs=100)
    teacher_in_the_file = torch.load(checkpoint_path, weights_only=True)["teacher"]

    backbone_tensors, record = dino_teacher_backbone_tensors(checkpoint_path, 100, architecture)

    names_in_the_file = [name for name in teacher_in_the_file if name.startswith("module.backbone.")]
    assert len(backbone_tensors) == len(names_in_the_file)
    assert all(torch.equal(backbone_tensors[name[len("module.backbone."):]], teacher_in_the_file[name]) for name in names_in_the_file)
    assert record["checkpoint_completed_epochs"] == 100
    assert record["checkpoint_sha256"] == sha256_of_file(checkpoint_path)
    assert record["dino_head_tensors_left_out"] == len(teacher_in_the_file) - len(names_in_the_file) > 0
    assert record["sha256_of_backbone_tensors"] == sha256_of_tensors(backbone_tensors)

    torch.manual_seed(4)
    model = build_finetuning_model(architecture, dropout_rate=0.1, number_of_classes=3)
    load_backbone_tensors(model, backbone_tensors, architecture)      # every tensor fits: no error


def test_a_checkpoint_that_is_not_the_expected_one_is_refused(tmp_path):
    checkpoint_path = write_made_up_stage1_checkpoint(str(tmp_path / "run"), "resnet50", completed_epochs=17)

    with pytest.raises(ValueError, match="17 completed epochs, but 100 were expected"):
        dino_teacher_backbone_tensors(checkpoint_path, 100, "resnet50")
    with pytest.raises(ValueError, match="is of a resnet50 network, not of a densenet121 network"):
        dino_teacher_backbone_tensors(checkpoint_path, 17, "densenet121")

    # A file that Stage 1 did not list: for example the latest checkpoint, which has no number.
    unlisted_path = tmp_path / "run" / "checkpoint.pth"
    unlisted_path.write_bytes(open(checkpoint_path, "rb").read())
    with pytest.raises(ValueError, match="is not listed in"):
        dino_teacher_backbone_tensors(str(unlisted_path), 17, "resnet50")

    # A file that changed after Stage 1 wrote down its hash.
    hashes_path = tmp_path / "run" / "checkpoint_hashes.json"
    hashes = json.loads(hashes_path.read_text())
    hashes["checkpoint_epoch_0017.pth"]["sha256"] = "0" * 64
    hashes_path.write_text(json.dumps(hashes))
    with pytest.raises(ValueError, match="is not the file Stage 1 wrote"):
        dino_teacher_backbone_tensors(checkpoint_path, 17, "resnet50")


def test_a_teacher_with_an_unexpected_tensor_name_is_refused(tmp_path):
    checkpoint_path = write_made_up_stage1_checkpoint(str(tmp_path), "resnet50", completed_epochs=2)
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    checkpoint["teacher"]["backbone.conv1.weight"] = torch.zeros(1)     # no "module." in front
    torch.save(checkpoint, checkpoint_path)
    hashes_path = tmp_path / "checkpoint_hashes.json"
    hashes_path.write_text(json.dumps({"checkpoint_epoch_0002.pth": {"completed_epochs": 2, "sha256": sha256_of_file(checkpoint_path)}}))

    with pytest.raises(ValueError, match="unexpected name"):
        dino_teacher_backbone_tensors(checkpoint_path, 2, "resnet50")


# --------------------------------------------------------------------------- the supervised arm (needs the internet)

@pytest.mark.needs_internet
@pytest.mark.parametrize("architecture", KNOWN_ARCHITECTURES)
def test_supervised_arm_starts_from_the_weights_stage1_started_from(architecture):
    """The hash recorded here equals the hash Stage 1 writes into `starting_weights.json`
    (`sha256_of_student_backbone`), because both come from the same function and the same recipe."""
    backbone_tensors, record = supervised_imagenet_backbone_tensors(architecture)
    backbone_of_stage1 = build_backbone(architecture, load_imagenet_weights=True)["backbone"]
    assert record["sha256_of_backbone_tensors"] == sha256_of_model_weights(backbone_of_stage1)

    torch.manual_seed(0)
    model = build_finetuning_model(architecture, dropout_rate=0.1, number_of_classes=3)
    load_backbone_tensors(model, backbone_tensors, architecture)
    tensors_now = model.state_dict()
    assert all(torch.equal(tensors_now[name], tensor) for name, tensor in backbone_of_stage1.state_dict().items())
