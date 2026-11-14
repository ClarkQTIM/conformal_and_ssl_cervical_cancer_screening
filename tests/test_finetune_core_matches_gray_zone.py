"""
Tests that the pieces in `finetune_core/` are the 2024 fine-tuning code, apart from the listed changes.

Each test takes lines from the archived 2024 files (`provenance/gray_zone_20261112/`),
applies the changes that DIFF_VS_GRAY_ZONE.md lists, and requires the result to be
exactly the code in `finetune_core/`. A change that is not listed makes a test fail.

In these comparisons, spaces at the end of a line are ignored. Nothing else is.
"""

import ast
import hashlib
import inspect

import torch
import torch.nn as nn
import torchvision
from monai.transforms import Activations
from torchvision.models.efficientnet import FusedMBConv, MBConv

from finetune_core import efficientnet_dropout, kappa_loss, loop, selection_metric

ARCHIVE_FOLDER = ["provenance", "gray_zone_20261112"]


# --------------------------------------------------------------------------- helpers

def archived_lines(repo_root, file_name, first_line, last_line):
    """Lines first_line..last_line (counted from 1, both included) of an archived 2024 file."""
    text = repo_root.joinpath(*ARCHIVE_FOLDER, file_name).read_text()
    return text.split("\n")[first_line - 1:last_line]


def without_trailing_spaces(lines):
    return [line.rstrip() for line in lines]


def moved_left(lines, spaces):
    """Remove `spaces` spaces from the start of each line (lines that are empty stay empty)."""
    moved = []
    for line in lines:
        if line.strip() == "":
            moved.append("")
        else:
            assert line.startswith(" " * spaces), line
            moved.append(line[spaces:])
    return moved


def source_lines(python_object):
    return without_trailing_spaces(inspect.getsource(python_object).rstrip("\n").split("\n"))


def code_lines_after_the_docstring(function):
    """The lines of a function that follow its `def` line and its docstring."""
    source = inspect.getsource(function)
    docstring_node = ast.parse(source).body[0].body[0]
    assert isinstance(docstring_node, ast.Expr), "the function is expected to start with a docstring"
    return without_trailing_spaces(source.rstrip("\n").split("\n")[docstring_node.end_lineno:])


# --------------------------------------------------------------------------- the archive itself

def test_archived_files_have_the_recorded_hashes(repo_root):
    """The files under provenance/ are the files of the archive: each has the SHA-256 written in SHA256SUMS."""
    archive_folder = repo_root.joinpath(*ARCHIVE_FOLDER)
    checked = 0
    for line in archive_folder.joinpath("SHA256SUMS").read_text().strip().split("\n"):
        recorded_hash, file_name = line.split()
        actual_hash = hashlib.sha256(archive_folder.joinpath(file_name).read_bytes()).hexdigest()
        assert actual_hash == recorded_hash, file_name
        checked += 1
    assert checked == 18   # 8 code files, 5 params.json, 5 best_metric_epoch.json


# --------------------------------------------------------------------------- copied without any change

def test_kappa_loss_is_copied_word_for_word(repo_root):
    archived = without_trailing_spaces(archived_lines(repo_root, "loss.py", 199, 221))
    assert archived[0] == "class KappaLoss():"
    assert source_lines(kappa_loss.KappaLoss) == archived


def test_dropout_resnet_is_the_archived_file_byte_for_byte(repo_root):
    archived = repo_root.joinpath(*ARCHIVE_FOLDER, "models", "dropout_resnet.py").read_bytes()
    copied = repo_root.joinpath("finetune_core", "dropout_resnet.py").read_bytes()
    assert copied == archived


def test_selection_metric_expression_is_copied_word_for_word(repo_root):
    archived = archived_lines(repo_root, "utils.py", 145, 149)
    assert archived[0].strip().startswith("metric_value = (compute_roc_auc(torch.tensor(y_pred[:, 0]),")
    expected = (
        ["    # gray_zone/utils.py lines 145-149, word for word"]
        + moved_left(archived, 12)
        + ["    return metric_value"]
    )
    assert code_lines_after_the_docstring(selection_metric.custom_cervix_metric) == without_trailing_spaces(expected)


def test_set_dropout_rate_is_copied_word_for_word(repo_root):
    archived = without_trailing_spaces(archived_lines(repo_root, "models/model.py", 157, 164))
    assert archived[0] == "def set_dropout_rate(model, dropout):"
    assert source_lines(efficientnet_dropout.set_dropout_rate) == archived


# --------------------------------------------------------------------------- copied with a listed change

CHANGE_C1_REPLACES_THE_TRY_LINE_BY = [
    "                    # Change C1 (see the top of this file): 2024 wrapped the next lines in a bare `try`/`except`,",
    "                    # which silently skipped the blocks that have a single convolution. They are skipped openly here.",
    "                    if len(sub_module.block) < 2:",
    "                        continue",
]


def test_efficientnet_dropout_insertion_is_the_2024_function_with_change_c1(repo_root):
    archived = archived_lines(repo_root, "models/model.py", 127, 155)
    assert archived[0] == "def add_dropout2d_to_efficientnet_second_attempt(model, dropout):"
    assert archived[6].strip() == "try:"          # line 133
    assert archived[16].strip() == "except:"      # line 143
    assert archived[17].strip() == "continue"     # line 144

    expected = (
        archived[0:6]                             # lines 127-132, unchanged
        + CHANGE_C1_REPLACES_THE_TRY_LINE_BY      # instead of line 133, `try:`
        + moved_left(archived[7:15], 4)           # lines 134-141, one level to the left
        + archived[18:]                           # lines 145-155; lines 142-144 (blank, `except:`, `continue`) are gone
    )
    # The other half of C1: the kind of dropout layer, in both places.
    assert sum(line.count("nn.Dropout(p=dropout))") for line in expected) == 2
    expected = [line.replace("nn.Dropout(p=dropout))", "nn.Dropout2d(p=dropout))") for line in expected]

    actual = source_lines(efficientnet_dropout.add_dropout2d_to_efficientnet_second_attempt)
    assert actual == without_trailing_spaces(expected)


def test_train_one_epoch_is_the_2024_loop_with_changes_c2_c5_c6(repo_root):
    archived = archived_lines(repo_root, "train.py", 52, 73)
    assert archived[0].strip() == "model.train()"
    assert archived[11].strip() == "try:"                 # line 63
    assert archived[13].strip() == "except:"              # line 65

    kept = archived[0:11] + archived[15:]                 # C2: lines 63-66 (the try/except) are gone
    assert kept[3].strip() == "for batch_data in tqdm(train_loader):"
    kept[3] = kept[3].replace("tqdm(train_loader)", "train_loader")   # C5: no progress bar
    expected = moved_left(kept, 4) + ["    return epoch_loss"]        # C6: a function of its own

    assert code_lines_after_the_docstring(loop.train_one_epoch) == without_trailing_spaces(expected)


def test_validate_is_the_2024_loop_with_changes_c2_c5_c6(repo_root):
    archived = archived_lines(repo_root, "train.py", 78, 103)
    assert archived[0].strip() == "model.eval()"
    assert archived[16].strip() == "try:"                 # line 94
    assert archived[18].strip() == "except:"              # line 96
    assert archived[25].strip() == "avg_val_loss = val_loss / step"   # line 103

    kept = archived[0:16] + archived[20:]                 # C2: lines 94-97 (the try/except) are gone
    assert kept[6].strip() == "for val_data in tqdm(val_loader):"
    kept[6] = kept[6].replace("tqdm(val_loader)", "val_loader")       # C5: no progress bar
    expected = moved_left(kept, 4) + ["    return avg_val_loss, y_pred, y"]   # C6: a function of its own

    assert code_lines_after_the_docstring(loop.validate) == without_trailing_spaces(expected)


def test_monte_carlo_passes_are_the_2024_function_with_change_c2(repo_root):
    archived = archived_lines(repo_root, "evaluate.py", 108, 130)
    assert archived[0] == "def monte_carlo_it(model: torch.nn.Module,"
    assert archived[16].strip() == "try:"                 # line 124
    assert archived[17].strip() == "pred = act(model(input_data))"
    assert archived[18].strip() == "except:"              # line 126

    # C2: lines 124-127 (try / the plain call / except / the 'logits' call) become the plain call alone.
    expected = archived[0:16] + ["            pred = act(model(input_data))"] + archived[20:]
    assert source_lines(loop.monte_carlo_it) == without_trailing_spaces(expected)


def test_run_script_lines_are_copied_word_for_word(repo_root):
    """The optimizer and the scheduler are made by the two lines of the 2024 run script."""
    archived = [line.strip() for line in archived_lines(repo_root, "run_model.py", 169, 170)]
    assert archived == [
        "optimizer = torch.optim.Adam(model.parameters(), param_dict['lr'])",
        "scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10, verbose=True)",
    ]
    lines_of_the_redo = [line.strip() for line in repo_root.joinpath("stage2", "finetune.py").read_text().split("\n")]
    for line in archived:
        assert lines_of_the_redo.count(line) == 1, line


# --------------------------------------------------------------------------- what was dropped did nothing here

def run_archived_function(repo_root, file_name, first_line, last_line, names_it_needs):
    """Run the definition of one archived 2024 function and return the function.

    The archived files cannot be imported as they are (they import the rest of the 2024
    package), so the lines of the one function are run on their own.
    """
    namespace = dict(names_it_needs)
    exec("\n".join(archived_lines(repo_root, file_name, first_line, last_line)), namespace)
    return namespace


def test_the_dropped_2024_call_returned_its_inputs_unchanged(repo_root):
    """Change C2 drops the call to `modify_label_outputs_for_model_type`. For a classification
    model with three outputs, in training and in the validation loop, the 2024 function returned
    the very outputs and labels it was given (gray_zone/utils.py lines 163-180)."""
    namespace = run_archived_function(repo_root, "utils.py", 163, 180, {"torch": torch, "Activations": Activations})
    modify_label_outputs_for_model_type = namespace["modify_label_outputs_for_model_type"]

    outputs = torch.tensor([[2.0, -1.0, 0.5], [0.1, 0.2, 0.3]])
    labels = torch.tensor([0, 2])
    act = torch.nn.Softmax(dim=1)
    # the call as the 2024 loops made it (train.py lines 66 and 97): five arguments, `val` left at False
    returned_outputs, returned_labels = modify_label_outputs_for_model_type("classification", outputs, labels, act, 3)
    assert returned_outputs is outputs
    assert returned_labels is labels


def names_of_dropout_layers(model):
    return [name for name, layer in model.named_modules() if layer.__class__.__name__.startswith("Dropout")]


def test_efficientnet_dropout_sits_where_the_2024_function_put_it(repo_root):
    """The redo's function puts its layers in the same 38 places as the 2024 function; only the kind differs."""
    namespace = run_archived_function(
        repo_root, "models/model.py", 127, 155, {"nn": nn, "FusedMBConv": FusedMBConv, "MBConv": MBConv})
    model_2024 = torchvision.models.efficientnet_v2_s(weights=None)
    namespace["add_dropout2d_to_efficientnet_second_attempt"](model_2024, dropout=0.1)
    model_redo = torchvision.models.efficientnet_v2_s(weights=None)
    efficientnet_dropout.add_dropout2d_to_efficientnet_second_attempt(model_redo, dropout=0.1)

    assert names_of_dropout_layers(model_redo) == names_of_dropout_layers(model_2024)
    assert len(names_of_dropout_layers(model_redo)) == 39        # 38 inserted, and the classifier's own

    inserted_2024 = [layer for name, layer in model_2024.named_modules()
                     if isinstance(layer, (nn.Dropout, nn.Dropout2d)) and name.startswith("features")]
    inserted_redo = [layer for name, layer in model_redo.named_modules()
                     if isinstance(layer, (nn.Dropout, nn.Dropout2d)) and name.startswith("features")]
    assert len(inserted_2024) == 38 and len(inserted_redo) == 38
    assert all(type(layer) is nn.Dropout for layer in inserted_2024)      # 2024: single values are zeroed
    assert all(type(layer) is nn.Dropout2d for layer in inserted_redo)    # redo: whole feature maps are zeroed

    # The two blocks left without a layer are the first two blocks of the network, which have one convolution.
    blocks_without_dropout = [
        f"features.{stage_number}.{block_name}"
        for stage_number, stage in enumerate(model_redo.features) if isinstance(stage, nn.Sequential)
        for block_name, block in stage.named_children()
        if isinstance(block, (FusedMBConv, MBConv))
        and not any(isinstance(layer, nn.Dropout2d) for layer in block.modules())
    ]
    assert blocks_without_dropout == ["features.1.0", "features.1.1"]

    # Inserting the layers renames no tensor: the weights of a plain EfficientNetV2-S still fit.
    plain_model = torchvision.models.efficientnet_v2_s(weights=None)
    assert list(model_redo.state_dict().keys()) == list(plain_model.state_dict().keys())
