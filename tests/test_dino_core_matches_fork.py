"""
Check that `dino_core/` is the fork's code, apart from the changes listed in DIFF_VS_FORK.md.

How: `provenance/fork_1f9fca4/custom_dino/` holds the fork's three files, byte for
byte, as they are at github.com/ClarkQTIM/SSL commit 1f9fca4. Each test below takes
the fork's text, applies the listed changes to it (written out here, line by line),
and requires the result to equal what is in `dino_core/`. If anyone edits the DINO
code in any other way, a test fails.
"""

import ast

from common.run_records import sha256_of_file

# SHA-256 of the fork's files at commit 1f9fca4 (computed from a fresh clone on 2026-11-12).
FORK_FILE_SHA256 = {
    "main_dino.py": "9b6cfbbd6a9f4a5bb7bf1ba8009ad119a582c47e9c2e3b3639af04052aadddb9",
    "utils.py": "0bda8d24dc8275f6d5d572c91bb16d4411ed82ef619b57269699acadce719850",
    "vision_transformer.py": "d323e7df9102b1b33b7c5be37b110e37a8e603d3eb811300a6d5f38f86ea22d9",
}


def fork_folder(repo_root):
    return repo_root / "provenance" / "fork_1f9fca4" / "custom_dino"


def source_of_top_level_block(python_text, block_name):
    """Return the exact text of one top-level function or class of a Python file."""
    for node in ast.parse(python_text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == block_name:
            return ast.get_source_segment(python_text, node)
    raise ValueError(f"no top-level block named {block_name}")


def test_reference_copies_of_the_fork_are_untouched(repo_root):
    for file_name, expected_sha256 in FORK_FILE_SHA256.items():
        assert sha256_of_file(fork_folder(repo_root) / file_name) == expected_sha256


def test_vision_transformer_is_identical_to_the_fork(repo_root):
    ours = (repo_root / "dino_core" / "vision_transformer.py").read_bytes()
    forks = (fork_folder(repo_root) / "vision_transformer.py").read_bytes()
    assert ours == forks


def test_utils_differs_from_the_fork_by_one_change_only(repo_root):
    # The change (Chris, 2026-11-12): the fork had wrapped one line of official DINO's
    # MultiCropWrapper.forward in a try / bare except. Official DINO's line is restored.
    fork_text = (fork_folder(repo_root) / "utils.py").read_text()
    forks_four_lines = (
        "            try:\n"
        "                output = torch.cat((output, _out))\n"
        "            except:\n"
        "                output = torch.cat((output, _out['logits']))\n"
    )
    official_dino_line = "            output = torch.cat((output, _out))\n"
    assert fork_text.count(forks_four_lines) == 1

    expected_text = fork_text.replace(forks_four_lines, official_dino_line)
    our_text = (repo_root / "dino_core" / "utils.py").read_text()
    assert our_text == expected_text


def test_dino_loss_is_identical_to_the_fork(repo_root):
    fork_text = (fork_folder(repo_root) / "main_dino.py").read_text()
    our_text = (repo_root / "dino_core" / "dino.py").read_text()
    assert source_of_top_level_block(our_text, "DINOLoss") == source_of_top_level_block(fork_text, "DINOLoss")


def test_train_one_epoch_differs_only_by_the_removed_view_saving(repo_root):
    fork_text = (fork_folder(repo_root) / "main_dino.py").read_text()
    our_text = (repo_root / "dino_core" / "dino.py").read_text()
    fork_lines = source_of_top_level_block(fork_text, "train_one_epoch").split("\n")

    # change 1: the `save_dir` argument, which only served the view saving, is removed
    assert fork_lines[2] == "                    fp16_scaler, args, save_dir):"
    fork_lines[2] = "                    fp16_scaler, args):"

    # change 2: the seven lines that save pictures of the training views are removed
    removed_lines = fork_lines[6:13]
    assert removed_lines == [
        "",
        "        # Views in the images",
        "        if epoch == 0 and it == 0:",
        "            print('We are saving some examples of the views.')",
        "            save_views(images, save_dir)",
        "            save_single_image_views(images, save_dir, target_size=(224, 224))",
        "",
    ]
    del fork_lines[6:13]

    assert source_of_top_level_block(our_text, "train_one_epoch").split("\n") == fork_lines


def test_data_augmentation_differs_only_by_the_removed_normalize(repo_root):
    fork_text = (fork_folder(repo_root) / "main_dino.py").read_text()
    our_text = (repo_root / "dino_core" / "dino.py").read_text()
    fork_lines = source_of_top_level_block(fork_text, "DataAugmentationDINO").split("\n")

    # change 1: the two arguments that fed Normalize are removed
    assert fork_lines[1] == "    def __init__(self, global_crops_scale, local_crops_scale, local_crops_number, norm_mean, norm_std):"
    fork_lines[1] = "    def __init__(self, global_crops_scale, local_crops_scale, local_crops_number):"

    # change 2: the Normalize line is replaced by a comment
    normalize_line_number = fork_lines.index("            transforms.Normalize(norm_mean, norm_std),")
    fork_lines[normalize_line_number] = "            # no Normalize here: the redo applies no mean/sd normalization (handoff section 4)"

    assert source_of_top_level_block(our_text, "DataAugmentationDINO").split("\n") == fork_lines


def test_dino_file_holds_only_imports_and_the_three_blocks(repo_root):
    our_text = (repo_root / "dino_core" / "dino.py").read_text()
    names_of_definitions = []
    for node in ast.parse(our_text).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue  # the explanatory text at the top of the file
        assert isinstance(node, (ast.FunctionDef, ast.ClassDef)), "unexpected statement in dino_core/dino.py"
        names_of_definitions.append(node.name)
    assert names_of_definitions == ["train_one_epoch", "DINOLoss", "DataAugmentationDINO"]


def count_bare_excepts(python_text):
    """Count `except:` clauses that name no error type, and say which functions hold them."""
    holders = []
    for node in ast.walk(ast.parse(python_text)):
        if isinstance(node, ast.FunctionDef):
            for child in ast.walk(node):
                if isinstance(child, ast.ExceptHandler) and child.type is None:
                    holders.append(node.name)
    return holders


def test_no_bare_except_on_the_training_path(repo_root):
    assert count_bare_excepts((repo_root / "dino_core" / "dino.py").read_text()) == []
    assert count_bare_excepts((repo_root / "dino_core" / "vision_transformer.py").read_text()) == []

    # One bare except remains in utils.py. It is official DINO's own, inside
    # `compute_map`, a helper for image-retrieval benchmarks that this repo never calls.
    assert count_bare_excepts((repo_root / "dino_core" / "utils.py").read_text()) == ["compute_map"]


# The training script (stage1/pretrain_dino.py) is new, but it contains these runs of
# lines from the fork's main_dino.py word for word. Each pair is (first line, last line).
FORK_LINES_COPIED_INTO_THE_TRAINING_SCRIPT = [
    (306, 315),  # the sampler, the data loader, and the "Data loaded" print
    (443, 472),  # wrapping student and teacher: multi-crop wrapper, SyncBatchNorm, DistributedDataParallel
    (487, 494),  # building the DINO loss
    (497, 497),  # the optimizer's parameter groups
    (501, 501),  # the SGD optimizer
    (504, 507),  # the mixed-precision scaler
    (510, 524),  # the learning-rate, weight-decay and teacher-momentum schedules
    (548, 548),  # telling the sampler which epoch it is
]


def test_training_script_contains_the_forks_lines_word_for_word(repo_root):
    fork_lines = (fork_folder(repo_root) / "main_dino.py").read_text().split("\n")
    our_lines = [line.strip() for line in (repo_root / "stage1" / "pretrain_dino.py").read_text().split("\n")]

    for first_line, last_line in FORK_LINES_COPIED_INTO_THE_TRAINING_SCRIPT:
        wanted = [line.strip() for line in fork_lines[first_line - 1:last_line]]
        found = False
        for start in range(len(our_lines) - len(wanted) + 1):
            if our_lines[start:start + len(wanted)] == wanted:
                found = True
                break
        assert found, f"fork lines {first_line}-{last_line} are not in stage1/pretrain_dino.py word for word"


def test_training_script_has_no_stopping_rule_and_no_loose_loading(repo_root):
    our_text = (repo_root / "stage1" / "pretrain_dino.py").read_text()
    checkpoint_text = (repo_root / "stage1" / "checkpoints.py").read_text()
    # the fork's early-stopping variables (main_dino.py lines 266-269 and 555-566) are gone
    for forbidden in ["patience", "epochs_without_improvement", "best_loss"]:
        assert forbidden not in our_text
    # the fork's loose resume is not called, and nothing is loaded with strict=False
    assert "restart_from_checkpoint" not in our_text
    assert "strict=False" not in our_text
    assert "strict=False" not in checkpoint_text.replace("`load_state_dict(strict=False)`", "")
    assert count_bare_excepts(our_text) == []
    assert count_bare_excepts(checkpoint_text) == []
