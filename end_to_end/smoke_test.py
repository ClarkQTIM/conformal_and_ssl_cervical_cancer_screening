"""
Run every stage once, on tiny inputs, each stage reading what the stage before it wrote.

Usage, from the repo root, with the dr_ssl_sl environment active:

    python end_to_end/smoke_test.py --gpu-index <the number nvidia-smi shows> --output-folder <a folder that does not exist yet>

Why this file exists
--------------------
Each stage has a smoke-test config in `configs/`, and each was run on its own when its stage was
built. What was never run in one go is the chain: pretraining, then fine-tuning from that
pretraining run, then predictions with those models, then the analysis of those predictions, then
the figures. This script runs that chain from one command, in a clone that no run was started
from.

What it shows, and what it does not
-----------------------------------
It shows that the code of this clone runs from start to finish, and that each stage accepts what
the stage before it wrote. It does NOT show that the paper's numbers are reproduced: the networks
train for two epochs on a few dozen images, and the analysis reads predictions of the validation
set. No image of a test set is read at any step.

The steps
---------
    pretraining             stage1/pretrain_dino.py     ResNet50, 200 images of the pool, 2 epochs
    fine-tuning supervised  stage2/finetune.py          from ImageNet weights; 16 images per class, 2 epochs
    fine-tuning dino        stage2/finetune.py          from the checkpoint of the pretraining step
    prediction supervised   stage3/predict.py           16 validation images per class, 50 Monte Carlo passes
    prediction dino         stage3/predict.py           the same images with the other model
    analysis                stage4/six_experiments.py   20 splits, 200 resamplings of the women
    figures                 stage4/paper_figures.py     Figures 1 and 2 for both models

The settings
------------
No setting is chosen here. Each step uses the smoke-test config of its stage (`SOURCE_CONFIGS`),
copied into `<output folder>/configs/` with the fields of `CHANGED_FIELDS` changed and no others:
the folders a step writes to, the pretraining checkpoint the SSL arm starts from, and the two runs
the analysis reads. The worker counts and the port are those of the stage READMEs.

What it reads and what it writes
--------------------------------
It reads the existing manifest of the pretraining pool and the existing input list, and does not
change them. Building those two opens every image and belongs to the real pipeline, not to a
smoke test. Their SHA-256 is taken from the reports that were written when they were built, and
each stage checks the file against it, as in a real run.

Everything it writes goes into the output folder, which must not exist and must not lie inside
the repo: nothing is written into the repo or into the output folders of the real runs.
`logs/<step>.log` holds what a step printed, and `end_to_end_record.json` the commit, the
commands, how long each took and, if a step failed, which one. A step that fails stops the test.

The GPU
-------
`--gpu-index` has no default. It is the number nvidia-smi shows; on a shared server, check which
cards are yours first. The script sets CUDA_DEVICE_ORDER=PCI_BUS_ID for every step, so that the
pretraining step numbers the cards as nvidia-smi does, as the fine-tuning launch script already
does. The analysis and the figures use no GPU.
"""

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from common.run_records import current_git_commit_of_clean_repo, write_json_file  # noqa: E402
from stage2.config import run_folder_of  # noqa: E402

# The run's seed for both fine-tuning steps. Seed 0 is the primary seed of the analysis plan.
SEED = 0
# The pretraining code finds its (one-member) group through a port; two runs on one machine need two.
PORT_OF_THE_PRETRAINING_STEP = 29590
# Data-loading processes, as in the smoke runs of stage1/README.md and stage2/README.md. They change speed only.
WORKERS_OF_THE_PRETRAINING_STEP = 16
WORKERS_OF_THE_OTHER_STEPS = 4

# name of the copy in <output folder>/configs -> the smoke-test config in configs/ it is copied from
SOURCE_CONFIGS = {
    "stage1_pretraining": "stage1_smoke_test_resnet50.json",
    "stage2_supervised": "stage2_smoke_test_resnet50_supervised.json",
    "stage2_dino": "stage2_smoke_test_resnet50_dino.json",
    "stage3_prediction": "stage3_smoke_test_val.json",
    "stage4_analysis": "stage4_smoke_test_val.json",
}

# The only fields in which a copy differs from its source, as (name of the copy, path to the field).
CHANGED_FIELDS = [
    ("stage1_pretraining", ("run", "output_folder")),
    ("stage2_supervised", ("run", "runs_folder")),
    ("stage2_dino", ("run", "runs_folder")),
    ("stage2_dino", ("run", "dino_checkpoint")),
    ("stage3_prediction", ("predictions_folder",)),
    ("stage4_analysis", ("predictions_folder",)),
    ("stage4_analysis", ("output_folder",)),
    ("stage4_analysis", ("models",)),
]

STEP_NAMES = [
    "pretraining",
    "fine-tuning supervised",
    "fine-tuning dino",
    "prediction supervised",
    "prediction dino",
    "analysis",
    "figures",
]


def folders_of_the_test(output_folder):
    """Where each part of the test writes. Every folder lies under the output folder."""
    return {
        "configs": os.path.join(output_folder, "configs"),
        "logs": os.path.join(output_folder, "logs"),
        "pretraining_run": os.path.join(output_folder, "stage1", "runs", "smoke_test_resnet50"),
        "finetuning_runs": os.path.join(output_folder, "stage2", "runs"),
        "predictions": os.path.join(output_folder, "stage3", "predictions_val"),
        "analysis": os.path.join(output_folder, "stage4", "six_experiments"),
        "figures": os.path.join(output_folder, "stage4", "figures"),
    }


def read_source_configs(configs_folder):
    """Read the five smoke-test configs of `SOURCE_CONFIGS` from the repo's configs folder."""
    source_configs = {}
    for name, file_name in SOURCE_CONFIGS.items():
        with open(os.path.join(configs_folder, file_name)) as config_file:
            source_configs[name] = json.load(config_file)
    return source_configs


def configs_of_the_test(source_configs, output_folder):
    """Return copies of the smoke-test configs that write into the output folder and read from each other.

    Why copies: the smoke-test configs name fixed folders on the server, and those are full. Every
    script refuses to write into a folder that holds files, so a second run needs other folders.
    Only the fields of `CHANGED_FIELDS` differ from the source; a test checks that.
    """
    folders = folders_of_the_test(output_folder)
    configs = copy.deepcopy(source_configs)

    configs["stage1_pretraining"]["run"]["output_folder"] = folders["pretraining_run"]

    for name in ["stage2_supervised", "stage2_dino"]:
        configs[name]["run"]["runs_folder"] = folders["finetuning_runs"]
    # The SSL arm starts from the checkpoint the pretraining step writes: the same file name as in
    # the smoke-test config, in the folder of this test's pretraining run.
    name_of_the_checkpoint = os.path.basename(source_configs["stage2_dino"]["run"]["dino_checkpoint"])
    configs["stage2_dino"]["run"]["dino_checkpoint"] = os.path.join(folders["pretraining_run"], name_of_the_checkpoint)

    configs["stage3_prediction"]["predictions_folder"] = folders["predictions"]

    architectures = {configs[name]["run"]["architecture"] for name in ["stage2_supervised", "stage2_dino"]}
    if len(architectures) != 1:
        raise ValueError(f"the two fine-tuning configs name different architectures: {sorted(architectures)}")
    model = {"architecture": architectures.pop()}
    for name in ["stage2_supervised", "stage2_dino"]:
        arm = configs[name]["run"]["arm"]
        model[arm] = os.path.basename(run_folder_of(configs[name], SEED))  # the name Stage 2 gives the run
    configs["stage4_analysis"]["predictions_folder"] = folders["predictions"]
    configs["stage4_analysis"]["output_folder"] = folders["analysis"]
    configs["stage4_analysis"]["models"] = [model]
    return configs


def read_recorded_hashes(configs):
    """Return the SHA-256 of the manifest and of the input list, as recorded when each was built.

    Why from the reports: Stage 1 to Stage 3 are told on the command line which file they are to
    read, by its SHA-256, and stop if the file on disk is another one. Taking the hash from the
    build report keeps that check meaningful: the file must still be the one its report describes.
    """
    manifest_csv = configs["stage1_pretraining"]["run"]["manifest_csv"]
    with open(os.path.join(os.path.dirname(manifest_csv), "manifest_report.json")) as report_file:
        manifest_sha256 = json.load(report_file)["manifest"]["sha256"]

    input_lists = {configs[name]["run"]["input_list_csv"] for name in ["stage2_supervised", "stage2_dino"]}
    if len(input_lists) != 1:
        raise ValueError(f"the two fine-tuning configs name different input lists: {sorted(input_lists)}")
    with open(os.path.join(os.path.dirname(input_lists.pop()), "input_list_report.json")) as report_file:
        input_list_sha256 = json.load(report_file)["input_list_sha256"]
    return {"manifest_sha256": manifest_sha256, "input_list_sha256": input_list_sha256}


def steps_of_the_test(python, gpu_index, port, output_folder, configs, hashes):
    """Return the steps in the order they run, each with its name and its command as a list of words.

    The commands are those of the stage READMEs: pretraining through `launch/with_gpu.sh`,
    fine-tuning and prediction through `launch/stage2_with_gpu.sh`, the analysis and the figures
    without a GPU. `python` is the interpreter that runs this script, so every step uses the
    same environment.
    """
    folders = folders_of_the_test(output_folder)

    def config_path(name):
        return os.path.join(folders["configs"], name + ".json")

    gpu = str(gpu_index)
    steps = [{
        "name": "pretraining",
        "command": ["launch/with_gpu.sh", gpu, str(port), python, "stage1/pretrain_dino.py",
                    "--config", config_path("stage1_pretraining"),
                    "--manifest-sha256", hashes["manifest_sha256"],
                    "--num-workers", str(WORKERS_OF_THE_PRETRAINING_STEP)],
    }]
    for arm in ["supervised", "dino"]:
        steps.append({
            "name": f"fine-tuning {arm}",
            "command": ["launch/stage2_with_gpu.sh", gpu, python, "stage2/finetune.py",
                        "--config", config_path(f"stage2_{arm}"), "--seed", str(SEED),
                        "--input-list-sha256", hashes["input_list_sha256"],
                        "--num-workers", str(WORKERS_OF_THE_OTHER_STEPS), "--device", "cuda:0"],
        })
    for arm in ["supervised", "dino"]:
        steps.append({
            "name": f"prediction {arm}",
            "command": ["launch/stage2_with_gpu.sh", gpu, python, "stage3/predict.py",
                        "--config", config_path("stage3_prediction"),
                        "--run-folder", run_folder_of(configs[f"stage2_{arm}"], SEED),
                        "--input-list-sha256", hashes["input_list_sha256"],
                        "--num-workers", str(WORKERS_OF_THE_OTHER_STEPS), "--device", "cuda:0"],
        })
    steps.append({
        "name": "analysis",
        "command": [python, "stage4/six_experiments.py", "--config", config_path("stage4_analysis")],
    })
    steps.append({
        "name": "figures",
        "command": [python, "stage4/paper_figures.py",
                    "--analysis-folder", folders["analysis"], "--output-folder", folders["figures"]],
    })
    if [step["name"] for step in steps] != STEP_NAMES:
        raise RuntimeError("the steps are not those of STEP_NAMES")
    return steps


def check_output_folder(output_folder, repo_root, starts_at_the_first_step):
    """Stop unless the output folder is a place this test may write to.

    It must be an absolute path outside the repo: a file inside the repo would make every stage
    refuse to start ("no dirty runs"). A test from the first step needs a folder that does not
    exist, so that nothing is overwritten; a test that starts at a later step needs the folder of
    the test whose earlier steps it continues.
    """
    if not os.path.isabs(output_folder):
        raise ValueError(f"the output folder must be an absolute path, not {output_folder!r}")
    resolved = Path(output_folder).resolve()
    if resolved == Path(repo_root).resolve() or Path(repo_root).resolve() in resolved.parents:
        raise ValueError(f"the output folder {output_folder} lies inside the repo; choose a folder outside it")
    if starts_at_the_first_step and os.path.exists(output_folder):
        raise ValueError(f"the output folder {output_folder} already exists; choose a folder that does not")
    if not starts_at_the_first_step and not os.path.isdir(output_folder):
        raise ValueError(f"the output folder {output_folder} does not exist, so there are no earlier steps to continue from")


def write_or_check_configs(configs, configs_folder, starts_at_the_first_step):
    """Write the configs of a new test; for a test that continues, stop unless the ones on disk are the same."""
    if starts_at_the_first_step:
        os.makedirs(configs_folder)  # stops if the folder exists
        for name, config in configs.items():
            write_json_file(os.path.join(configs_folder, name + ".json"), config)
        return
    for name, config in configs.items():
        with open(os.path.join(configs_folder, name + ".json")) as config_file:
            if json.load(config_file) != config:
                raise ValueError(f"{name}.json in {configs_folder} is not the config this clone would write; "
                                 "the earlier steps were run with other settings")


def last_lines(path, how_many):
    with open(path, errors="replace") as opened:
        return [line.rstrip("\n") for line in opened.readlines()[-how_many:]]


def run_step(step, log_folder, environment):
    """Run one step from the repo root, with what it prints added to its log. Returns (seconds, path of the log, exit code).

    The log is added to and never overwritten: if a step is run a second time in the same output
    folder, what its first attempt printed stays above a line that marks the new start.
    """
    log_path = os.path.join(log_folder, step["name"].replace(" ", "_").replace("-", "_") + ".log")
    started = time.time()
    with open(log_path, "a") as log_file:
        log_file.write(f"==== started {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(started))}: {' '.join(step['command'])}\n")
        log_file.flush()
        finished = subprocess.run(step["command"], cwd=REPO_ROOT, env=environment, stdout=log_file, stderr=subprocess.STDOUT)
    return time.time() - started, log_path, finished.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--gpu-index", required=True, type=int,
                        help="the card for the three GPU steps, as numbered by nvidia-smi; there is no default")
    parser.add_argument("--output-folder", required=True,
                        help="an absolute path outside the repo; it must not exist (unless --start-at names a later step)")
    parser.add_argument("--port", type=int, default=PORT_OF_THE_PRETRAINING_STEP,
                        help="the port of the pretraining step; change it only if another run on this machine uses it")
    parser.add_argument("--start-at", default=STEP_NAMES[0], choices=STEP_NAMES,
                        help="continue an earlier test of this output folder from this step; the default is the first step")
    arguments = parser.parse_args()
    if arguments.gpu_index < 0:
        raise ValueError("--gpu-index must be 0 or more")

    git_commit = current_git_commit_of_clean_repo(REPO_ROOT)
    starts_at_the_first_step = arguments.start_at == STEP_NAMES[0]
    check_output_folder(arguments.output_folder, REPO_ROOT, starts_at_the_first_step)

    folders = folders_of_the_test(arguments.output_folder)
    configs = configs_of_the_test(read_source_configs(REPO_ROOT / "configs"), arguments.output_folder)
    hashes = read_recorded_hashes(configs)
    write_or_check_configs(configs, folders["configs"], starts_at_the_first_step)
    os.makedirs(folders["logs"], exist_ok=True)
    steps = steps_of_the_test(sys.executable, arguments.gpu_index, arguments.port, arguments.output_folder, configs, hashes)

    environment = dict(os.environ)
    environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # the cards are numbered as nvidia-smi numbers them

    print(f"End-to-end smoke test at commit {git_commit[:7]}, GPU {arguments.gpu_index}, into {arguments.output_folder}")
    record = {
        "git_commit": git_commit,
        "gpu_index": arguments.gpu_index,
        "port_of_the_pretraining_step": arguments.port,
        "started_at_step": arguments.start_at,
        "manifest_sha256": hashes["manifest_sha256"],
        "input_list_sha256": hashes["input_list_sha256"],
        "steps": [],
    }
    # A test that continues adds its own record, named after its first step and the time, and leaves earlier records as they are.
    if starts_at_the_first_step:
        record_name = "end_to_end_record.json"
    else:
        record_name = f"end_to_end_record_from_{arguments.start_at.replace(' ', '_')}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    record_path = os.path.join(arguments.output_folder, record_name)
    for step in steps[STEP_NAMES.index(arguments.start_at):]:
        print(f"  {step['name']} ...", flush=True)
        seconds, log_path, exit_code = run_step(step, folders["logs"], environment)
        record["steps"].append({"name": step["name"], "command": step["command"], "seconds": round(seconds, 1),
                                "log": log_path, "exit_code": exit_code})
        if exit_code != 0:
            # A step that fails stops the test: the end of its log is shown and no later step runs.
            record["failed_at_step"] = step["name"]
            write_json_file(record_path, record)
            print(f"FAILED: {step['name']} after {seconds:.0f} s (exit code {exit_code}). The end of {log_path}:")
            for line in last_lines(log_path, 40):
                print("    " + line)
            raise SystemExit(f"RESULT: the step {step['name']!r} failed; no later step was run.")
        closing_lines = last_lines(log_path, 1)
        print(f"  {step['name']}: finished in {seconds:.0f} s. Its last line: {closing_lines[0] if closing_lines else '(nothing printed)'}")

    write_json_file(record_path, record)
    pictures = sorted(name for name in os.listdir(folders["figures"]) if name.endswith(".png"))
    print(f"RESULT: all {len(record['steps'])} steps finished; {len(pictures)} pictures in {folders['figures']}.")


if __name__ == "__main__":
    main()
