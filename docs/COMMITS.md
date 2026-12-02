# Which commit produced which outputs

Written on 2026-12-02. Every script writes the git commit it ran at next to its outputs, and refuses to start from a clone with changed or untracked files. This file gathers those commits in one place. Each of them is in the history of this repo and carries a tag.

**"Confirmed from"** says where the commit was read. Rows marked *to be confirmed* rest on which clone the runs were started from; the command at the end reads the commits from the run records on the server and settles them.

| Tag | Commit | What ran at it | Outputs (under `..._outputs/`) | Confirmed from |
|---|---|---|---|---|
| `results-stage1-pretraining` | `ef134e7` | the manifest of the pool; the three DINOv1 pretraining runs | `stage1/manifest/`, `stage1/runs/` | *to be confirmed* (the clone `ssl_conformal_minimal_reproduction` is at this commit) |
| `results-stage2-finetuning` | `bf2feec` | the input list; the 30 fine-tuning runs | `stage2/input_list/`, `stage2/runs/` | *to be confirmed* (the clone `..._stage2` is at this commit) |
| `results-stage3-prediction` | `077fb3a` | predictions of Test Set 2: seed 0, three supervised models | `stage3/predictions_test2/` | `git_commit_of_the_prediction` in the analysis records |
| | `0a5c7f3` | predictions: seed 0, three SSL models | same | same |
| | `4b5c485` | predictions: seeds 1 to 4, all 24 models | same | same |
| `results-stage4-analysis-seed0` | `0a5c7f3` | the six experiments, seed 0 (the primary analysis) | `stage4/six_experiments_seed0/` | `analysis_record.json` |
| `results-stage4-analysis-seeds1to4` | `4b5c485` | the six experiments, seeds 1 to 4; seed 0 without the images whose box was cut; the table over the seeds | `stage4/six_experiments_seed1/` to `_seed4/`, `stage4/six_experiments_seed0_without_cut_boxes/`, `stage4/table_over_seeds/` | `analysis_record.json`, `table_record.json` |
| `results-stage4-reviewer-additions` | `321d018` | the reviewers' additions, seeds 0 to 4 | `stage4/reviewer_additions_seed0/` to `_seed4/` | `additions_record.json` |
| `results-stage4-figures` | `9d238b1` | Figures 1 and 2 | `stage4/paper_figures_seed0_v2/` | see the note below |
| `results-stage4-by-study` | `6a7f438` | classification within each study, seeds 0 to 4 | `stage4/by_study_seed0/` to `_seed4/` | `by_study_record.json` |
| `results-stage4-sets-by-study` | `0c0e3a1` | coverage and set length within each study, seeds 0 to 4 | `stage4/sets_by_study_seed0/` to `_seed4/` | `sets_by_study_record.json` |

## Notes

**The predictions were made at three commits, with the same code.** `git diff` between `077fb3a`, `0a5c7f3` and `4b5c485` over `stage3/` and everything it imports (`stage2/`, `common/`, `finetune_core/`, `dino_core/`) shows one changed file, `stage2/README.md`. The tag sits on the first of the three.

**The figures.** Until `c835154` the figure record named the numbers file but not the code. The pictures of the paper were drawn on 2026-11-23 at 16:32 by a copy of `stage4/paper_figures.py` that lay untracked in the clone `..._stage3`. A read-only comparison on 2026-12-01 found that copy equal to the version committed at `9d238b1` except for the ending of its last line, and last modified in the minute the pictures were written. The record names the seed 0 `numbers.csv` by its SHA-256 (`ed47da29...`), the file the tables are built from. Figures drawn from `c835154` on carry the commit and the script's hash in their record.

**The by-study and sets-by-study analyses** each name, inside their record, the six-experiments analysis they were pointed at and its commit (`0a5c7f3` for seed 0, `4b5c485` for seeds 1 to 4).

## Commits after the results

No saved output depends on these.

| Commit | What it does |
|---|---|
| `3dd28fa` | moves only: two notes to `docs/`, 13 test files renamed |
| `dd64922` | the new names where the old ones were mentioned (text; four comment or docstring lines in code) |
| `c835154` | the figure record names the commit and the script's hash; the figure script refuses a changed clone |

## Reading the commits from the records on the server

Read-only; prints commits and counts, nothing else.

```bash
OUTS=/scratch90/chris_/ssl_conformal_minimal_reproduction_outputs
for d in stage1/manifest stage1/runs stage2/input_list stage2/runs stage3/predictions_test2 stage4; do
  echo "== $d"
  grep -rhoE '"git_commit[a-z_]*": "[0-9a-f]{7}' --include='*.json' --include='*.jsonl' "$OUTS/$d" | sort | uniq -c
done
```
