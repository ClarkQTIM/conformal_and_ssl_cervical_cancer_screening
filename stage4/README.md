# Stage 4: the paper's six experiments, redone

One script, `stage4/six_experiments.py`, reads the prediction files of Stage 3 and writes every number
of the paper's six experiments and of the test of its central claim, with intervals and tests that
respect women. The analysis plan (`claude/ANALYSIS_PLAN_DRAFT.md`, section 9) says what is computed and
why; this page says where each part is in the code and how to run it.

It needs no GPU, and hides the GPUs from itself when it is started (`CUDA_VISIBLE_DEVICES` is set to
nothing in `main`), so it cannot touch a card. It reads prediction files and nothing else.

## The gate

**A config that names predictions of `test2` is run only after Chris has approved the analysis plan.**
The script cannot know whether he has; whoever runs it must. He approved it for the paper's six
experiments and the test of the central claim on 2026-11-18 (the plan's last section has his words
and the times). Anything beyond that, the reviewers' additions for example, is written into the plan
and approved before it is run on `test2`. The smoke config reads the smoke predictions of `val`
(48 images), so it may be run at any time, and its numbers mean nothing.

## The files

| File | What it holds |
|---|---|
| `conformal.py` | LAC scores, the rank of the quantile, q̂ with whole-number weights, the thresholds of the two versions (one q̂; one q̂ per true class), prediction sets, set lengths |
| `splits.py` | A woman's stratum, the split by woman, the check that no woman is on both sides, the split file |
| `count_table.py` | For each split one table of counts by predicted class, true class and set length; every statistic of E2 to E6 and of section 9.7 read off that table; the average over the splits |
| `resampling.py` | The weights of one resampling of the women, the percentile interval, the two-sided p-value, Holm's correction, the AUC with weights (E1) |
| `six_experiments.py` | Reads and checks the prediction files, puts the above together, forms the comparisons and writes the output folder |
| `report.py` | Lays `numbers.csv` and `comparisons.csv` out as `report.txt`. It computes nothing |
| `table_over_seeds.py` | Reads the finished analyses of several training seeds and puts their comparisons between the two arms side by side, with mean and standard deviation over the seeds (plan, section 9.8). Descriptive: no test |

## How a number comes about

1. **Probabilities:** the mean of the 50 Monte Carlo passes (`mc_mean_p0` to `mc_mean_p2`; Chris,
   2026-11-18). The predicted class is the largest of the three.
2. **Models are joined by image name,** never by the order of rows. The script stops unless every
   model predicted the same images with the same label and woman.
3. **Splits:** 100, by woman. A woman's stratum is her most severe label. In each stratum one fifth of
   the women, rounded to the nearest whole number, calibrate; all images of a woman go where she goes.
   Split number *s* has its own stream of random numbers, so it is the same split in every analysis
   with the same seed.
4. **Conformal, in each split:** the score of a class is 1 − its probability. q̂ is the k-th smallest
   score of the true class among the calibration images, k = ⌈(1 − α)(n + 1)⌉; infinite if k > n. A
   class is in an image's set if its score is at most q̂. "marginal" has one q̂ (the paper's version);
   "class_conditional" has one for each true class.
5. **Empty sets are set aside** (Chris, 2026-11-18). With LAC an image gets an empty set when none of
   its classes is probable enough, so an empty set marks an unsure image, and it is also the shortest
   set. Such an image is counted (E5 lists the empty sets of each predicted class; `share_of_empty_sets`
   gives their share) and is left out of every mean set length and of the tested number of the central
   claim. If there are any, they are to be looked into.
6. **Statistics:** from the split's count table, then averaged over the splits. A statistic that does
   not exist in a split (a group with no image) is left out of its average, and the number of splits in
   which it existed is written next to it.
7. **E1** uses no split and no set: the AUC of a class against the rest, on all images.
8. **Intervals and tests:** the women are drawn again with replacement, 10,000 times. A woman drawn
   twice brings all her images twice, on her side of each split, and everything is computed again, q̂
   included. The interval of a number is the 2.5th to 97.5th percentile of its 10,000 values. A
   comparison is one number minus another; its p-value is two-sided from the same draws. Holm's
   correction is taken within each family (E1, E2, E4, E6, claim) and conformal version.

`numpy.quantile(..., method="higher")`, the call of the tutorial the paper cites, gives the next score
up from the k-th smallest whenever there are 19 calibration scores or more. `conformal.py` has it as
`quantile_as_numpy_higher`, for the comparison with the 2024 code; the experiments do not use it.

## The central claim

Section 9.7 asks whether the prediction set tells wrong predictions from right ones, and whether it
does so better with SSL. `count_table.py` computes two numbers for that (both 0.5 when the sets tell
nothing, 1 when they tell everything):

- **`error_detection_by_length_of_nonempty_sets`, the tested one** (Chris, 2026-11-18): among the
  images whose set is not empty, the chance that a wrong prediction has a longer set than a right one,
  ties counting half.
- **`error_detection_by_sets_of_one`, reported without a test:** every image. A set of exactly one
  class is read as a decisive answer, every other set, the empty one included, as not decisive; the
  number is the mean of the share of wrong predictions that are not decisive and the share of right
  predictions that are decisive.

The config key `tested_statistic_of_the_central_claim` names the tested one. Reported with them,
without a test: the share of empty sets, the share of sets of one and the accuracy among them.

How this came about: plan draft 0.5 tested by set length with an empty set counted as length 0. On
made-up predictions of an accurate network, where unsure images get empty sets, that number fell below
0.5 although the sets did mark the errors. Chris then decided to set empty sets aside everywhere. All
of this happened before any model had predicted an image of `test2`.

## Partial runs

A config may leave an arm out (`"dino": null`). Then no comparison between the arms is made for that
architecture (E1, E6, the central claim), and Holm's correction is taken within the comparisons that
exist, which are fewer than the plan's families. The report says so at its top and lists both sizes
at its end. The values, intervals and uncorrected p-values of a partial run are the same as in the
full run later (the splits and the draws do not depend on which models are analysed); only the
corrected p-values change.

## What it writes

Into the `output_folder` of the config, which must be new or empty:

| File | What it holds | May leave the server |
|---|---|---|
| `report.txt` | the tables, for reading | yes |
| `numbers.csv` | every number: value, interval, in how many splits and draws it existed | yes |
| `comparisons.csv` | every comparison: the two values, the difference with its interval, p, p after Holm | yes |
| `thresholds.csv` | q̂ of every split, model, version and class, and how many calibration images stand behind it | yes |
| `analysis_record.json` | what was read (with SHA-256), counts, settings, families, timings | yes |
| `effective_config.json`, `environment.json`, `pip_freeze.txt`, `run_start.json` | the settings and the software | yes |
| **`splits.csv`** | **which woman calibrates in which split** | **NO: it names women** |

The script prints counts and timings, and no number of the report.

## How to run it

Use a clone of the repo at this commit that no training run was started from (the `_stage3` clone).

### 1. Smoke test on the `val` smoke predictions (any time)

It needs the three smoke predictions of `stage3/README.md`, step 1.

```bash
python stage4/six_experiments.py --config configs/stage4_smoke_test_val.json
```

A few seconds. With 48 images there are about ten calibration images in a split, so many q̂ are
infinite and many statistics do not exist: the report is full of `-`. What it shows is that the script
reads real prediction folders and writes its files.

### 2. The six experiments on `test2` (approved on 2026-11-18; after the `test2` predictions exist)

```bash
python stage4/six_experiments.py --config configs/stage4_six_experiments_supervised_seed0.json    # the three supervised models
python stage4/six_experiments.py --config configs/stage4_six_experiments_seed0.json               # all six, once the SSL arms exist
```

One core, and about 80 to 100 seconds for each model and conformal version (measured in the sandbox on
made-up predictions of the size of `test2`): some 10 minutes for three models and 20 for six, if a
core is free. It prints how far it is every 500 resamplings.

### 3. Seeds 1 to 4, the cut boxes, and the table over the seeds (plan, section 9.8)

Seed 0 is the primary analysis. The same analysis is run on the six models of each other seed, and once
more on the seed 0 models without the 21 images whose box was cut:

```bash
python stage4/six_experiments.py --config configs/stage4_six_experiments_seed1.json     # and seed2, seed3, seed4
python stage4/six_experiments.py --config configs/stage4_six_experiments_seed0_without_cut_boxes.json
python stage4/table_over_seeds.py --config configs/stage4_table_over_seeds.json          # when all five seeds are analysed
```

The configs of seeds 1 to 4 are the seed 0 config with the runs of their seed and another output folder;
a test checks that nothing else differs. Every analysis draws the same splits, because the splits depend
on the analysis seed and the women of `test2` only; `table_over_seeds.py` refuses analyses whose split
files differ.

`table_over_seeds.py` takes every comparison of SSL against supervised (E1, E6, the central claim and
the numbers reported with it) from each seed's `comparisons.csv` and writes, for each, the difference at
every seed, its mean and standard deviation over the seeds (dividing by the number of seeds less one),
in how many seeds it is positive, and in how many that seed's own corrected test is below 0.05. It
computes no test and no interval over the seeds. It writes `table_over_seeds.csv` (all digits, with each
arm's value, interval and p-values at each seed), `table_over_seeds.txt` (for reading; means and shares
only) and `table_record.json`.

**All of it without a person at the keyboard:** `launch/stage4_after_the_runs_of_seeds_1_to_4.sh`,
started once on `ophlslcec08` from a clean clone. It starts the analysis without the cut boxes; waits for
the 24 runs of seeds 1 to 4 (they may train on other servers) and makes the `test2` prediction of each
as it finishes, at most four at once on card 1; then runs the four analyses side by side; then the
table. It starts no training run, removes and overwrites nothing, and stops with a line that says why
if a step fails. Where each step stands is read from its log and from an `.exit_status` file written
next to the log when the step's process ends, so the script can be started again after a stop. The top
of the script says all of this in full.

```bash
nohup launch/stage4_after_the_runs_of_seeds_1_to_4.sh > /scratch90/chris_/ssl_conformal_minimal_reproduction_outputs/stage4/logs/after_the_runs_of_seeds_1_to_4.log 2>&1 &
```

## Tests

`tests/test_stage4_conformal.py`, `test_stage4_splits.py`, `test_stage4_count_table.py`,
`test_stage4_resampling.py` and `test_stage4_six_experiments.py`, with made-up women and made-up
probabilities (`tests/made_up_predictions.py`). Among them:

- the rank of the quantile against exact fractions, for every n up to 5,000;
- sets built by this code cover the true class as often as the theory says (k / (n + 1)), overall and
  within each class;
- two examples small enough to follow by hand: nine images for the statistics, and 27 calibration with
  5 evaluation images from probabilities to the count table, for both versions;
- weights give the same tables as listing every image that many times;
- the reported values of a whole made-up analysis equal a second computation written in the plainest
  way, image by image, and one resampling equals that computation on the women it drew;
- the AUC with weights equals scikit-learn's;
- the analysis run again gives the same files whatever the order of rows in the prediction files;
- no file but `splits.csv` names a woman or an image;
- prediction files that were changed, that are of another run, partition or input list, or that do not
  hold the same images, labels and women, are refused before anything is written.

`tests/test_stage4_table_over_seeds.py` (22 tests): mean and standard deviation on numbers small enough to
check by hand; tiny analysis folders written by hand, to show what the table reads, copies digit for
digit, and refuses (other settings, other splits, runs of another seed, a missing comparison, a smoke
test); two real analyses of made-up predictions put into one table and compared with their files; and the
committed configs of seeds 1 to 4 against the seed 0 config. The launch script has no test in the suite;
it was rehearsed against a mock of the server's folders (see the commit message).

## Not here yet

- The legacy check (plan, section 9.9): the paper's Tables 1 to 4 from the 2024 prediction files with
  the 2024 split and tests. It needs the audit's code.
- The reviewers' additions (section 9.10), which come after the six experiments are reported.
- LaTeX tables and figures made from `numbers.csv` and `comparisons.csv`.
