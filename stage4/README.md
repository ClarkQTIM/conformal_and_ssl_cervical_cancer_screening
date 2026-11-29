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
and the times). Anything beyond that is written into the plan and approved before it is run on `test2`:
the reviewers' additions (`reviewer_additions.py`) were defined and approved on 2026-11-19, after the
seed 0 results of the six experiments had been seen (the plan's amendment 3 says so). The smoke config
reads the smoke predictions of `val` (48 images), so it may be run at any time, and its numbers mean
nothing.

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
| `set_table.py` | For each split one table of counts by predicted class, true class and SET (which classes are in it); everything the reviewers' items 3 to 6 need read off that table; and item 7 read off the table of predicted by true class |
| `reviewer_additions.py` | Pointed at a finished analysis of the six experiments: checks that it reads the same prediction files, images and splits, computes the reviewers' additions with the same resamplings, and writes them after the six experiments' report (plan, section 9.10 and amendment 3). Descriptive: no test |
| `by_study.py` | Pointed at a finished analysis of the six experiments and at the table: finds the study of each analysed image by its name, and gives sensitivity, specificity and predictive values of each class within each study, with intervals from resampling the study's women (plan, amendment 7). No split, no prediction set, no test |
| `sets_by_study.py` | Pointed at the same two things: builds the prediction sets of the paper's version with the splits and the q̂ of the six experiments, groups the evaluation images by study, and gives each study's coverage and mean set length, each next to what the study's class mix alone would give (plan, amendment 8). No test |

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

### 4. The reviewers' additions (plan, section 9.10 and amendment 3)

The plan reports the six experiments first and what the reviewers asked for in addition after them.
`reviewer_additions.py` therefore repeats and changes nothing of the six experiments. It is pointed at
the folder of a **finished** analysis and adds to it:

```bash
python stage4/reviewer_additions.py --config configs/stage4_reviewer_additions_seed0.json
```

The config names that folder, three classes and an output folder, and nothing else: alpha, the splits,
the number of resamplings and the models are taken from the finished analysis (its
`effective_config.json`). Before anything is computed the script stops unless

- every prediction file has the SHA-256 the analysis recorded,
- the same numbers of images, of women and of images of each class are analysed, and
- the split file it writes is, byte for byte, the one the analysis wrote.

So an addition stands on the same images, the same 100 splits and the same resamplings of the women as
the six experiments it is reported with. What is computed, for every model and both conformal versions
(`set_table.py` has the definitions, each with the reviewers' item it answers):

| Item | What | Where it comes from |
|---|---|---|
| 3 | coverage, of all images and of each true class, against the nominal 0.90 | the table by set of each split, averaged over the splits |
| 4 | each of the eight possible sets: images, share of all images, share within each true class | the same |
| 5 | of the sets of two or three classes, the share with Indeterminate; the share of `{Normal, Severe}`; mean set length by true class | the same |
| 6 | a review rule (a set of exactly one class is accepted, everything else is sent to review): how many are sent, accuracy without the rule and among the accepted, what the reviewed images are, what happens to the truly Severe | the same |
| 7 | sensitivity, specificity and the two predictive values of each class against the two others; accuracy | the predicted class of all images, once; no split and no set |

Every number has the 95 % interval of the resampling of the women. **Nothing is tested and the two arms
are not compared.** It writes, into its own output folder:

| File | What it holds | May leave the server |
|---|---|---|
| `report_of_everything.txt` | the six experiments' `report.txt`, byte for byte, and after it `additions_report.txt` | yes |
| `additions_report.txt` | the tables of the additions, for reading | yes |
| `additions.csv` | every number of the additions: value, interval, in how many splits and draws it existed | yes |
| `additions_record.json` | which analysis they belong to (with SHA-256), what was checked, settings, timings | yes |
| `effective_config.json`, `environment.json`, `pip_freeze.txt`, `run_start.json` | the settings and the software | yes |
| **`splits.csv`** | **which woman calibrates in which split** (written to be compared with the analysis's file) | **NO: it names women** |

There is a config for each finished analysis: seed 0 (the primary one), seed 0 without the cut boxes, and
seeds 1 to 4. The plan reports the additions for the seed 0 models; the others are there so that the same
command can be run on them. With free cores a run takes about as long as the analysis itself.

### 5. The classification measures within each study (plan, amendment 7)

Reviewer item 7 asks for the classification measures "particularly for the Severe class and smaller
subgroups". Section 4 gives them on all images. `by_study.py` gives them within each study (the column
`STUDY` of the table): the reading of "smaller subgroups" that Chris approved on 2026-11-27, after the
overall results and the number of `test2` images and women in each study had been seen, and before any
result by study existed.

```
python stage4/by_study.py --config configs/stage4_by_study_seed0.json
```

- **Where the study comes from.** The prediction files hold no study. The script reads the table that
  `stage2/build_input_list.py` read (checking its SHA-256) and finds each analysed image in it by image
  name. It stops unless the analysed images are exactly the table's `test2` images, each with the label
  and the woman of the prediction files. It also stops unless the prediction files are those of the
  finished analysis.
- **The numbers.** For each study and each model, the images of the study are counted by predicted and
  true class, and item 7's function (`statistics_of_confusion_tables` in `set_table.py`) reads
  sensitivity, specificity, the two predictive values of each class and the accuracy off that table.
- **What each share rests on.** Next to every share the script counts, image by image and apart from
  that function, its numerator, its denominator and the number of women the images of the denominator
  are of. It stops if a share is not its numerator divided by its denominator.
- **Two intervals for every share.**
  1. *Wilson's score interval* at the 95 % level, with the number of women in the denominator as the
     sample size. This is the interval the plan reports for the numbers by study.
  2. *The resampling interval of the rest of Stage 4:* the women of the study are drawn with replacement,
     as many as the study has, as often as the analysis resampled (10,000 times), and the 2.5th and 97.5th
     percentiles are taken. Each study has its own stream of random numbers. This is NOT the resampling of
     the six experiments, in which all women are drawn together and a study's size would change from draw
     to draw. A number that does not exist in a draw is left out of that draw; the file says in how many
     draws each number existed.

  Why two: where a share rests on a dozen or two dozen women, the resampling interval is too narrow, and
  where the share is exactly 0 or 1 it has no width at all, since every draw gives the same value. (On
  made-up groups of 13 to 36 women it held the true share in 33 % to 96 % of the groups, depending on the
  share; Wilson's interval with the women as sample size in 92 % to 100 %. The simulation is described in
  the plan, amendment 7; it is a scratch check, not code of this repo.) Wilson's interval with the women as
  its sample size is about right where the images of a woman fare alike and wider than needed where they
  fare independently. The resampling interval is kept in the file so that the two can be compared.
- **How to read them.** They are descriptive: nothing is tested, and neither arms nor studies are
  compared. A predictive value depends on the class mix, which differs widely between the studies. No
  number is left out for standing on few images; its numerator, denominator and women are shown with it.

| File | What it holds | May it leave the server? |
|---|---|---|
| `by_study_report.txt` | the counts and the shares as tables, for reading: numerator/denominator = share [Wilson's interval] | yes |
| `by_study.csv` | every number of every model in every study: value, numerator, denominator, women of the denominator, both intervals, in how many draws it existed | yes |
| `counts_by_study.csv` | images and women of each study, in all and by class | yes |
| `by_study_record.json` | which analysis and which table (with SHA-256), what was checked, settings, timings | yes |
| `effective_config.json`, `environment.json`, `pip_freeze.txt`, `run_start.json` | the settings and the software | yes |

No file names a woman or an image. There is a config for each of seeds 0 to 4; a run takes well under a
minute.

### 6. Coverage and mean set length within each study (plan, amendment 8)

`by_study.py` showed that the images a model predicts as Normal are almost all of one study. The paper's
statements about set length are made by predicted class, and the 0.90 of conformal prediction holds over
all of `test2`, not within a study. `sets_by_study.py` therefore gives, for each study, how often its
images are covered and how long their sets are. Chris approved it on 2026-11-29, after the classification
measures by study had been seen and before any coverage or set length by study existed.

```
python stage4/sets_by_study.py --config configs/stage4_sets_by_study_seed0.json
```

- **The sets are those of the six experiments.** The script reads the prediction files and draws the splits
  as `reviewer_additions.py` does, and stops unless they are those of the finished analysis (the split file
  byte for byte). In each split it calibrates on the calibration images of ALL studies, with the paper's
  version only (one q̂ for all classes), and builds the set of every evaluation image with the functions of
  `conformal.py`. Only then are the evaluation images grouped by study. The study of an image comes from
  the table, by image name, with the functions of `by_study.py`.
- **The two numbers of a study.** *Coverage:* of the study's evaluation images, the share whose set holds
  the true class. *Mean set length:* over the study's evaluation images whose set is not empty; the empty
  sets are counted next to it. Both are computed within a split and averaged over the splits in which the
  study has an evaluation image.
- **Expected from the class mix.** A study's coverage is an average of the coverages of its classes,
  weighted by its class mix, and the mix differs widely between the studies. So each number stands next to
  the number the mix alone would give: within a split, the sum over the three true classes of (the share of
  the study's evaluation images that are of the class) times (that class's coverage over all evaluation
  images of the split). For the set length the same, among the images whose set is not empty. The file has
  the observed number, the expected one, and observed minus expected (taken within the split, then
  averaged). Two things to know when reading a difference: "all evaluation images" include the study's
  own, so the difference of the study that holds most Normal images is pulled towards zero; and in every
  split the studies' differences, each multiplied by the study's images, add up to exactly zero. The script
  checks the latter and stops if it does not hold.
- **Not computed** (amendment 8, point 3): the version with one q̂ per class; anything by true class within
  a study (one study has 7 women whose most severe label is Normal); any test or comparison.
- **The intervals.** Every number has the resampling interval of the rest of Stage 4: all women are drawn
  with the random numbers of the six experiments, and everything is computed again, q̂ included. For the
  coverage of a study the file also has Wilson's score interval with the study's women as sample size; it
  takes the sets as given and knows nothing of the uncertainty of q̂. Which of the two a table of the paper
  shows is decided in the plan (amendment 8, point 6).
- **The rows for all studies together** (`(all studies)` in the column `study`) hold the coverage of all
  images, and coverage and mean set length by true class: the classes' numbers that the expected values are
  made from. They are the numbers `additions.csv` holds under the same names, digit for digit, intervals
  included, because the splits and the draws are the same. That is checked in the tests, and can be checked
  on the real files.

| File | What it holds | May it leave the server? |
|---|---|---|
| `sets_by_study_report.txt` | the numbers as tables, for reading | yes |
| `sets_by_study.csv` | every number of every model in every study: value, resampling interval, Wilson's interval (coverage of a study), in how many splits and draws it existed | yes |
| `counts_by_study.csv` | images and women of each study, in all and by class, and how many of them are in the evaluation part of a split | yes |
| `sets_by_study_record.json` | which analysis and which table (with SHA-256), what was checked, settings, timings | yes |
| `effective_config.json`, `environment.json`, `pip_freeze.txt`, `run_start.json` | the settings and the software | yes |
| `splits.csv` | which woman calibrates in which split | **no: it names women** |

There is a config for each of seeds 0 to 4.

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

`tests/test_stage4_set_table.py` (24 tests) and `tests/test_stage4_reviewer_additions.py` (45 tests).
Among them:

- twelve images with a given predicted class, true class and set, small enough to follow every number
  of items 3 to 7 by hand;
- grouping the sets by their length gives the count table of the six experiments, cell for cell, with
  the same thresholds;
- the additions of a whole made-up analysis equal a second computation written in the plainest way,
  image by image, and one resampling equals that computation on the women it drew;
- a number that the additions and `numbers.csv` both hold under two names (the accuracy among sets of
  one, for example) is the same in both files, interval included;
- the additions refuse an analysis whose prediction files, models, images or splits are not the ones
  they read, and say which;
- `report_of_everything.txt` begins with the six experiments' report, byte for byte;
- no file but `splits.csv` names a woman or an image, and nothing is written into the analysis's folder.

`tests/test_stage4_by_study.py` (36 tests): ten images of six women whose shares, numerators,
denominators and numbers of women can be followed by hand; Wilson's interval against its definition and
against the two cases that can be written down (a share of 0 and of 1); a made-up study spread over three
interleaved studies, whose reported values and counts equal a second computation written in the plainest
way; one resampling equal to that computation on the women it drew, all of them women of the study; with
a single study that holds every image, the values are those `reviewer_additions.py` reports for all
images; and the refusals (another table, a table that lacks an image, holds one that was not analysed, or
gives an image another label, woman or partition, prediction files that are not those of the analysis, a
folder that is not empty). The made-up studies are interleaved on purpose: with one study after the
other, code that took the study by position and not by image name passed every test.

`tests/test_stage4_sets_by_study.py` (35 tests): eight images in two studies whose coverage, mean set
length, expected numbers and differences can be followed by hand; the differences, weighted by the
studies' images, add up to zero, and the script's check of that notices expected numbers that are off, in the function
and in a whole run; a
split without the study is left out of its average; the tables by study, added up over the studies, are the
tables `set_table.py` counts for the additions, with the same thresholds; the reported values of a made-up
study in four studies (one of them a single woman) equal a second computation written in the plainest way,
in which every image is given the number of its own class; one resampling equals that computation on the
women it drew; the numbers of all studies together are those in `additions.csv`, digit for digit; with a
single study every difference is zero; and the refusals (another table, prediction files or splits that are
not those of the analysis, a folder that is not empty).

## Not here yet

- The legacy check (plan, section 9.9): the paper's Tables 1 to 4 from the 2024 prediction files with
  the 2024 split and tests. It needs the audit's code.
- LaTeX tables and figures made from `numbers.csv` and `comparisons.csv`.
