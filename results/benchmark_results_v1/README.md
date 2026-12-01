# benchmark_results_v1: the tables behind the leaderboard

Prompts CSV v1 (dataset_version 4df897c3), 11 models x 25 fields, three
generation seeds (base, s1, s2), choice probes scored over permuted option
orders, floors from the matching Gaussian-noise controls, ceilings from the
human listening study.

How a field score is combined: for the Contrast and Dual-pair probes
(`p_contrast`, `dual_pair`) the two prompts of a minimal pair are scored
together as the product of their two probabilities; for the Complete and
Target probes (`p_complete`, `p_target`) each prompt is scored on its own.
Choice probes are averaged over option orders (Contrast and Complete: the
original order and one shuffled order; Dual-pair: the original order and
three shuffled orders), and every score is then averaged over the three
seeds. Target and Match are yes/no questions with a single order. Floors come
from the Gaussian-noise controls, combined in the same way and shared across
seeds.

The normalized gain of a model on a field is (S - F) / (C - F), with the
ceiling C from `human_ceilings.csv`; 23 fields have a usable ceiling
(distance and location do not and are left out of the average). The
normalized gain without the ceiling is (S - F) / (1 - F), averaged over all
25 fields.

Headline: EzAudio (.401) and TangoFlux (.394) are statistically
indistinguishable co-leaders on the normalized gain (bootstrap over prompts:
gap +.007, 95% CI [-.015, +.027]).

Files (the paper prints three decimals):
- normalized_gain_by_field.csv: the normalized gain of each model on each of
  the 23 fields, with the field's ceiling.
- model_totals.csv: per model, the normalized gain over the 23 fields with
  its bootstrap 95% interval, the normalized gain without the ceiling over
  the 25 fields with its interval, and Match with its interval.
- model_totals_without_ceiling.csv: per model, the normalized gain without
  the ceiling over the 25 fields, its reliability-weighted version, the raw
  mean of the field scores, and Match with its floor.
- raw_scores.csv: the raw score of each model on each of the 25 fields, with
  the field's probe and floor, rounded to three decimals as in the paper. The
  normalized gains are computed from the unrounded scores, so recomputing
  them from this table can differ from `normalized_gain_by_field.csv` by
  about .002.
- human_ceilings.csv: per field, the floor F; the judge's mean score on the
  clips that human listeners confirmed render the field (`judge_mean`) with
  its bootstrap 95% interval (`judge_mean_lo`, `judge_mean_hi`); the ceiling
  C, the upper end of that interval (capped at 1); the number of listening
  units and how many were confirmed; and whether the field enters the
  23-field average. Distance and location are judge-limited and have no
  ceiling.
- reliability_weights.csv: the per-field weights of the reliability-weighted
  aggregate: the judge's validation reliability on the field (leakage-scaled
  gain of the selected probe), normalized to sum to one. Input of
  `analysis/aggregate_scores.py`.

What can be rebuilt from this repository: `raw_scores.csv` and
`model_totals_without_ceiling.csv` are the unmodified output of
`python3 analysis/aggregate_scores.py --root . --out results/rebuild`, run in
the repository root after unpacking `results/per_prompt_scores_v1/` (see the
README there). `python3 analysis/ceiling_normalized_gain.py --root .`
recomputes the normalized gains of `normalized_gain_by_field.csv` and the
23-field means of `model_totals.csv` from the same scores and
`human_ceilings.csv` (within 1e-6 of the released values, since the ceilings
are stored with six decimals). The bootstrap intervals, the human ceilings
and the reliability weights come from the paper's analyses (resampling over
prompts, the listening study, the validation study) and are released here
as values.
