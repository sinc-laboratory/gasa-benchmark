# GASA: Generative Audio Structured Alignment benchmark

GASA measures how well text-to-audio (TTA) models follow the fine-grained
structure of a prompt. Prompts are built over 25 controllable fields
(object, action, loudness, distance, temporal sequence, ...); each generated
clip is scored by an audio language model judge answering two questions per
prompt: a global text-audio match question (the Match probe; `p_match` in the
data files) and the probe selected for the field in the validation study
(`winner_probe` in the data files). Scores are floored against a
Gaussian-noise control, so a model only earns credit for audio the judge can
actually hear, and normalized against a human-measured ceiling per field, so
fields with different judge reliability are put on one scale.

Demo page with audio examples: https://sinc-lab.com/gasa-demo/

## Leaderboard

Eleven models, three generation seeds, choice-option orders averaged. Judge:
Qwen3-Omni. Dataset: benchmark_prompts v1 (dataset_version 4df897c3), 2,500
prompts, 25 fields x 100. Full tables in `results/benchmark_results_v1/`.

The normalized gain is the benchmark's headline number: the
per-field score S is normalized as (S - F) / (C - F), where F is the
Gaussian-noise floor of the field and C the ceiling measured on clips that
human listeners confirmed render the field, averaged over the 23 fields with
a usable ceiling (distance and location have none; see
`results/benchmark_results_v1/human_ceilings.csv`). The intervals are
bootstrap 95% intervals over prompts. "Without ceiling" is (S - F) / (1 - F)
averaged over all 25 fields.

| rank | model | normalized gain (23 fields) | 95% CI | without ceiling (25 fields) | raw mean | Match |
|---|---|---|---|---|---|---|
| 1 | EzAudio | 0.401 | [0.381, 0.422] | 0.321 | 0.406 | 0.840 |
| 2 | TangoFlux | 0.394 | [0.373, 0.415] | 0.322 | 0.410 | 0.811 |
| 3 | Stable Audio 3 Medium | 0.343 | [0.323, 0.363] | 0.277 | 0.367 | 0.713 |
| 4 | Tango 2 | 0.342 | [0.321, 0.361] | 0.288 | 0.378 | 0.777 |
| 5 | AudioX | 0.335 | [0.316, 0.356] | 0.269 | 0.361 | 0.773 |
| 6 | Stable Audio 3 SFX | 0.328 | [0.308, 0.347] | 0.270 | 0.361 | 0.742 |
| 7 | Stable Audio Open | 0.325 | [0.305, 0.344] | 0.263 | 0.355 | 0.729 |
| 8 | MMAudio | 0.301 | [0.283, 0.320] | 0.246 | 0.340 | 0.702 |
| 9 | AudioGen | 0.300 | [0.281, 0.318] | 0.249 | 0.346 | 0.738 |
| 10 | AudioLDM 2 | 0.278 | [0.260, 0.295] | 0.229 | 0.323 | 0.680 |
| 11 | MAGNeT | 0.263 | [0.244, 0.280] | 0.226 | 0.324 | 0.724 |

Notes: EzAudio and TangoFlux are statistically indistinguishable at the top
(the bootstrap interval of their gap spans zero). Replacing the judge changes
absolute scores but not the ranking story: after rescoring the complete
benchmark under the full protocol with two alternate judges
(Qwen2.5-Omni-7B, AudioFlamingo-Next), their rankings by the normalized gain
without the ceiling correlate with the primary judge's at Spearman rho = .95
and .89, with the same top pair and the same bottom pair.

Model names in the data files: `ezaudio` EzAudio, `tangoflux` TangoFlux,
`sa3medium` Stable Audio 3 Medium, `tango2` Tango 2, `audiox` AudioX,
`sa3sfx` Stable Audio 3 SFX, `stableaudio` Stable Audio Open, `mmaudio`
MMAudio, `audiogen` AudioGen, `audioldm2` AudioLDM 2, `magnet` MAGNeT.

Model setup: every model runs with the settings in `scripts/01_generate_audio.py`
and `scripts/01_generate_audio_sa3.py`. Two settings deviate from library
defaults on purpose. The two Stable Audio 3 variants are prompted with the
prefix `TrackType: SFX, ` that their authors recommend for sound-effect
generation; the prefix is added to a copy of the prompt manifest
(`scripts/make_prefixed_manifest_sa3.py`), so the prompt text scored by the
judge is unchanged. MAGNeT (`facebook/audio-magnet-medium`) is decoded with
the sound-effect sampling preset of its paper (top-p 0.8, temperature 3.5,
classifier-free guidance 20 annealed to 1) instead of the music preset that
the library applies by default.

## Installation

```
git clone https://github.com/sinc-laboratory/gasa-benchmark.git
cd gasa-benchmark
conda create -y -p ./envs/judge python=3.10
conda activate ./envs/judge
pip install -r requirements.txt
```

Scoring needs one 80 GB GPU (A100 class) for the Qwen3-Omni-30B-A3B judge;
generation requirements depend on the TTA model. Stable Audio 3 generation
needs the `stable_audio_3` package from its authors' repository (the Medium
variant also needs flash-attn 2).

Every stage runs directly with `python3 scripts/...`. The SLURM launchers in
`runs/` are the ones we used on our cluster: they activate conda environments
by name (`qwen3-omni-env` for the judge, separate environments for the TTA
models) and
run offline (`HF_HUB_OFFLINE=1`), so the model weights must already be in the
Hugging Face cache. Change the `conda activate` line to your own environment
before using them.

## Evaluate your own model

You do not need our generation code. GASA scores any folder of clips that
follows the manifest naming:

1. Build the run manifest once: `bash runs/run_00_manifest.sh`. This reads
   `data/benchmark_prompts_v1.csv` and writes `data/manifest/`, including
   one row per prompt with its `prompt_hash`.
2. Generate one 10 s, 16 kHz mono clip per manifest row with your model and
   save it as `audio/<your_model>/<prompt_hash>_k<occurrence>.wav`
   (names come straight from `data/manifest/manifest_prompts.jsonl`). Do
   not loudness-normalize: loudness is a tested field.
3. Score: `python3 scripts/02_evaluate_benchmark.py --mode real --model
   <your_model> --preflight`, then the same command without `--preflight`.
4. Run the control once per dataset version:
   `python3 scripts/02_evaluate_benchmark.py --mode gaussian_noise`
   (reused across models).
5. Verify and aggregate: `python3 scripts/verify_outputs.py --mode real
   --model <your_model>`, then `python3 scripts/03_aggregate_results.py
   --results-dir . --out results/<your_run> --models <your_model>`. This
   writes `model_summary.csv` (the normalized gain without the ceiling, the
   raw mean and Match for this run) and `field_scores.csv` (per field: the
   probe, the score and its floor, and Match on the field's prompts). The
   normalized gain is the mean over the 23 fields of
   (`score` - `floor`) / (`ceiling` - `floor`), with the ceilings from
   `results/benchmark_results_v1/human_ceilings.csv`.

A run like this uses one generation seed and the original option order. The
leaderboard averages three seeds and permuted option orders, so its numbers
differ slightly from a single run of the same model. For the full protocol,
repeat steps 2 and 3 with seed tags s1 and s2
(`scripts/01_generate_audio.py --seed-tag`), score the shuffled option orders
(`scripts/08_build_shuffled_queries.py`), and aggregate with
`analysis/aggregate_scores.py`.

`scripts/verify_audio.py` checks clips produced by
`scripts/01_generate_audio.py` (it reads the `audio_index.jsonl` that script
writes); it does not apply to clips generated with other code.

## Use new prompts (new dataset version)

Put the new CSV in `data/`, remove the old one, rerun stage 00, then
regenerate and rescore. Clips are content-addressed
(`<prompt_hash>_k<occurrence>.wav`), so audio for unchanged texts is
reused automatically and a clip can never be paired with the wrong text.
The control run is per dataset version.

## Repository layout

```
data/          benchmark_prompts_v1.csv (prompts and judge questions) + manifest/ (stage 00 output;
               manifest_prompts_sa3_prefixed.jsonl = the Stable Audio 3 copy with the prefix)
scripts/       00 manifest / 01 generate (01_generate_audio_sa3.py for Stable Audio 3) /
               02 evaluate / 03 aggregate one run / 04-06 CLAP and reference-set tracks /
               08 shuffled option orders / verify_audio.py, verify_outputs.py /
               lib_manifest.py, qwen3_adapter.py (shared helpers)
runs/          launchers for a SLURM cluster (submit from the repository root)
analysis/      aggregate_scores.py (combines seeds and option orders into the released tables),
               ceiling_normalized_gain.py (normalized gain per model and field)
results/       benchmark_results_v1/ (the tables behind the leaderboard, human ceilings)
               per_prompt_scores_v1/ (the per-prompt judge scores behind them, 12 archives)
audio/<model>/ generated clips (not in git)
scores/        per-model score JSONLs + control (not in git)
```

## Prompt file

`data/benchmark_prompts_v1.csv` has one row per prompt (2,500 rows). Two rows
with the same `pair_id` form a minimal pair (`pair_side` A and B).

- `prompt_id`, `field`, `pair_id`, `pair_side`: identifiers.
- `prompt`: the text given to the TTA model. `value`: the field value the
  prompt expresses (a label; the judge never sees it).
- `winner_probe`: the probe selected for the field in the validation study
  (`contrast`, `target`, `complete` or `dual`; written `p_contrast`,
  `p_target`, `p_complete` and `dual_pair` in the manifests and score files).
  Each prompt is scored with this probe and with Match.
- `p_match_question`, `p_target_question`, `p_contrast_question`,
  `p_complete_question`, `dual_pair_question` and the matching `*_target`
  columns: the judge question of each probe and its correct answer. Only the
  Match columns and the columns of the selected probe are filled.
- `natural_rare`: whether the prompt is a typical combination of source,
  action and value (`natural`) or an uncommon one (`rare`); not used in
  scoring.
- `prompt_type`, `anchor_object`, `anchor_action`, `distractor`,
  `complete_draw`, `add_event`, `add_position`: construction metadata that
  records how the prompt and its answer options were built; not used in
  scoring.

For the `temporal_concurrency` prompts, the `value` label does not encode the
order of the two events; the prompt text does.

## Per-prompt judge scores

The judge answers behind the released tables are in
`results/per_prompt_scores_v1/` (twelve archives, 18.6 MB): eleven models x
three seeds x option orders plus the Gaussian-noise controls, one row per
query with the judge's option probabilities. Unpacked in the repository
root, `analysis/aggregate_scores.py` rebuilds `raw_scores.csv` and
`model_totals_without_ceiling.csv` in `results/benchmark_results_v1/` byte
for byte, and `analysis/ceiling_normalized_gain.py` recomputes the
normalized gains; see the README there.

## Reference metrics (CLAP / FAD / KAD)

Two side tracks reproduce standard metrics for context: CLAP on the
benchmark's own clips (`scripts/04_clap_own_set.py`) and an AudioCaps-test
reference run scoring CLAP, FAD and KAD against real clips
(`scripts/05_build_ref_set.py`, `scripts/06_prepare_ref_audio.py`,
`runs/run_07_fad_kad.sh`; kadtk needs its own environment: python 3.10, torch
and torchaudio 2.5.1, pip install kadtk). These do not feed the leaderboard;
they are reported alongside it in the paper.

## Versioning and reproducibility

Every score row is stamped with the dataset fingerprint (`dataset_version`,
the first eight hex digits of the prompt CSV's md5); scores from different
CSV versions never mix, and `verify_outputs.py` refuses mismatched stamps.
The released prompt set is v1 (4df897c3).

Per-clip generation seed = crc32("<model>:<prompt_hash>_k<occurrence>") &
0x7FFFFFFF (with ":s1" or ":s2" appended to the key for the seed reruns);
control noise seed = crc32("gaussian_noise:<question_hash>") & 0x7FFFFFFF.
Both are reproducible and independent of row order. The judge runs a single
forward pass per query with the question text verbatim from the CSV, and the
first-token probabilities of the answer options are recorded.

## Data and audio

The prompt CSV is original text authored for this benchmark; the repository
redistributes no third-party audio. Generated clips are outputs of the
respective TTA models and stay out of git; users produce their own audio
when evaluating a model.

## Citation

```bibtex
@misc{zhang2026gasa,
  title  = {GASA: A Structured Alignment Benchmark for Text-to-Audio Generation},
  author = {Zhang, Yuan and Sridhar, Sripathi and Hoover, Amy K. and Gaudl, Swen E. and Nelson, Mark J. and Cartwright, Mark},
  year   = {2026},
  note   = {Under review}
}
```

## Contact

Open a GitHub issue.

## License

Code: MIT License (see `LICENSE`). Data (prompts, manifests, result tables, and per-prompt scores): CC BY 4.0.
