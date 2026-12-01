# Per-prompt judge scores (v1)

The judge answers behind `results/benchmark_results_v1/`: eleven models,
three generation seeds (base / s1 / s2), the choice probes also under the
shuffled option orders (v1 / v2 / v3), and the Gaussian-noise controls. One
row per query: the option probabilities read from the judge's first token
(`option_probs`), `p_target` (the probability of the correct answer), the
chosen option and `correct`, with the ids that tie the row to
`data/manifest/` and the clip name (`audio_ref`). The rows keep what is
needed to rebuild the tables; the run-time diagnostics that the scoring
script also writes (timing, raw log-probabilities, top-5 tokens,
quality-control flags) are left out. Judge: Qwen3-Omni
(`Qwen/Qwen3-Omni-30B-A3B-Instruct`); prompts: v1 (dataset_version
4df897c3).

```
scores_v1_<model>.tar.gz   scores/<model>/scores_real.jsonl, scores_s1/<model>/, scores_s2/<model>/
                           (5,000 rows each) and scores/shuffled{,_s1,_s2}/v{1,2,3}/<model>_scores.jsonl
                           (1,700 / 900 / 900 rows)
scores_v1_control.tar.gz   scores/control/scores_gaussian_noise.jsonl (3,623 rows) and
                           scores/shuffled/v{1,2,3}/control_gaussian_noise.jsonl (1,000 / 450 / 450)
MD5SUMS.txt                md5 of the twelve archives
```

Unpack in the repository root (the score folders are git-ignored) and
rebuild the tables:

```
for f in results/per_prompt_scores_v1/*.tar.gz; do tar -xzf "$f"; done
python3 analysis/aggregate_scores.py --root . --out results/rebuild
```

The two tables in `results/rebuild/` match `raw_scores.csv` and
`model_totals_without_ceiling.csv` in `results/benchmark_results_v1/` byte
for byte. `scripts/verify_outputs.py` (`--mode real --model <model>` and
`--mode gaussian_noise`) checks the base-seed files in `scores/`.
