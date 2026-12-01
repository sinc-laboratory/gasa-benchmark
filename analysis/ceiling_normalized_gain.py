import argparse
import collections
import csv
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, default=Path("."),
                help="folder that holds data/manifest/ and the unpacked scores/, scores_s1/, scores_s2/")
ap.add_argument("--ceilings", type=Path,
                default=Path(__file__).resolve().parents[1] / "results/benchmark_results_v1/human_ceilings.csv",
                help="csv with columns field,ceiling,used_in_normalized_gain")
ap.add_argument("--models", default=None,
                help="comma-separated model names (default: the eleven released models)")
ap.add_argument("--out", type=Path, default=Path("results/rebuild/normalized_gain_by_field.csv"))
args = ap.parse_args()
ROOT = args.root
args.out.parent.mkdir(parents=True, exist_ok=True)

MODELS = ["tangoflux", "tango2", "audioldm2", "audiogen", "magnet",
          "ezaudio", "audiox", "stableaudio", "mmaudio", "sa3sfx", "sa3medium"]
if args.models:
    MODELS = [m for m in args.models.split(",") if m]
PAIR_PROBES = {"dual_pair", "p_contrast"}
SEEDS = ["base", "s1", "s2"]
ORIG_DIR = {"base": ROOT / "scores", "s1": ROOT / "scores_s1", "s2": ROOT / "scores_s2"}
SHUF_DIR = {"base": ROOT / "scores/shuffled",
            "s1": ROOT / "scores/shuffled_s1",
            "s2": ROOT / "scores/shuffled_s2"}

def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]

def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)

def orders_for(probe):
    if probe == "dual_pair":
        return ["original", "v1", "v2", "v3"]
    if probe in ("p_contrast", "p_complete"):
        return ["original", "v1"]
    return ["original"]

queries = {q["query_id"]: q for q in load_jsonl(ROOT / "data/manifest/manifest_queries.jsonl")}
by_field = collections.defaultdict(list)
for q in queries.values():
    if q["probe"] != "p_match":
        by_field[q["field"]].append(q)

ceiling = {}
with open(args.ceilings) as f:
    for row in csv.DictReader(f):
        if row["used_in_normalized_gain"] == "1":
            ceiling[row["field"]] = float(row["ceiling"])

floor_q = collections.defaultdict(dict)
ctrl = {r["question_hash"]: r for r in load_jsonl(ROOT / "scores/control/scores_gaussian_noise.jsonl")}
for qid, q in queries.items():
    floor_q[qid]["original"] = ctrl[q["question_hash"]]["option_probs"].get(q["target"], 0.0)
ctrl_v = {k: {r["question_hash"]: r for r in load_jsonl(ROOT / f"scores/shuffled/{k}/control_gaussian_noise.jsonl")}
          for k in ("v1", "v2", "v3")}

score = {}
for seed in SEEDS:
    for m in MODELS:
        per_q = {r["query_id"]: {"original": r["p_target"]} for r in load_jsonl(ORIG_DIR[seed] / m / "scores_real.jsonl")}
        for k in ("v1", "v2", "v3"):
            for r in load_jsonl(SHUF_DIR[seed] / k / f"{m}_scores.jsonl"):
                per_q[r["query_id"]][k] = r["p_target"]
                if k not in floor_q[r["query_id"]]:
                    floor_q[r["query_id"]][k] = ctrl_v[k][r["question_hash"]]["option_probs"].get(r["target"], 0.0)
        score[(seed, m)] = per_q

def cell(m, field):
    qs = by_field[field]
    probe = qs[0]["probe"]
    ords = orders_for(probe)
    if probe in PAIR_PROBES:
        pairs = collections.defaultdict(list)
        for q in qs:
            pairs[q["pair_id"]].append(q["query_id"])
        S = mean(mean(mean(score[(sd, m)][a][o] * score[(sd, m)][b][o] for o in ords) for sd in SEEDS)
                 for a, b in pairs.values())
        F = mean(mean(floor_q[a][o] * floor_q[b][o] for o in ords) for a, b in pairs.values())
    else:
        S = mean(mean(mean(score[(sd, m)][q["query_id"]][o] for o in ords) for sd in SEEDS) for q in qs)
        F = mean(mean(floor_q[q["query_id"]][o] for o in ords) for q in qs)
    return S, F

rows = []
total = {}
for m in MODELS:
    gains = []
    for field in sorted(ceiling):
        S, F = cell(m, field)
        g = (S - F) / (ceiling[field] - F)
        gains.append(g)
        rows.append([m, field, ceiling[field], round(g, 6)])
    total[m] = mean(gains)

with open(args.out, "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["model", "field", "ceiling", "normalized_gain"])
    w.writerows(rows)

print("written", args.out)
for m in sorted(MODELS, key=lambda x: -total[x]):
    print(f"{m:12s} {total[m]:.6f}")
