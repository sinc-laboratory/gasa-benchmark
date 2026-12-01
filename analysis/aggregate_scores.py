import argparse
import collections
import csv
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, default=Path("."),
                help="folder that holds data/manifest/ and the unpacked scores/, scores_s1/, scores_s2/")
ap.add_argument("--weights", type=Path,
                default=Path(__file__).resolve().parents[1] / "results/benchmark_results_v1/reliability_weights.csv",
                help="csv with columns field,reliability_weight (weights sum to 1)")
ap.add_argument("--models", default=None,
                help="comma-separated model names (default: the eleven released models)")
ap.add_argument("--out", type=Path, default=Path("results/rebuild"))
args = ap.parse_args()

ROOT = args.root
OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)

MODELS = ["tangoflux", "tango2", "audioldm2", "audiogen", "magnet",
          "ezaudio", "audiox", "stableaudio", "mmaudio", "sa3sfx", "sa3medium"]
if args.models:
    MODELS = [m for m in args.models.split(",") if m]
PAIR_PROBES = {"dual_pair", "p_contrast"}
CHOICE_PROBES = {"dual_pair", "p_contrast", "p_complete"}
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
    return sum(xs) / len(xs) if xs else float("nan")

def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)

queries = {q["query_id"]: q for q in load_jsonl(ROOT / "data/manifest/manifest_queries.jsonl")}
fields = sorted({q["field"] for q in queries.values()})
winner_probe = {}
for q in queries.values():
    if q["probe"] != "p_match":
        winner_probe[q["field"]] = q["probe"]
assert len(winner_probe) == len(fields)

choice_ids = [qid for qid, q in queries.items() if q["probe"] in CHOICE_PROBES]
dual_ids = {qid for qid, q in queries.items() if len(q["answer_set"]) == 4}
assert dual_ids <= set(choice_ids)

ctrl0 = {r["question_hash"]: r for r in load_jsonl(ROOT / "scores/control/scores_gaussian_noise.jsonl")}
assert all(q["question_hash"] in ctrl0 for q in queries.values()), "control run does not cover every query"
ctrl_v = {}
for k in ("v1", "v2", "v3"):
    rows = load_jsonl(ROOT / f"scores/shuffled/{k}/control_gaussian_noise.jsonl")
    ctrl_v[k] = {r["question_hash"]: r for r in rows}

weights = {}
with open(args.weights) as f:
    for row in csv.DictReader(f):
        weights[row["field"]] = float(row["reliability_weight"])
assert set(weights) == set(fields)
wsum = sum(weights.values())
assert abs(wsum - 1.0) < 1e-3, wsum

score = {}
floor_q = {}

for qid, q in queries.items():
    c = ctrl0[q["question_hash"]]
    floor_q[qid] = {"original": c["option_probs"].get(q["target"], 0.0)}

expect_rows = {"original": len(queries), "v1": len(choice_ids), "v2": len(dual_ids), "v3": len(dual_ids)}

for seed in SEEDS:
    for m in MODELS:
        per_q = {}
        rows = load_jsonl(ORIG_DIR[seed] / m / "scores_real.jsonl")
        assert len(rows) == expect_rows["original"], (seed, m, len(rows))
        assert {r["query_id"] for r in rows} == set(queries), (seed, m, "original id set")
        for r in rows:
            per_q[r["query_id"]] = {"original": r["p_target"]}
        for k in ("v1", "v2", "v3"):
            vrows = load_jsonl(SHUF_DIR[seed] / k / f"{m}_scores.jsonl")
            assert len(vrows) == expect_rows[k], (seed, m, k, len(vrows))
            want = set(choice_ids) if k == "v1" else dual_ids
            assert {r["query_id"] for r in vrows} == want, (seed, m, k, "id set")
            for r in vrows:
                qid = r["query_id"]
                per_q[qid][k] = r["p_target"]
                if k not in floor_q[qid]:
                    assert r["question_hash"] in ctrl_v[k], (k, qid, "shuffled control missing")
                    floor_q[qid][k] = ctrl_v[k][r["question_hash"]]["option_probs"].get(r["target"], 0.0)
        score[(seed, m)] = per_q
print("loaded: 3 seeds x %d models x (%d + %d + %d + %d) rows; all id sets exact"
      % (len(MODELS), expect_rows["original"], expect_rows["v1"], expect_rows["v2"], expect_rows["v3"]))

def orders_for(probe):
    if probe == "dual_pair":
        return ["original", "v1", "v2", "v3"]
    if probe in ("p_contrast", "p_complete"):
        return ["original", "v1"]
    return ["original"]

def cell_score(m, field):
    probe = winner_probe[field]
    fq = [q for q in queries.values() if q["field"] == field and q["probe"] != "p_match"]
    ords = orders_for(probe)
    if probe in PAIR_PROBES:
        pairs = collections.defaultdict(list)
        for q in fq:
            pairs[q["pair_id"]].append(q["query_id"])
        units_s, units_f = [], []
        for pid, sides in pairs.items():
            assert len(sides) == 2, (field, pid)
            a, b = sides
            units_s.append(mean(mean(score[(sd, m)][a][o] * score[(sd, m)][b][o] for o in ords) for sd in SEEDS))
            units_f.append(mean(floor_q[a][o] * floor_q[b][o] for o in ords))
    else:
        units_s = [mean(mean(score[(sd, m)][q["query_id"]][o] for o in ords) for sd in SEEDS) for q in fq]
        units_f = [mean(floor_q[q["query_id"]][o] for o in ords) for q in fq]
    return mean(units_s), mean(units_f)

def match_stats(m):
    ids = [qid for qid, q in queries.items() if q["probe"] == "p_match"]
    s = mean(mean(score[(sd, m)][qid]["original"] for sd in SEEDS) for qid in ids)
    f = mean(floor_q[qid]["original"] for qid in ids)
    return s, f

cells = {}
totals = {}
for m in MODELS:
    gains = {}
    for f in fields:
        S, F = cell_score(m, f)
        cells[(m, f)] = (S, F)
        gains[f] = (S - F) / (1.0 - F)
    match, match_floor = match_stats(m)
    totals[m] = {
        "gain": mean(gains.values()),
        "gain_weighted": sum(weights[f] * gains[f] for f in fields),
        "raw_mean": mean(cells[(m, f)][0] for f in fields),
        "match": match, "match_floor": match_floor,
    }

rows = []
for m in MODELS:
    t = totals[m]
    rows.append([m] + [round(t[k], 6) for k in ("gain", "gain_weighted", "raw_mean", "match", "match_floor")])
write_csv(OUT / "model_totals_without_ceiling.csv",
          ["model", "normalized_gain_without_ceiling", "normalized_gain_without_ceiling_weighted",
           "raw_mean", "match", "match_floor"], rows)

rows = []
for f in fields:
    rows.append([f, winner_probe[f], round(cells[(MODELS[0], f)][1], 3)]
                + [round(cells[(m, f)][0], 3) for m in MODELS])
write_csv(OUT / "raw_scores.csv", ["field", "probe", "floor"] + MODELS, rows)

print("tables written to", OUT)
for m in sorted(MODELS, key=lambda m: -totals[m]["gain"]):
    t = totals[m]
    print(f"{m:12s} without_ceiling={t['gain']:.4f} weighted={t['gain_weighted']:.4f} "
          f"raw_mean={t['raw_mean']:.4f} match={t['match']:.3f}")
