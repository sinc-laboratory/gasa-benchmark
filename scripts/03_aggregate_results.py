import argparse
import collections
import csv
import json
from pathlib import Path

MODELS = ["tangoflux", "tango2", "audioldm2", "audiogen", "magnet",
          "ezaudio", "audiox", "stableaudio", "mmaudio", "sa3sfx", "sa3medium"]
PAIR_PROBES = {"dual_pair", "p_contrast"}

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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True, help="dir containing scores/ and data/")
    ap.add_argument("--out", required=True, help="output dir for tables")
    ap.add_argument("--models", default=",".join(MODELS),
                    help="comma-separated model names to aggregate (scores/<model>/scores_real.jsonl)")
    args = ap.parse_args()
    MODELS[:] = [m for m in args.models.split(",") if m]
    res = Path(args.results_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    queries = {q["query_id"]: q for q in load_jsonl(res / "data/manifest/manifest_queries.jsonl")}
    control = {}
    for row in load_jsonl(res / "scores/control/scores_gaussian_noise.jsonl"):
        control[row["question_hash"]] = row

    def floor_of(q):
        return control[q["question_hash"]]["option_probs"].get(q["target"], 0.0)

    fields = sorted({q["field"] for q in queries.values()})
    probe_of = {}
    for q in queries.values():
        if q["probe"] != "p_match":
            probe_of[q["field"]] = q["probe"]

    field_rows = []
    summary_rows = []
    for model in MODELS:
        scores = {r["query_id"]: r for r in load_jsonl(res / f"scores/{model}/scores_real.jsonl")}
        assert len(scores) == len(queries), (model, len(scores))
        recs = [{"field": q["field"], "probe": q["probe"], "pair_id": q["pair_id"],
                 "s": scores[qid]["p_target"], "f": floor_of(q)} for qid, q in queries.items()]

        gains, raws = [], []
        for field in fields:
            fq = [r for r in recs if r["field"] == field]
            match_q = [r for r in fq if r["probe"] == "p_match"]
            probe_q = [r for r in fq if r["probe"] != "p_match"]
            probe = probe_of[field]
            if probe in PAIR_PROBES:
                pairs = collections.defaultdict(list)
                for r in probe_q:
                    pairs[r["pair_id"]].append(r)
                units = []
                for pid, sides in pairs.items():
                    assert len(sides) == 2, (field, pid)
                    a, b = sides
                    units.append({"s": a["s"] * b["s"], "f": a["f"] * b["f"]})
            else:
                units = probe_q
            score, floor = mean(u["s"] for u in units), mean(u["f"] for u in units)
            gains.append((score - floor) / (1.0 - floor))
            raws.append(score)
            field_rows.append([model, field, probe, len(units), round(score, 6), round(floor, 6),
                               round(mean(r["s"] for r in match_q), 6), round(mean(r["f"] for r in match_q), 6)])

        match_all = [r for r in recs if r["probe"] == "p_match"]
        summary_rows.append([model, round(mean(gains), 6), round(mean(raws), 6),
                             round(mean(r["s"] for r in match_all), 6), round(mean(r["f"] for r in match_all), 6)])

    write_csv(out / "field_scores.csv",
              ["model", "field", "probe", "n_units", "score", "floor", "match", "match_floor"], field_rows)
    write_csv(out / "model_summary.csv",
              ["model", "normalized_gain_without_ceiling", "raw_mean", "match", "match_floor"], summary_rows)

    print(f"wrote tables to {out}")
    print("fields:", len(fields), "| models:", len(MODELS))

if __name__ == "__main__":
    main()
