from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_manifest import load_control, load_queries

ROOT = Path(__file__).resolve().parents[1]

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("real", "gaussian_noise"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--scores", type=Path, default=None)
    parser.add_argument("--queries", type=Path,
                        default=ROOT / "data" / "manifest" / "manifest_queries.jsonl")
    parser.add_argument("--control", type=Path,
                        default=ROOT / "data" / "manifest" / "manifest_control.jsonl")
    args = parser.parse_args()

    if args.mode == "real":
        if not args.model:
            raise SystemExit("--mode real requires --model")
        expected = load_queries(args.queries)
        id_key = "query_id"
        scores_path = args.scores or (ROOT / "scores" / args.model / "scores_real.jsonl")
    else:
        expected = load_control(args.control)
        id_key = "control_id"
        scores_path = args.scores or (ROOT / "scores" / "control" / "scores_gaussian_noise.jsonl")

    problems: list[str] = []
    rows, parse_errors = [], 0
    with open(scores_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                parse_errors += 1
    if parse_errors:
        problems.append(f"{parse_errors} unparseable line(s)")

    expected_ids = [e[id_key] for e in expected]
    got_ids = [r.get(id_key) for r in rows]
    dup = [i for i, n in Counter(got_ids).items() if n > 1]
    missing = sorted(set(expected_ids) - set(got_ids))
    extra = sorted(set(got_ids) - set(expected_ids))
    if dup:
        problems.append(f"{len(dup)} duplicated id(s), e.g. {dup[:3]}")
    if missing:
        problems.append(f"{len(missing)} missing id(s), e.g. {missing[:3]}")
    if extra:
        problems.append(f"{len(extra)} unexpected id(s), e.g. {extra[:3]}")

    for key in ("schema_tag", "mode", "judge_model", "tta_model", "dataset_version"):
        vals = {json.dumps(r.get(key)) for r in rows}
        if len(vals) > 1:
            problems.append(f"non-uniform {key}: {sorted(vals)[:4]}")
    expected_version = expected[0]["dataset_version"]
    if rows and rows[0].get("dataset_version") != expected_version:
        problems.append(
            f"dataset_version mismatch: scores {rows[0].get('dataset_version')} "
            f"vs manifest {expected_version}"
        )
    if args.mode == "real" and rows and rows[0].get("tta_model") != args.model:
        problems.append(f"tta_model {rows[0].get('tta_model')!r} != {args.model!r}")

    qc = Counter()
    for r in rows:
        for flag, val in (r.get("qc_flags") or {}).items():
            if val:
                qc[flag] += 1

    print(f"scores: {scores_path}")
    print(f"rows: {len(rows)} expected: {len(expected)} parse_errors: {parse_errors}")
    print(f"qc flag counts: {dict(qc) or 0}")

    if args.mode == "real":
        by_probe = defaultdict(list)
        exp_by_id = {e[id_key]: e for e in expected}
        target_mismatch = 0
        for r in rows:
            e = exp_by_id.get(r.get(id_key))
            if e and r.get("target") != e["target"]:
                target_mismatch += 1
            if "p_target" in r and "correct" in r:
                by_probe[r.get("probe")].append((r["p_target"], r["correct"]))
        if target_mismatch:
            problems.append(f"{target_mismatch} row(s) with target != manifest target")
        print("per-probe sanity (mean p_target / hit rate / n):")
        for probe in sorted(by_probe):
            vals = by_probe[probe]
            mp = sum(v for v, _ in vals) / len(vals)
            hr = sum(1 for _, c in vals if c) / len(vals)
            print(f"  {probe}: {mp:.3f} / {hr:.3f} / {len(vals)}")

    if problems:
        for p in problems:
            print(f"VERIFY FAIL: {p}", file=sys.stderr)
        raise SystemExit(1)
    print("ALL CHECKS PASSED")

if __name__ == "__main__":
    main()
