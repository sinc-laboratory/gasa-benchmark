from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_manifest import (
    ANSWER_SETS, EXPECTED_TAILS, PAIRED_PROBES, REQUIRED_CSV_COLUMNS,
    SCHEMA_TAG, WINNER_COLUMNS, crc32_seed, file_md5, sha1_16, write_jsonl,
)

ROOT = Path(__file__).resolve().parents[1]

def find_default_csv(data_dir: Path) -> Path:
    hits = sorted(data_dir.glob("benchmark_prompts_*.csv"))
    if len(hits) != 1:
        raise SystemExit(
            f"Expected exactly one benchmark_prompts_*.csv in {data_dir}, "
            f"found {len(hits)}: {[h.name for h in hits]}. Use --csv."
        )
    return hits[0]

def fail(errors: list[str]) -> None:
    for e in errors[:50]:
        print(f"ERROR: {e}", file=sys.stderr)
    if len(errors) > 50:
        print(f"ERROR: ... and {len(errors) - 50} more", file=sys.stderr)
    raise SystemExit(f"CSV validation failed with {len(errors)} error(s)")

def validate_rows(rows: list[dict]) -> list[str]:
    errors = []

    seen_ids: set[str] = set()
    for row in rows:
        pid = row["prompt_id"].strip()
        if not pid:
            errors.append("empty prompt_id")
            continue
        if pid in seen_ids:
            errors.append(f"duplicate prompt_id {pid}")
        seen_ids.add(pid)

        if not row["prompt"].strip():
            errors.append(f"prompt_id {pid}: empty prompt")

        if row["p_match_target"].strip() != "yes":
            errors.append(f"prompt_id {pid}: p_match_target != yes")
        if not row["p_match_question"].strip():
            errors.append(f"prompt_id {pid}: empty p_match_question")

        winner = row["winner_probe"].strip()
        if winner not in WINNER_COLUMNS:
            errors.append(f"prompt_id {pid}: unknown winner_probe {winner!r}")
            continue
        q_col, t_col, probe = WINNER_COLUMNS[winner]
        question = row[q_col].strip()
        target = row[t_col].strip()
        if not question:
            errors.append(f"prompt_id {pid}: empty {q_col} for winner {winner}")
        if target not in ANSWER_SETS[probe]:
            errors.append(
                f"prompt_id {pid}: {t_col}={target!r} not in {ANSWER_SETS[probe]}"
            )
        for probe_name, q in (("p_match", row["p_match_question"].strip()),
                              (probe, question)):
            tail = EXPECTED_TAILS[ANSWER_SETS[probe_name]]
            if q and not q.endswith(tail):
                errors.append(
                    f"prompt_id {pid}: {probe_name} question does not end with "
                    f"the expected ending {tail!r}; question format changed, "
                    f"review answer extraction before rerunning"
                )
        if winner == "complete" and row["complete_draw"].strip() not in ("add", "remove"):
            errors.append(f"prompt_id {pid}: complete_draw not add/remove")

    pairs: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        winner = row["winner_probe"].strip()
        if winner in ("contrast", "dual"):
            pair_id = row["pair_id"].strip()
            if not pair_id:
                errors.append(f"prompt_id {row['prompt_id']}: {winner} row without pair_id")
                continue
            pairs[(winner, pair_id)].append(row)
    for (winner, pair_id), members in sorted(pairs.items()):
        q_col, t_col, _ = WINNER_COLUMNS[winner]
        if len(members) != 2:
            errors.append(f"{winner} pair {pair_id}: {len(members)} rows, expected 2")
            continue
        a, b = members
        if a[q_col] != b[q_col]:
            errors.append(f"{winner} pair {pair_id}: the two rows do not share the question")
        if a[t_col] == b[t_col]:
            errors.append(f"{winner} pair {pair_id}: both rows have target {a[t_col]!r}")
        if {a["pair_side"], b["pair_side"]} != {"A", "B"}:
            errors.append(f"{winner} pair {pair_id}: pair_side not A/B")
        if a["field"] != b["field"]:
            errors.append(f"{winner} pair {pair_id}: fields differ")

    return errors

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=None,
                        help="benchmark prompts CSV (default: the single "
                             "data/benchmark_prompts_*.csv)")
    parser.add_argument("--outdir", type=Path, default=ROOT / "data" / "manifest")
    args = parser.parse_args()

    csv_path = args.csv or find_default_csv(ROOT / "data")
    dataset_version = file_md5(csv_path)[:8]

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing_cols = [c for c in REQUIRED_CSV_COLUMNS if c not in (reader.fieldnames or [])]
        if missing_cols:
            raise SystemExit(f"{csv_path.name}: missing columns {missing_cols}")
        rows = list(reader)
    if not rows:
        raise SystemExit(f"{csv_path.name}: no data rows")

    errors = validate_rows(rows)
    if errors:
        fail(errors)

    def pid_key(row: dict):
        pid = row["prompt_id"].strip()
        return (0, int(pid)) if pid.isdigit() else (1, pid)

    occurrence: dict[str, int] = {}
    by_text: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_text[row["prompt"].strip()].append(row)
    for text, members in by_text.items():
        for k, row in enumerate(sorted(members, key=pid_key)):
            occurrence[row["prompt_id"].strip()] = k

    prompt_records, query_records = [], []
    for row in rows:
        pid = row["prompt_id"].strip()
        prompt = row["prompt"].strip()
        prompt_hash = sha1_16(prompt)
        occ = occurrence[pid]
        wav_name = f"{prompt_hash}_k{occ}.wav"
        winner = row["winner_probe"].strip()
        q_col, t_col, winner_probe_name = WINNER_COLUMNS[winner]

        prompt_records.append({
            "schema_tag": SCHEMA_TAG,
            "dataset_version": dataset_version,
            "prompt_id": pid,
            "field": row["field"],
            "prompt_type": row["prompt_type"],
            "value": row["value"],
            "distractor": row["distractor"],
            "prompt": prompt,
            "prompt_hash": prompt_hash,
            "text_occurrence": occ,
            "wav_name": wav_name,
            "pair_id": row["pair_id"],
            "pair_side": row["pair_side"],
            "anchor_object": row["anchor_object"],
            "anchor_action": row["anchor_action"],
            "winner_probe": winner_probe_name,
            "natural_rare": row["natural_rare"],
            "complete_draw": row["complete_draw"],
        })

        for probe, question, target in (
            ("p_match", row["p_match_question"].strip(), row["p_match_target"].strip()),
            (winner_probe_name, row[q_col].strip(), row[t_col].strip()),
        ):
            query_records.append({
                "schema_tag": SCHEMA_TAG,
                "dataset_version": dataset_version,
                "query_id": f"{pid}::{probe}",
                "prompt_id": pid,
                "prompt_hash": prompt_hash,
                "wav_name": wav_name,
                "field": row["field"],
                "probe": probe,
                "question": question,
                "target": target,
                "answer_set": list(ANSWER_SETS[probe]),
                "question_hash": sha1_16(question),
                "pair_id": row["pair_id"] if probe in PAIRED_PROBES else "",
                "natural_rare": row["natural_rare"],
            })

    by_qhash: dict[str, list[dict]] = defaultdict(list)
    for q in query_records:
        by_qhash[q["question_hash"]].append(q)
    control_records = []
    for qhash in sorted(by_qhash):
        members = by_qhash[qhash]
        answer_sets = {tuple(m["answer_set"]) for m in members}
        if len(answer_sets) != 1:
            raise SystemExit(f"question_hash {qhash}: inconsistent answer sets")
        control_records.append({
            "schema_tag": SCHEMA_TAG,
            "dataset_version": dataset_version,
            "control_id": f"ctrl::{qhash}",
            "question": members[0]["question"],
            "question_hash": qhash,
            "answer_set": members[0]["answer_set"],
            "noise_seed": crc32_seed(f"gaussian_noise:{qhash}"),
            "n_queries": len(members),
            "probes": sorted({m["probe"] for m in members}),
            "prompt_ids": sorted({m["prompt_id"] for m in members}, key=int),
        })

    outdir = args.outdir
    write_jsonl(outdir / "manifest_prompts.jsonl", prompt_records)
    write_jsonl(outdir / "manifest_queries.jsonl", query_records)
    write_jsonl(outdir / "manifest_control.jsonl", control_records)

    field_counts = Counter(r["field"] for r in prompt_records)
    winner_counts = Counter(r["winner_probe"] for r in prompt_records)
    probe_counts = Counter(q["probe"] for q in query_records)
    n_unique_texts = len({r["prompt_hash"] for r in prompt_records})
    summary = {
        "schema_tag": SCHEMA_TAG,
        "csv": csv_path.name,
        "csv_md5": file_md5(csv_path),
        "dataset_version": dataset_version,
        "n_prompts": len(prompt_records),
        "n_unique_prompt_texts": n_unique_texts,
        "n_clips_per_model": len(prompt_records),
        "n_fields": len(field_counts),
        "n_queries": len(query_records),
        "n_control_questions": len(control_records),
        "winner_probe_prompts": dict(sorted(winner_counts.items())),
        "query_probe_counts": dict(sorted(probe_counts.items())),
        "natural_rare": dict(Counter(r["natural_rare"] for r in prompt_records)),
        "manifest_md5": {
            "manifest_prompts.jsonl": file_md5(outdir / "manifest_prompts.jsonl"),
            "manifest_queries.jsonl": file_md5(outdir / "manifest_queries.jsonl"),
            "manifest_control.jsonl": file_md5(outdir / "manifest_control.jsonl"),
        },
    }
    with open(outdir / "manifest_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    lines = [
        f"benchmark run manifest build ({SCHEMA_TAG})",
        f"csv: {csv_path.name}  md5: {summary['csv_md5']}  dataset_version: {dataset_version}",
        f"prompts: {summary['n_prompts']}  fields: {summary['n_fields']}",
        f"clips per model: {summary['n_clips_per_model']} (one per row; "
        f"{n_unique_texts} unique texts, repeats get occurrence-indexed "
        f"independent clips)",
        f"queries: {summary['n_queries']} (2 per prompt: p_match + winner)",
        f"control questions (unique text): {summary['n_control_questions']}",
        f"winner probe over prompts: {summary['winner_probe_prompts']}",
        f"query counts by probe: {summary['query_probe_counts']}",
        f"natural/rare: {summary['natural_rare']}",
        "per-field prompt counts:",
    ]
    lines += [f"  {field}: {n}" for field, n in sorted(field_counts.items())]
    lines += ["manifest md5:"]
    lines += [f"  {k}: {v}" for k, v in summary["manifest_md5"].items()]
    report = "\n".join(lines) + "\n"
    with open(outdir / "build_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"ALL CHECKS PASSED, manifests written to {outdir}")

if __name__ == "__main__":
    main()
