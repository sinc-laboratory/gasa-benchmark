from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_manifest import (
    EXPECTED_TAILS, crc32_seed, file_md5, load_queries, sha1_16, write_jsonl,
)

ROOT = Path(__file__).resolve().parents[1]

CHOICE_PROBES = ("p_contrast", "p_complete", "dual_pair")

VERSIONS = {
    "v1": {"ab": (1, 0), "abcd": (1, 2, 3, 0)},
    "v2": {"abcd": (2, 3, 0, 1)},
    "v3": {"abcd": (3, 0, 1, 2)},
}

def parse_choice(question: str, letters: tuple[str, ...]) -> tuple[str, list[str], str]:
    tail = EXPECTED_TAILS[letters]
    if not question.endswith(" " + tail):
        raise SystemExit(f"question does not end with the expected ending: {question!r}")
    body = question[: -len(tail) - 1]
    idxs = []
    for letter in letters:
        marker = f" {letter}: "
        if body.count(marker) != 1:
            raise SystemExit(f"marker {marker!r} not unique in: {question!r}")
        idxs.append(body.index(marker))
    if idxs != sorted(idxs):
        raise SystemExit(f"option markers out of order in: {question!r}")
    stem = body[: idxs[0]]
    opts = []
    for j, letter in enumerate(letters):
        start = idxs[j] + len(f" {letter}: ")
        end = idxs[j + 1] if j + 1 < len(letters) else len(body)
        opts.append(body[start:end])
    return stem, opts, tail

def build_choice(stem: str, opts: list[str], letters: tuple[str, ...], tail: str) -> str:
    parts = [stem]
    for letter, opt in zip(letters, opts):
        parts.append(f" {letter}: {opt}")
    parts.append(" " + tail)
    return "".join(parts)

def shuffle_row(row: dict, perm: tuple[int, ...], version: str) -> dict:
    letters = tuple(row["answer_set"])
    stem, opts, tail = parse_choice(row["question"], letters)

    rebuilt = build_choice(stem, opts, letters, tail)
    if rebuilt != row["question"]:
        raise SystemExit(f"round-trip mismatch for {row['query_id']}")

    new_opts = [opts[perm[i]] for i in range(len(letters))]
    new_question = build_choice(stem, new_opts, letters, tail)

    old_idx = letters.index(row["target"])
    new_idx = perm.index(old_idx)
    new_target = letters[new_idx]
    if new_opts[new_idx] != opts[old_idx]:
        raise SystemExit(f"target content changed for {row['query_id']}")

    back = [new_opts[perm.index(i)] for i in range(len(letters))]
    if build_choice(stem, back, letters, tail) != row["question"]:
        raise SystemExit(f"inverse permutation failed for {row['query_id']}")

    out = dict(row)
    out["question"] = new_question
    out["target"] = new_target
    out["question_hash"] = sha1_16(new_question)
    out["shuffle_version"] = version
    out["orig_question_hash"] = row["question_hash"]
    out["option_perm"] = "".join(letters[i] for i in perm)
    return out

def build_control(rows: list[dict], version: str, dataset_version: str) -> list[dict]:
    by_qhash: dict[str, list[dict]] = defaultdict(list)
    for q in rows:
        by_qhash[q["question_hash"]].append(q)
    records = []
    for qhash in sorted(by_qhash):
        members = by_qhash[qhash]
        answer_sets = {tuple(m["answer_set"]) for m in members}
        if len(answer_sets) != 1:
            raise SystemExit(f"question_hash {qhash}: inconsistent answer sets")
        records.append({
            "schema_tag": members[0]["schema_tag"],
            "dataset_version": dataset_version,
            "control_id": f"ctrl::{qhash}",
            "question": members[0]["question"],
            "question_hash": qhash,
            "answer_set": members[0]["answer_set"],
            "noise_seed": crc32_seed(f"gaussian_noise:{qhash}"),
            "n_queries": len(members),
            "probes": sorted({m["probe"] for m in members}),
            "prompt_ids": sorted({m["prompt_id"] for m in members}, key=int),
            "shuffle_version": version,
            "orig_question_hash": members[0]["orig_question_hash"],
        })
    return records

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=Path,
                        default=ROOT / "data" / "manifest" / "manifest_queries.jsonl")
    parser.add_argument("--outdir", type=Path,
                        default=ROOT / "data" / "manifest_shuffled")
    args = parser.parse_args()

    queries = load_queries(args.queries)
    dataset_version = queries[0]["dataset_version"]
    choice = [q for q in queries if q["probe"] in CHOICE_PROBES]
    ab = [q for q in choice if len(q["answer_set"]) == 2]
    abcd = [q for q in choice if len(q["answer_set"]) == 4]
    if len(ab) + len(abcd) != len(choice):
        raise SystemExit("unexpected answer_set size among choice queries")

    orig_hashes = {q["question_hash"] for q in queries}
    all_new_hashes: set[str] = set()
    outdir = args.outdir
    report_lines = [
        f"shuffled-queries build (source dataset_version={dataset_version})",
        f"queries total={len(queries)} choice={len(choice)} "
        f"(ab={len(ab)} dual={len(abcd)}) yes/no untouched={len(queries) - len(choice)}",
    ]
    outputs: dict[str, Path] = {}

    seen_positions: dict[tuple[str, int], set[int]] = defaultdict(set)
    qsize: dict[str, int] = {}
    for q in abcd + ab:
        qsize[q["question_hash"]] = len(q["answer_set"])
        for i in range(len(q["answer_set"])):
            seen_positions[(q["question_hash"], i)].add(i)

    for version, spec in VERSIONS.items():
        rows = []
        if "ab" in spec:
            rows += [shuffle_row(q, spec["ab"], version) for q in ab]
        rows += [shuffle_row(q, spec["abcd"], version) for q in abcd]

        by_pair: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for r in rows:
            if r["pair_id"]:
                by_pair[(r["probe"], r["pair_id"])].append(r)
        for key, members in by_pair.items():
            if len(members) != 2:
                raise SystemExit(f"{version}: pair {key} has {len(members)} rows")
            a, b = members
            if a["question"] != b["question"] or a["question_hash"] != b["question_hash"]:
                raise SystemExit(f"{version}: pair {key} no longer shares the question")
            if a["target"] == b["target"]:
                raise SystemExit(f"{version}: pair {key} targets collapsed")

        new_hashes = {r["question_hash"] for r in rows}
        if new_hashes & orig_hashes:
            raise SystemExit(f"{version}: shuffled hash collides with an original hash")
        if new_hashes & all_new_hashes:
            raise SystemExit(f"{version}: shuffled hash repeats an earlier version")
        all_new_hashes |= new_hashes

        perm_abcd = spec["abcd"]
        for r in rows:
            if len(r["answer_set"]) == 4:
                for i in range(4):
                    seen_positions[(r["orig_question_hash"], perm_abcd[i])].add(i)
            else:
                perm_ab = spec["ab"]
                for i in range(2):
                    seen_positions[(r["orig_question_hash"], perm_ab[i])].add(i)

        controls = build_control(rows, version, dataset_version)
        q_path = outdir / f"queries_{version}.jsonl"
        c_path = outdir / f"control_{version}.jsonl"
        write_jsonl(q_path, rows)
        write_jsonl(c_path, controls)
        outputs[f"queries_{version}.jsonl"] = q_path
        outputs[f"control_{version}.jsonl"] = c_path
        probe_counts = Counter(r["probe"] for r in rows)
        report_lines.append(
            f"{version}: rows={len(rows)} {dict(sorted(probe_counts.items()))} "
            f"unique_questions={len(controls)}"
        )

    for (qhash, opt_idx), positions in seen_positions.items():
        expected = set(range(qsize[qhash]))
        if positions != expected:
            raise SystemExit(
                f"Latin check failed for question {qhash} option {opt_idx}: "
                f"positions {sorted(positions)}"
            )

    report_lines.append("md5:")
    for name, path in sorted(outputs.items()):
        report_lines.append(f"  {name}: {file_md5(path)}")
    report = "\n".join(report_lines) + "\n"
    with open(outdir / "build_report_shuffled.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print("ALL CHECKS PASSED")

if __name__ == "__main__":
    main()
