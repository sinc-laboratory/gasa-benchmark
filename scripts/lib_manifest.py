from __future__ import annotations

import hashlib
import json
import zlib
from pathlib import Path

SCHEMA_TAG = "genbench_manifest_v0.1"

WINNER_COLUMNS = {
    "target": ("p_target_question", "p_target_target", "p_target"),
    "contrast": ("p_contrast_question", "p_contrast_target", "p_contrast"),
    "complete": ("p_complete_question", "p_complete_target", "p_complete"),
    "dual": ("dual_pair_question", "dual_pair_target", "dual_pair"),
}

ANSWER_SETS = {
    "p_match": ("yes", "no"),
    "p_target": ("yes", "no"),
    "p_contrast": ("A", "B"),
    "p_complete": ("A", "B"),
    "dual_pair": ("A", "B", "C", "D"),
}

EXPECTED_TAILS = {
    ("yes", "no"): "Please answer yes or no.",
    ("A", "B"): "Please answer with the letter only (A or B).",
    ("A", "B", "C", "D"): "Please answer with the letter only (A, B, C, or D).",
}

REQUIRED_CSV_COLUMNS = [
    "prompt_id", "field", "prompt_type", "value", "distractor", "prompt",
    "p_match_question", "p_target_question", "p_contrast_question",
    "p_complete_question", "dual_pair_question",
    "p_match_target", "p_target_target", "p_contrast_target",
    "p_complete_target", "dual_pair_target",
    "winner_probe", "natural_rare", "pair_id", "pair_side",
    "anchor_object", "anchor_action", "complete_draw",
]

PAIRED_PROBES = ("p_contrast", "dual_pair")

def sha1_16(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]

def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def crc32_seed(key: str) -> int:
    return zlib.crc32(key.encode("utf-8")) & 0x7FFFFFFF

def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{i}: bad JSON line: {exc}") from exc
    return rows

def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)

def _require_keys(rows: list[dict], keys: tuple[str, ...], what: str) -> list[dict]:
    for i, row in enumerate(rows):
        missing = [k for k in keys if k not in row]
        if missing:
            raise ValueError(f"{what} row {i}: missing keys {missing}")
    return rows

def load_prompts(path: Path) -> list[dict]:
    return _require_keys(
        read_jsonl(path),
        ("prompt_id", "prompt", "prompt_hash", "wav_name", "field",
         "winner_probe", "dataset_version"),
        "prompt manifest",
    )

def load_queries(path: Path) -> list[dict]:
    return _require_keys(
        read_jsonl(path),
        ("query_id", "prompt_id", "prompt_hash", "wav_name", "field", "probe",
         "question", "target", "answer_set", "question_hash",
         "dataset_version"),
        "query manifest",
    )

def load_control(path: Path) -> list[dict]:
    return _require_keys(
        read_jsonl(path),
        ("control_id", "question", "answer_set", "question_hash", "noise_seed",
         "dataset_version"),
        "control manifest",
    )
