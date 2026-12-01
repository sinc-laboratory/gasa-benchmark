from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_manifest import crc32_seed, file_md5, sha1_16, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_ROOT_DEFAULT = Path("data/audiocaps")
EXTENSIONS = (".flac", ".wav", ".mp3", ".m4a", ".ogg")
CLIP_SECONDS = 10
FIELD_TAG = "audiocaps_test"
WINNER_TAG = "none"
SCHEMA_NOTE = "ref manifest reuses the stage-00 prompt-manifest schema"

def ms_int(value: str) -> int:
    return int(round(float(str(value).strip()) * 1000))

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--public-root", type=Path, default=PUBLIC_ROOT_DEFAULT)
    parser.add_argument("--split", default="test")
    parser.add_argument("--outdir", type=Path,
                        default=ROOT / "data" / "manifest_ref")
    args = parser.parse_args()

    csv_path = args.public_root / f"{args.split}.csv"
    audio_dir = args.public_root / args.split
    if not csv_path.exists():
        raise SystemExit(f"missing public csv: {csv_path}")
    if not audio_dir.is_dir():
        raise SystemExit(f"missing public audio dir: {audio_dir}")

    dataset_version = file_md5(csv_path)[:16]

    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            youtube_id = str(row.get("youtube_id") or "").strip()
            caption = " ".join(str(row.get("caption") or "").split())
            if not youtube_id or not caption:
                continue
            try:
                start_ms = ms_int(row.get("start_time", ""))
            except ValueError:
                continue
            stem = f"{youtube_id}_{start_ms}_{start_ms + CLIP_SECONDS * 1000}"
            rows.append({
                "audiocap_id": str(row.get("audiocap_id") or "").strip(),
                "youtube_id": youtube_id,
                "start_time": str(row.get("start_time") or "").strip(),
                "caption": caption,
                "stem": stem,
            })

    by_stem: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_stem[r["stem"]].append(r)

    found: dict[str, Path] = {}
    missing: list[str] = []
    for stem in sorted(by_stem):
        hit = next((audio_dir / f"{stem}{ext}" for ext in EXTENSIONS
                    if (audio_dir / f"{stem}{ext}").exists()), None)
        if hit is None:
            missing.append(stem)
        else:
            found[stem] = hit

    manifest: list[dict] = []
    clip_map: list[dict] = []
    occurrence: dict[str, int] = defaultdict(int)
    for stem in sorted(found):
        cands = sorted(by_stem[stem], key=lambda r: r["audiocap_id"])
        pick = random.Random(crc32_seed(f"refpick:{stem}")).choice(cands)
        h = sha1_16(pick["caption"])
        k = occurrence[h]
        occurrence[h] += 1
        wav_name = f"{h}_k{k}.wav"
        manifest.append({
            "prompt_id": f"ref_{pick['audiocap_id']}",
            "prompt": pick["caption"],
            "prompt_hash": h,
            "wav_name": wav_name,
            "field": FIELD_TAG,
            "winner_probe": WINNER_TAG,
            "dataset_version": dataset_version,
        })
        clip_map.append({
            "stem": stem,
            "source_file": str(found[stem].relative_to(args.public_root)),
            "audiocap_id": pick["audiocap_id"],
            "n_captions": len(cands),
            "wav_name": wav_name,
            "caption": pick["caption"],
        })

    args.outdir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.outdir / "manifest_prompts_ref.jsonl", manifest)
    with open(args.outdir / "ref_clip_map.csv", "w", newline="",
              encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(clip_map[0].keys()))
        writer.writeheader()
        writer.writerows(clip_map)

    report = [
        f"public csv: {csv_path} (md5-16 {dataset_version})",
        f"csv caption rows kept: {len(rows)}",
        f"unique clips (stems): {len(by_stem)}",
        f"clips with audio found: {len(found)}",
        f"clips missing audio: {len(missing)}",
        f"manifest rows (one caption per clip): {len(manifest)}",
        f"duplicate caption texts across clips: "
        f"{sum(1 for v in occurrence.values() if v > 1)}",
        SCHEMA_NOTE,
    ]
    (args.outdir / "ref_build_report.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    if missing:
        (args.outdir / "ref_missing_stems.txt").write_text(
            "\n".join(missing) + "\n", encoding="utf-8")
        print(f"missing stems written to {args.outdir / 'ref_missing_stems.txt'}")

if __name__ == "__main__":
    main()
