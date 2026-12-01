from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_ROOT_DEFAULT = Path("data/audiocaps")
TARGET_SR = 16000
MIN_SECONDS = 0.5
MAX_SECONDS = 11.0

def audit_wav(path: Path) -> tuple[bool, str, float]:
    try:
        with wave.open(str(path), "rb") as wf:
            sr = int(wf.getframerate())
            channels = int(wf.getnchannels())
            duration = wf.getnframes() / float(sr or 1)
    except Exception as exc:
        return False, f"unreadable:{type(exc).__name__}", 0.0
    if sr != TARGET_SR:
        return False, f"bad_sr:{sr}", duration
    if channels != 1:
        return False, f"bad_channels:{channels}", duration
    if not (MIN_SECONDS <= duration <= MAX_SECONDS):
        return False, f"bad_duration:{duration:.2f}", duration
    return True, "", duration

def convert_ffmpeg(src: Path, dst: Path) -> tuple[bool, str]:
    tmp = dst.with_name(dst.name + ".tmp.wav")
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(src),
           "-ac", "1", "-ar", str(TARGET_SR), "-sample_fmt", "s16", str(tmp)]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except FileNotFoundError:
        return False, "ffmpeg_missing"
    except subprocess.CalledProcessError as exc:
        tmp.unlink(missing_ok=True)
        return False, f"ffmpeg_failed:{exc.returncode}"
    tmp.replace(dst)
    return True, ""

def convert_python(src: Path, dst: Path) -> tuple[bool, str]:
    try:
        import numpy as np
        import soundfile as sf
    except Exception as exc:
        return False, f"python_audio_dependency_missing:{type(exc).__name__}"
    try:
        audio, sr = sf.read(str(src), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        if int(sr) != TARGET_SR:
            import librosa
            mono = librosa.resample(mono, orig_sr=int(sr),
                                    target_sr=TARGET_SR)
        mono = np.clip(mono, -1.0, 1.0)
        tmp = dst.with_name(dst.name + ".tmp.wav")
        sf.write(str(tmp), (mono * 32767.0).astype("int16"), TARGET_SR,
                 subtype="PCM_16")
        tmp.replace(dst)
        return True, ""
    except Exception as exc:
        return False, f"python_convert_failed:{type(exc).__name__}"

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--public-root", type=Path, default=PUBLIC_ROOT_DEFAULT)
    parser.add_argument("--clip-map", type=Path,
                        default=ROOT / "data" / "manifest_ref"
                        / "ref_clip_map.csv")
    parser.add_argument("--outdir", type=Path,
                        default=ROOT / "audio_ref" / "real")
    parser.add_argument("--inventory", type=Path,
                        default=ROOT / "data" / "manifest_ref"
                        / "ref_audio_inventory.jsonl")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    with open(args.clip_map, newline="", encoding="utf-8") as f:
        clips = list(csv.DictReader(f))
    if args.limit:
        clips = clips[: args.limit]
    args.outdir.mkdir(parents=True, exist_ok=True)
    args.inventory.parent.mkdir(parents=True, exist_ok=True)

    counts = {"copied_ok": 0, "already_ok": 0, "failed": 0}
    records = []
    for n, clip in enumerate(clips, 1):
        src = args.public_root / clip["source_file"]
        dst = args.outdir / clip["wav_name"]
        status, problem, duration = "", "", 0.0
        ok_existing, _, dur_existing = (audit_wav(dst) if dst.exists()
                                        else (False, "", 0.0))
        if ok_existing:
            status, duration = "already_ok", dur_existing
            counts["already_ok"] += 1
        else:
            ok, problem = convert_ffmpeg(src, dst)
            if not ok and problem == "ffmpeg_missing":
                ok, problem = convert_python(src, dst)
            if ok:
                ok, problem, duration = audit_wav(dst)
            if ok:
                status = "copied_ok"
                counts["copied_ok"] += 1
            else:
                status = "failed"
                counts["failed"] += 1
                dst.unlink(missing_ok=True)
        records.append({
            "stem": clip["stem"],
            "wav_name": clip["wav_name"],
            "source_file": clip["source_file"],
            "status": status,
            "problem": problem,
            "duration": round(duration, 3),
        })
        if n % 100 == 0:
            print(f"{n}/{len(clips)} {counts}")

    with open(args.inventory, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    print(f"finished: {counts} inventory_rows={len(records)} "
          f"out={args.outdir}")
    if counts["failed"]:
        bad = [r for r in records if r["status"] == "failed"][:5]
        print(f"first failures: {bad}", file=sys.stderr)

if __name__ == "__main__":
    main()
