from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_manifest import load_prompts, read_jsonl

ROOT = Path(__file__).resolve().parents[1]

SILENT_PEAK = 1e-4

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "data" / "manifest" / "manifest_prompts.jsonl")
    parser.add_argument("--audio-root", type=Path, default=None)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--sr", type=int, default=16000)
    args = parser.parse_args()

    import numpy as np
    import soundfile as sf

    prompts = load_prompts(args.manifest)
    dataset_version = prompts[0]["dataset_version"]
    audio_root = args.audio_root or (ROOT / "audio" / args.model)
    expected = {p["wav_name"] for p in prompts}

    problems: list[str] = []
    on_disk = {p.name for p in audio_root.glob("*.wav")}
    missing = sorted(expected - on_disk)
    stray = sorted(on_disk - expected)
    if missing:
        problems.append(f"{len(missing)} manifest wav(s) missing, e.g. {missing[:3]}")
    if stray:

        odd = [s for s in stray if "_k" not in s]
        print(f"note: {len(stray)} wav(s) on disk not in this manifest "
              f"(older-version clips are expected; odd names: {odd[:3]})")

    index_path = audio_root / "audio_index.jsonl"
    idx_rows = read_jsonl(index_path) if index_path.exists() else []
    idx_names = Counter(r.get("wav_name") for r in idx_rows)
    dup_idx = [n for n, c in idx_names.items() if c > 1 and n in expected]
    noidx = sorted(n for n in (expected & on_disk) if n not in idx_names)
    if dup_idx:
        print(f"note: {len(dup_idx)} clip(s) appear more than once in "
              f"audio_index.jsonl (overwrite reruns append; last row wins)")
    if noidx:
        problems.append(f"{len(noidx)} clip(s) missing from audio_index.jsonl, "
                        f"e.g. {noidx[:3]}")
    bad_version = [r["wav_name"] for r in idx_rows
                   if r.get("wav_name") in expected
                   and r.get("dataset_version") != dataset_version]
    if bad_version:
        print(f"note: {len(bad_version)} index row(s) carry an older "
              "dataset_version (text-keyed reuse; clips themselves are valid)")

    n_expected_samples = int(round(args.duration * args.sr))
    bad_format, silent, peaks = [], [], []
    for name in sorted(expected & on_disk):
        path = audio_root / name
        try:
            audio, sr = sf.read(path, dtype="float32")
        except Exception as exc:
            bad_format.append(f"{name}: unreadable ({exc})")
            continue
        if sr != args.sr:
            bad_format.append(f"{name}: sr {sr} != {args.sr}")
        arr = np.asarray(audio)
        if arr.ndim != 1:
            bad_format.append(f"{name}: not mono (shape {arr.shape})")
            continue
        if len(arr) != n_expected_samples:
            bad_format.append(f"{name}: {len(arr)} samples != {n_expected_samples}")
        peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
        peaks.append(peak)
        if peak < SILENT_PEAK:
            silent.append(name)
    if bad_format:
        problems.append(f"{len(bad_format)} malformed clip(s), e.g. {bad_format[:3]}")

    print(f"model={args.model} dataset_version={dataset_version}")
    print(f"manifest clips: {len(expected)}  on disk: {len(expected & on_disk)}  "
          f"missing: {len(missing)}")
    if peaks:
        print(f"peaks: min {min(peaks):.4f} / median {sorted(peaks)[len(peaks)//2]:.4f} "
              f"/ max {max(peaks):.4f}")
    print(f"near-silent clips (peak < {SILENT_PEAK}): {len(silent)}")
    for name in silent[:10]:
        print(f"  silent: {name}")

    if problems:
        for p in problems:
            print(f"VERIFY FAIL: {p}", file=sys.stderr)
        raise SystemExit(1)
    print("ALL CHECKS PASSED (near-silent clips, if any, are model behavior "
          "to carry into analysis, not pipeline errors)")

if __name__ == "__main__":
    main()
