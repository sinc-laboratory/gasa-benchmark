from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_manifest import crc32_seed, load_prompts

ROOT = Path(__file__).resolve().parents[1]

MODEL_REGISTRY = {
    "sa3sfx": {
        "hf_repo": "stabilityai/stable-audio-3-small-sfx",
        "sa3_name": "small-sfx",
        "note": "Stable Audio 3 Small-SFX (433M DiT + SAME-S), post-trained",
    },
    "sa3medium": {
        "hf_repo": "stabilityai/stable-audio-3-medium",
        "sa3_name": "medium",
        "note": "Stable Audio 3 Medium (1.4B DiT + SAME-L), post-trained; "
                "requires flash-attn 2",
    },
}

SA3_STEPS = 8


def set_prompt_seed(model_name: str, wav_stem: str,
                    seed_tag: str | None = None) -> int:
    import random

    import numpy as np
    import torch

    key = f"{model_name}:{wav_stem}"
    if seed_tag:
        key = f"{key}:{seed_tag}"
    seed = crc32_seed(key)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def resample_audio(audio, orig_sr: int, target_sr: int):
    import numpy as np

    if orig_sr == target_sr:
        return audio
    from math import gcd
    g = gcd(orig_sr, target_sr)
    try:
        from scipy.signal import resample_poly
        return resample_poly(audio, target_sr // g, orig_sr // g).astype(np.float32)
    except ImportError:
        from scipy.signal import resample as scipy_resample
        n = int(len(audio) * target_sr / orig_sr)
        return scipy_resample(audio, n).astype(np.float32)


def to_mono_1d(audio):
    import numpy as np

    arr = np.asarray(audio)
    arr = np.squeeze(arr)
    if arr.ndim == 2:
        arr = arr.mean(axis=0) if arr.shape[0] < arr.shape[1] else arr.mean(axis=1)
    return arr.astype(np.float32)


def fix_length(audio, n_samples: int):
    import numpy as np

    if len(audio) > n_samples:
        return audio[:n_samples], "trimmed"
    if len(audio) < n_samples:
        return np.pad(audio, (0, n_samples - len(audio))), "padded"
    return audio, "exact"


def load_sa3(model_key: str):
    from stable_audio_3 import StableAudioModel
    return StableAudioModel.from_pretrained(
        MODEL_REGISTRY[model_key]["sa3_name"], device="cuda")


def gen_sa3(model, prompt: str, duration: float, seed: int):
    import torch

    audio = model.generate(
        prompt=prompt,
        duration=duration,
        steps=SA3_STEPS,
        batch_size=1,
        seed=seed,
    )
    if isinstance(audio, torch.Tensor):
        audio = audio.float().cpu().numpy()
    native_sr = int(model.model.sample_rate)
    return to_mono_1d(audio), native_sr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "data" / "manifest" / "manifest_prompts_sa3_prefixed.jsonl")
    parser.add_argument("--outdir", type=Path, default=None,
                        help="default: audio/<model>/")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--limit", type=int, default=None,
                        help="generate at most N missing clips (quick test)")
    parser.add_argument("--seed-tag", default=None,
                        help="multi-seed run tag (e.g. s1): mixed into the "
                             "per-clip seed key; default outdir switches to "
                             "audio_<tag>/<model>/. Omit for the base run.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan and exit (no model load)")
    args = parser.parse_args()

    reg = MODEL_REGISTRY[args.model]
    prompts = load_prompts(args.manifest)
    dataset_version = prompts[0]["dataset_version"]
    audio_dirname = f"audio_{args.seed_tag}" if args.seed_tag else "audio"
    outdir = args.outdir or (ROOT / audio_dirname / args.model)

    clips: dict[str, str] = {}
    for row in prompts:
        if row["wav_name"] in clips:
            raise SystemExit(f"duplicate wav_name {row['wav_name']} in manifest")
        clips[row["wav_name"]] = row["prompt"]

    todo = {w: p for w, p in clips.items()
            if args.overwrite or not (outdir / w).exists()}
    plan = sorted(todo)[: args.limit] if args.limit else sorted(todo)

    tag_note = f" seed_tag={args.seed_tag}" if args.seed_tag else ""
    print(f"model={args.model} ({reg['note']}){tag_note}")
    print(f"dataset_version={dataset_version} rows={len(prompts)} "
          f"clips={len(clips)} existing={len(clips) - len(todo)} "
          f"to_generate={len(plan)} duration={args.duration}s sr={args.sr} "
          f"steps={SA3_STEPS}")
    if args.dry_run:
        print("dry run -- no model load, nothing written")
        return
    if not plan:
        print("nothing to do")
        return

    import numpy as np
    import soundfile as sf

    print(f"loading {args.model} ...")
    t0 = time.time()
    model = load_sa3(args.model)
    print(f"loaded in {time.time() - t0:.1f}s")

    outdir.mkdir(parents=True, exist_ok=True)
    index_path = outdir / "audio_index.jsonl"
    n_samples = int(round(args.duration * args.sr))
    done, failed, clipped = 0, [], 0

    for i, wav_name in enumerate(plan, 1):
        prompt = clips[wav_name]
        stem = wav_name[: -len(".wav")]
        try:
            seed = set_prompt_seed(args.model, stem, args.seed_tag)
            t1 = time.time()
            audio, native_sr = gen_sa3(model, prompt, args.duration, seed)
            audio = resample_audio(audio, native_sr, args.sr)
            audio, length_fix = fix_length(audio, n_samples)
            peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
            if peak > 1.0:
                audio = np.clip(audio, -1.0, 1.0)
                clipped += 1
            tmp = outdir / f"{stem}.tmp.wav"
            sf.write(tmp, audio, args.sr)
            tmp.replace(outdir / wav_name)
            with open(index_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "wav_name": wav_name,
                    "prompt": prompt, "model": args.model, "seed": seed,
                    **({"seed_tag": args.seed_tag} if args.seed_tag else {}),
                    "duration": args.duration, "sr": args.sr,
                    "native_sr": native_sr, "length_fix": length_fix,
                    "peak": round(peak, 4),
                    "steps": SA3_STEPS,
                    "dataset_version": dataset_version,
                    "wall_s": round(time.time() - t1, 2),
                }, ensure_ascii=False) + "\n")
            done += 1
        except Exception as exc:
            failed.append((wav_name, prompt, f"{type(exc).__name__}: {exc}"))
            print(f"FAIL {wav_name} {prompt!r}: {exc}", file=sys.stderr)
        if i % 25 == 0 or i == len(plan):
            print(f"[{i}/{len(plan)}] done={done} failed={len(failed)}", flush=True)

    print(f"finished: done={done} failed={len(failed)} "
          f"clipped_peaks={clipped} outdir={outdir}")
    if failed:
        for wav_name, prompt, err in failed[:20]:
            print(f"  FAILED {wav_name} {prompt!r}: {err}", file=sys.stderr)
        raise SystemExit(f"{len(failed)} clip(s) failed")


if __name__ == "__main__":
    main()
