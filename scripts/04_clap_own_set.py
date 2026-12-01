from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_manifest import load_prompts

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_TAG = "genbench_clap_own_v0.1"
CLAP_SR = 48000
NEAR_SILENT_PEAK = 1e-6
TEXT_BATCH = 64

def int16_round_trip(x):
    import numpy as np
    x = np.clip(x, -1.0, 1.0)
    return ((x * 32767.0).astype(np.int16) / 32767.0).astype(np.float32)

def summarize(out_path: Path) -> None:
    import numpy as np
    scores = []
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                scores.append(json.loads(line)["clap_score"])
    if scores:
        print(f"summary: rows={len(scores)} mean_clap={np.mean(scores):.4f}")

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "data" / "manifest" / "manifest_prompts.jsonl")
    parser.add_argument("--audio-root", type=Path, default=None)
    parser.add_argument("--clap-ckpt", type=Path,
                        default=Path("model_cache/clap/"
                                     "630k-audioset-fusion-best.pt"),
                        help="LAION-CLAP checkpoint path")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    import librosa
    import numpy as np
    import pyloudnorm as pyln
    import torch
    import laion_clap
    from clap_module.factory import load_state_dict as clap_load_state_dict

    prompts = load_prompts(args.manifest)
    dataset_version = prompts[0]["dataset_version"]
    audio_root = args.audio_root or (ROOT / "audio" / args.model)
    out_path = args.out or (ROOT / "scores" / "clap_own_set"
                            / f"{args.model}_clap.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.limit:
        prompts = prompts[: args.limit]

    done = set()
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    done.add(json.loads(line)["prompt_id"])
    todo = [p for p in prompts if p["prompt_id"] not in done]
    print(f"model={args.model} rows={len(prompts)} done={len(done)} "
          f"todo={len(todo)}")
    if not todo:
        summarize(out_path)
        return

    if not args.clap_ckpt.exists():
        raise SystemExit(f"missing CLAP checkpoint: {args.clap_ckpt}")
    missing_audio = [p["wav_name"] for p in todo
                     if not (audio_root / p["wav_name"]).exists()]
    if missing_audio:
        raise SystemExit(f"{len(missing_audio)} wav(s) missing under "
                         f"{audio_root}, e.g. {missing_audio[:3]}")

    t0 = time.time()
    model = laion_clap.CLAP_Module(enable_fusion=True, device="cuda")
    pkg = clap_load_state_dict(str(args.clap_ckpt))
    pkg.pop("text_branch.embeddings.position_ids", None)
    model.model.load_state_dict(pkg)
    model.eval()
    print(f"clap loaded {time.time() - t0:.1f}s")

    text_emb = {}
    with torch.no_grad():
        for i in range(0, len(todo), TEXT_BATCH):
            rows = todo[i:i + TEXT_BATCH]
            emb = model.get_text_embedding([r["prompt"] for r in rows],
                                           use_tensor=True)
            for r, e in zip(rows, emb):
                text_emb[r["prompt_id"]] = e
    print(f"text embeddings done {time.time() - t0:.1f}s")

    ok = fail = 0
    with open(out_path, "a", encoding="utf-8") as out_f:
        for n, row in enumerate(todo, 1):
            wav = audio_root / row["wav_name"]
            try:
                audio, _ = librosa.load(wav, sr=CLAP_SR, mono=True)
                peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
                near_silent = peak < NEAR_SILENT_PEAK
                if not near_silent:

                    audio = pyln.normalize.peak(audio, -1.0)
                audio = int16_round_trip(audio).reshape(1, -1)
                with torch.no_grad():
                    a_emb = model.get_audio_embedding_from_data(
                        x=torch.from_numpy(audio).float(), use_tensor=True)
                    sim = torch.nn.functional.cosine_similarity(
                        a_emb, text_emb[row["prompt_id"]].unsqueeze(0),
                        dim=1, eps=1e-8)[0]
                rec = {
                    "schema": SCHEMA_TAG,
                    "model": args.model,
                    "prompt_id": row["prompt_id"],
                    "wav_name": row["wav_name"],
                    "field": row["field"],
                    "clap_score": round(float(sim), 6),
                    "near_silent": bool(near_silent),
                    "dataset_version": dataset_version,
                }
                out_f.write(json.dumps(rec, sort_keys=True) + "\n")
                out_f.flush()
                ok += 1
            except Exception as exc:
                print(f"FAIL {row['prompt_id']} {wav.name}: {exc}",
                      file=sys.stderr)
                fail += 1
            if n % 500 == 0:
                print(f"{n}/{len(todo)} elapsed {time.time() - t0:.0f}s")

    print(f"finished: ok={ok} fail={fail} out={out_path}")
    summarize(out_path)

if __name__ == "__main__":
    main()
