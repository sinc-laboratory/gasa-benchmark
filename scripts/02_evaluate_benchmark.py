from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_manifest import crc32_seed, load_control, load_queries
from qwen3_adapter import JUDGE_MODEL, Qwen3OmniAdapter

ROOT = Path(__file__).resolve().parents[1]

SCHEMA_TAG = "genbench_eval_v0.1"

SYSTEM_PROMPT = (
    "Your role is to listen attentively to the given audio and judge the "
    "question based on what you actually hear.\n"
    "Make your judgment strictly based on the sounds in the audio — do not "
    "guess, imagine, or add information that is not clearly audible.\n"
    "If something is missing, unclear, or uncertain, do not assume it exists.\n"
    "Identify the main sound events (such as speech, background noise, music, "
    "or environmental sounds), and determine whether the text correctly "
    "reflects them.\n"
    "Answer in the format specified in the question."
)

CLASS_SURFACES = {
    "yes": ["Yes", "yes", " Yes", " yes"],
    "no": ["No", "no", " No", " no"],
    "A": ["A", " A"],
    "B": ["B", " B"],
    "C": ["C", " C"],
    "D": ["D", " D"],
}

LOW_MASS_THRESHOLD = 0.85
NOISE_AMPLITUDE = 0.1

def logsumexp(values: list[float]) -> float:
    if not values:
        return float("-inf")
    m = max(values)
    if m == float("-inf"):
        return float("-inf")
    return m + math.log(sum(math.exp(v - m) for v in values))

def calibrate_tokens(tokenizer) -> dict:
    cal: dict[str, list[dict]] = {}
    for cls, surfaces in CLASS_SURFACES.items():
        singles = []
        for s in surfaces:
            ids = tokenizer.encode(s, add_special_tokens=False)
            if len(ids) == 1:
                singles.append({
                    "surface": s,
                    "token_id": ids[0],
                    "token_str": tokenizer.convert_ids_to_tokens(ids)[0],
                })
        if not singles:
            raise RuntimeError(f"no single-token variant for answer class {cls!r}")
        cal[cls] = singles
    return cal

def score_one(adapter, calibration: dict, question: str, answer_set: list[str],
              audio_input, target: str | None = None) -> dict:
    import torch

    log_probs = adapter.last_token_log_probs(audio_input, question, SYSTEM_PROMPT)

    variant_logprobs: dict[str, list[dict]] = {}
    marginal: dict[str, float] = {}
    answer_token_ids: set[int] = set()
    for cls in answer_set:
        rows = [{"surface": v["surface"], "token_id": v["token_id"],
                 "logprob": float(log_probs[v["token_id"]])}
                for v in calibration[cls]]
        variant_logprobs[cls] = rows
        marginal[cls] = logsumexp([r["logprob"] for r in rows])
        answer_token_ids |= {v["token_id"] for v in calibration[cls]}

    answer_mass = sum(math.exp(lp) for lp in marginal.values())
    denom = logsumexp(list(marginal.values()))
    option_probs = {cls: math.exp(lp - denom) for cls, lp in marginal.items()}
    chosen = max(answer_set, key=lambda cls: marginal[cls])

    topk = torch.topk(log_probs, k=5)
    top5 = [{"token_id": int(i), "token_str": adapter.tokenizer.convert_ids_to_tokens([int(i)])[0],
             "logprob": float(v)} for v, i in zip(topk.values, topk.indices)]

    out = {
        "option_variant_logprobs": variant_logprobs,
        "option_marginal_logprobs": marginal,
        "option_probs": option_probs,
        "chosen": chosen,
        "answer_mass": answer_mass,
        "top5_next_tokens": top5,
        "qc_flags": {
            "low_answer_mass": answer_mass < LOW_MASS_THRESHOLD,
            "top1_not_in_answer_set": top5[0]["token_id"] not in answer_token_ids,
        },
    }
    if target is not None:
        out["p_target"] = option_probs[target]
        out["correct"] = chosen == target
    return out

def make_noise(seed: int, n_samples: int):
    import numpy as np

    rng = np.random.default_rng(seed)
    arr = rng.standard_normal(n_samples).astype(np.float32)
    return np.clip(arr * NOISE_AMPLITUDE, -1.0, 1.0)

def load_resume_ids(out_path: Path, id_key: str) -> set[str]:
    done: set[str] = set()
    if not out_path.exists():
        return done
    kept, corrupt = [], 0
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                done.add(row[id_key])
                kept.append(line)
            except (json.JSONDecodeError, KeyError):
                corrupt += 1
    if corrupt:

        tmp = out_path.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write("\n".join(kept) + ("\n" if kept else ""))
        tmp.replace(out_path)
        print(f"resume: dropped {corrupt} corrupt line(s) from {out_path.name}")
    return done

def set_query_seed(query_id: str) -> None:
    import torch

    torch.manual_seed(crc32_seed(f"eval:{query_id}"))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(crc32_seed(f"eval:{query_id}"))

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("real", "gaussian_noise"))
    parser.add_argument("--model", default=None,
                        help="TTA model under test (required for --mode real)")
    parser.add_argument("--queries", type=Path,
                        default=ROOT / "data" / "manifest" / "manifest_queries.jsonl")
    parser.add_argument("--control", type=Path,
                        default=ROOT / "data" / "manifest" / "manifest_control.jsonl")
    parser.add_argument("--audio-root", type=Path, default=None,
                        help="default: audio/<model>/")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--duration", type=float, default=10.0,
                        help="control-noise length in seconds")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--missing-audio", choices=("fail", "skip"), default="fail")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan and exit (no model load)")
    parser.add_argument("--preflight", action="store_true",
                        help="strict input checks, no scoring; exit 2 on problems")
    args = parser.parse_args()

    if args.mode == "real":
        if not args.model:
            raise SystemExit("--mode real requires --model")
        items = load_queries(args.queries)
        id_key = "query_id"
        audio_root = args.audio_root or (ROOT / "audio" / args.model)
        out_path = args.out or (ROOT / "scores" / args.model / "scores_real.jsonl")
        missing = sorted({it["wav_name"] for it in items
                          if not (audio_root / it["wav_name"]).exists()})
        print(f"mode=real model={args.model} queries={len(items)} "
              f"audio_root={audio_root} missing_wavs={len(missing)}")
    else:
        items = load_control(args.control)
        id_key = "control_id"
        audio_root, missing = None, []
        out_path = args.out or (ROOT / "scores" / "control" / "scores_gaussian_noise.jsonl")
        print(f"mode=gaussian_noise control_questions={len(items)} "
              f"noise={NOISE_AMPLITUDE} duration={args.duration}s")

    dataset_version = items[0]["dataset_version"]
    done = load_resume_ids(out_path, id_key)
    todo = [it for it in items if it[id_key] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"dataset_version={dataset_version} done={len(done)} todo={len(todo)} "
          f"out={out_path}")

    if args.preflight:
        problems = []
        if args.mode == "real" and missing and args.missing_audio == "fail":
            problems.append(f"{len(missing)} wav(s) missing under {audio_root}")
            for name in missing[:10]:
                print(f"  missing: {name}", file=sys.stderr)
        if problems:
            for p in problems:
                print(f"PREFLIGHT FAIL: {p}", file=sys.stderr)
            raise SystemExit(2)
        print("PREFLIGHT OK")
        return
    if args.dry_run:
        print("dry run: no model load, nothing written")
        return
    if args.mode == "real" and missing and args.missing_audio == "fail":
        raise SystemExit(f"{len(missing)} wav(s) missing under {audio_root}; "
                         f"generate first or pass --missing-audio skip")
    if not todo:
        print("nothing to do")
        return

    adapter = Qwen3OmniAdapter()
    print(f"loading judge {JUDGE_MODEL} ...")
    t0 = time.time()
    adapter.load()
    print(f"judge loaded in {time.time() - t0:.1f}s")
    calibration = calibrate_tokens(adapter.tokenizer)
    cal_path = out_path.parent / f"token_calibration_{args.mode}.json"
    cal_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cal_path, "w", encoding="utf-8") as f:
        json.dump({"schema_tag": SCHEMA_TAG, "judge_model": JUDGE_MODEL,
                   "calibration": calibration}, f, indent=2, ensure_ascii=False)

    n_noise_samples = int(round(args.duration * adapter.sample_rate))
    n_ok, n_skip, n_fail = 0, 0, 0
    t_start = time.time()

    with open(out_path, "a", encoding="utf-8") as out_f:
        for i, it in enumerate(todo, 1):
            try:
                if args.mode == "real":
                    wav_path = audio_root / it["wav_name"]
                    if not wav_path.exists():
                        n_skip += 1
                        continue
                    audio_input = wav_path
                    audio_ref = it["wav_name"]
                else:
                    audio_input = make_noise(it["noise_seed"], n_noise_samples)
                    audio_ref = f"gaussian_noise:{it['noise_seed']}"

                set_query_seed(it[id_key])
                t1 = time.time()

                scored = score_one(
                    adapter, calibration, it["question"], list(it["answer_set"]),
                    audio_input,
                    target=it["target"] if args.mode == "real" else None,
                )

                row = {
                    "schema_tag": SCHEMA_TAG,
                    "dataset_version": dataset_version,
                    "mode": args.mode,
                    "judge_model": JUDGE_MODEL,
                    "tta_model": args.model if args.mode == "real" else None,
                    id_key: it[id_key],
                    "question_hash": it["question_hash"],
                    "answer_set": it["answer_set"],
                    "audio_ref": audio_ref,
                    "wall_ms": int((time.time() - t1) * 1000),
                }
                if args.mode == "real":
                    row.update({
                        "prompt_id": it["prompt_id"],
                        "field": it["field"],
                        "probe": it["probe"],
                        "pair_id": it["pair_id"],
                        "target": it["target"],
                    })
                row.update(scored)
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_f.flush()
                n_ok += 1
            except Exception as exc:
                n_fail += 1
                print(f"FAIL {it[id_key]}: {type(exc).__name__}: {exc}",
                      file=sys.stderr)
                if n_fail >= 3 and n_ok == 0:
                    raise SystemExit(
                        "first 3 items all failed, aborting; check setup"
                    )
            if i % 25 == 0 or i == len(todo):
                rate = i / max(time.time() - t_start, 1e-6)
                eta_min = (len(todo) - i) / max(rate, 1e-6) / 60
                print(f"[{i}/{len(todo)}] ok={n_ok} skip={n_skip} fail={n_fail} "
                      f"eta={eta_min:.0f}min", flush=True)

    print(f"finished: ok={n_ok} skip={n_skip} fail={n_fail} out={out_path}")
    if n_fail:
        raise SystemExit(f"{n_fail} item(s) failed")

if __name__ == "__main__":
    main()
