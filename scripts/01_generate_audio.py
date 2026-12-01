from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib_manifest import crc32_seed, load_prompts

ROOT = Path(__file__).resolve().parents[1]

MODEL_HF_IDS = {
    "tangoflux": "declare-lab/TangoFlux",
    "tango2": "declare-lab/tango2",
    "audioldm2": "cvssp/audioldm2",
    "audiogen": "facebook/audiogen-medium",

    "magnet": "facebook/audio-magnet-medium",
    "stableaudio": "stabilityai/stable-audio-open-1.0",
    "audiox": "HKUSTAudio/AudioX",
}

TANGO_REPO = "repos/tango"
MMAUDIO_REPO = "repos/MMAudio"
EZAUDIO_REPO = "repos/EzAudio"
MMAUDIO_VARIANT = "large_44k_v2"

MODEL_REGISTRY = {
    "tangoflux": {"status": "ready", "env": "tangoflux-env", "native_sr": 44100},
    "tango2": {"status": "ready", "env": "tango2-env", "native_sr": 16000},
    "audioldm2": {"status": "ready", "env": "tango2-env", "native_sr": 16000},
    "audiogen": {"status": "ready", "env": "audiocraft-env", "native_sr": None},
    "magnet": {"status": "ready", "env": "audiocraft-env", "native_sr": None,
               "note": "fixed ~10s output, no duration parameter; "
                       "audio-magnet-medium checkpoint (sound effects "
                       "variant)"},
    "ezaudio": {"status": "ready", "env": "ezaudio-env", "native_sr": 24000},
    "audiox": {"status": "ready", "env": "audiox-env", "native_sr": 44100,
               "note": "text-to-audio via zero video/audio "
                       "conditioning"},
    "stableaudio": {"status": "ready", "env": "stableaudio-env", "native_sr": 44100},
    "mmaudio": {"status": "ready", "env": "mmaudio-env", "native_sr": 44100,
                "note": "large_44k_v2; trained at 8 s, generation "
                        "at 10 s"},
}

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

def load_tangoflux():
    from tangoflux import TangoFluxInference
    return TangoFluxInference(name=MODEL_HF_IDS["tangoflux"], device="cuda")

def gen_tangoflux(model, prompt: str, duration: float):
    import torch

    seed = int(torch.initial_seed())
    with torch.no_grad():
        latents = model.model.inference_flow(
            prompt,
            duration=duration,
            num_inference_steps=50,
            guidance_scale=4.5,
            seed=seed,
        )
        wave = model.vae.decode(latents.transpose(2, 1)).sample.cpu()[0]
    waveform_end = int(duration * model.vae.config.sampling_rate)
    audio = wave[:, :waveform_end]
    if isinstance(audio, torch.Tensor):
        audio = audio.cpu().numpy()
    return to_mono_1d(audio), 44100

def load_tango2():
    import os
    prev = os.getcwd()
    if TANGO_REPO not in sys.path:
        sys.path.insert(0, TANGO_REPO)
    os.chdir(TANGO_REPO)
    try:
        from tango import Tango
        model = Tango(MODEL_HF_IDS["tango2"], "cuda")
    finally:
        os.chdir(prev)
    return model

_tango2_scheduler = None

def _get_tango2_scheduler():
    global _tango2_scheduler
    if _tango2_scheduler is not None:
        return _tango2_scheduler
    from diffusers import DDPMScheduler
    try:
        _tango2_scheduler = DDPMScheduler.from_pretrained(
            "stabilityai/stable-diffusion-2-1", subfolder="scheduler",
            local_files_only=True,
        )
    except Exception:

        _tango2_scheduler = DDPMScheduler(
            num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
            beta_schedule="scaled_linear", clip_sample=False,
            prediction_type="v_prediction",
        )
    return _tango2_scheduler

def gen_tango2(model, prompt: str, duration: float):
    import numpy as np
    import torch
    scheduler = _get_tango2_scheduler()
    with torch.no_grad():

        latents = model.model.inference([prompt], scheduler, 200, 3, 1, True)
        mel = model.vae.decode_first_stage(latents)
        wave = model.vae.decode_to_waveform(mel)
    w = wave[0]
    if isinstance(w, torch.Tensor):
        w = w.cpu().numpy()
    w = np.asarray(w)

    if np.issubdtype(w.dtype, np.integer):
        w = w.astype(np.float32) / 32768.0
    elif np.max(np.abs(w)) > 2.0:
        w = w.astype(np.float32) / 32768.0
    return to_mono_1d(w), 16000

def load_audioldm2():
    import torch
    from diffusers import AudioLDM2Pipeline

    pipe = AudioLDM2Pipeline.from_pretrained(
        MODEL_HF_IDS["audioldm2"], torch_dtype=torch.float16,
    )
    return pipe.to("cuda")

def gen_audioldm2(pipe, prompt: str, duration: float):
    import torch
    result = pipe([prompt], num_inference_steps=200, audio_length_in_s=duration)
    audio = result.audios[0]
    if isinstance(audio, torch.Tensor):
        audio = audio.cpu().numpy()
    return to_mono_1d(audio), 16000

def load_audiogen():
    from audiocraft.models import AudioGen
    return AudioGen.get_pretrained(MODEL_HF_IDS["audiogen"])

def gen_audiogen(model, prompt: str, duration: float):
    model.set_generation_params(duration=duration)
    wav = model.generate([prompt])
    return to_mono_1d(wav[0].cpu().numpy()), model.sample_rate

def load_magnet():
    from audiocraft.models import MAGNeT
    model = MAGNeT.get_pretrained(MODEL_HF_IDS["magnet"])
    model.set_generation_params(use_sampling=True, top_k=0, top_p=0.8,
                                temperature=3.5, max_cfg_coef=20.0,
                                min_cfg_coef=1.0, decoding_steps=[20, 10, 10, 10],
                                span_arrangement="nonoverlap")
    print(f"magnet generation_params={getattr(model, 'generation_params', None)}")
    return model

def gen_magnet(model, prompt: str, duration: float):

    wav = model.generate([prompt])
    return to_mono_1d(wav[0].cpu().numpy()), model.sample_rate

def _cuda_rng():

    import torch
    return torch.Generator("cuda").manual_seed(torch.initial_seed() % (2**31))

def load_stableaudio():
    import torch
    from diffusers import StableAudioPipeline
    pipe = StableAudioPipeline.from_pretrained(
        MODEL_HF_IDS["stableaudio"], torch_dtype=torch.float16,
        local_files_only=True,
    )
    return pipe.to("cuda")

def gen_stableaudio(pipe, prompt: str, duration: float):
    import torch
    result = pipe(prompt, num_inference_steps=100, audio_end_in_s=duration,
                  num_waveforms_per_prompt=1, generator=_cuda_rng())
    audio = result.audios[0]
    if isinstance(audio, torch.Tensor):
        audio = audio.float().cpu().numpy()
    sr = getattr(pipe.vae, "sampling_rate", None) or pipe.vae.config.sampling_rate
    return to_mono_1d(audio), int(sr)

def load_mmaudio():
    import os
    import torch
    if MMAUDIO_REPO not in sys.path:
        sys.path.insert(0, MMAUDIO_REPO)
    os.chdir(MMAUDIO_REPO)
    from mmaudio.eval_utils import all_model_cfg
    from mmaudio.model.flow_matching import FlowMatching
    from mmaudio.model.networks import get_my_mmaudio
    from mmaudio.model.utils.features_utils import FeaturesUtils

    device, dtype = "cuda", torch.bfloat16
    cfg = all_model_cfg[MMAUDIO_VARIANT]
    net = get_my_mmaudio(cfg.model_name).to(device, dtype).eval()
    net.load_weights(torch.load(cfg.model_path, map_location=device,
                                weights_only=True))
    feature_utils = FeaturesUtils(
        tod_vae_ckpt=cfg.vae_path, synchformer_ckpt=cfg.synchformer_ckpt,
        enable_conditions=True, mode=cfg.mode,
        bigvgan_vocoder_ckpt=cfg.bigvgan_16k_path, need_vae_encoder=False,
    ).to(device, dtype).eval()
    fm = FlowMatching(min_sigma=0, inference_mode="euler", num_steps=25)
    return {"net": net, "fm": fm, "feature_utils": feature_utils, "cfg": cfg}

def gen_mmaudio(state, prompt: str, duration: float):
    import torch
    from mmaudio.eval_utils import generate

    seq_cfg = state["cfg"].seq_cfg
    seq_cfg.duration = duration
    state["net"].update_seq_lengths(
        seq_cfg.latent_seq_len, seq_cfg.clip_seq_len, seq_cfg.sync_seq_len)

    with torch.inference_mode():
        audios = generate(None, None, [prompt], negative_text=[""],
                          feature_utils=state["feature_utils"],
                          net=state["net"], fm=state["fm"],
                          rng=_cuda_rng(), cfg_strength=4.5)
    return to_mono_1d(audios.float().cpu()[0].numpy()), int(seq_cfg.sampling_rate)

def load_ezaudio():
    import os
    if EZAUDIO_REPO not in sys.path:
        sys.path.insert(0, EZAUDIO_REPO)
    os.chdir(EZAUDIO_REPO)
    from api.ezaudio import EzAudio
    return EzAudio(model_name="s3_xl", device="cuda")

def gen_ezaudio(model, prompt: str, duration: float):
    import torch
    try:
        sr, audio = model.generate_audio(
            prompt, length=duration,
            random_seed=torch.initial_seed() % (2**31))
    except TypeError:
        sr, audio = model.generate_audio(prompt)
    return to_mono_1d(audio), int(sr)

def load_audiox():
    from audiox import get_pretrained_model
    model, model_config = get_pretrained_model(MODEL_HF_IDS["audiox"])
    return {"model": model.to("cuda"), "cfg": model_config}

def gen_audiox(state, prompt: str, duration: float):
    import torch
    from audiox.inference.generation import generate_diffusion_cond
    from einops import rearrange

    model, cfg = state["model"], state["cfg"]
    sample_rate = int(cfg["sample_rate"])
    seconds_total = int(round(duration))
    target_fps = cfg.get("video_fps", 5)
    try:
        from audiox.data.utils import read_video
        video_tensor = read_video(None, seek_time=0, duration=seconds_total,
                                  target_fps=target_fps)
    except Exception:
        video_tensor = torch.zeros(
            (int(target_fps * seconds_total), 3, 224, 224))
    conditioning = [{
        "video_prompt": {"video_tensors": video_tensor.unsqueeze(0),
                         "video_sync_frames": None},
        "text_prompt": prompt,
        "audio_prompt": torch.zeros(
            (2, int(sample_rate * seconds_total))).unsqueeze(0),
        "seconds_start": 0, "seconds_total": seconds_total,
    }]
    kwargs = dict(steps=250, cfg_scale=7, conditioning=conditioning,
                  sample_size=cfg["sample_size"], sigma_min=0.3,
                  sigma_max=500, sampler_type="dpmpp-3m-sde", device="cuda")
    try:
        output = generate_diffusion_cond(
            model, seed=int(torch.initial_seed() % (2**31)), **kwargs)
    except TypeError:
        output = generate_diffusion_cond(model, **kwargs)
    out = rearrange(output, "b d n -> d (b n)")

    return to_mono_1d(out.to(torch.float32).cpu().numpy()), sample_rate

LOADERS = {
    "tangoflux": (load_tangoflux, gen_tangoflux),
    "tango2": (load_tango2, gen_tango2),
    "audioldm2": (load_audioldm2, gen_audioldm2),
    "audiogen": (load_audiogen, gen_audiogen),
    "magnet": (load_magnet, gen_magnet),
    "stableaudio": (load_stableaudio, gen_stableaudio),
    "mmaudio": (load_mmaudio, gen_mmaudio),
    "ezaudio": (load_ezaudio, gen_ezaudio),
    "audiox": (load_audiox, gen_audiox),
}

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "data" / "manifest" / "manifest_prompts.jsonl")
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
    print(f"model={args.model} status={reg['status']} env={reg['env']}{tag_note}")
    print(f"dataset_version={dataset_version} rows={len(prompts)} "
          f"clips={len(clips)} existing={len(clips) - len(todo)} "
          f"to_generate={len(plan)} duration={args.duration}s sr={args.sr}")
    if args.dry_run:
        print("dry run -- no model load, nothing written")
        return
    if reg["status"] != "ready":
        raise SystemExit(
            f"model {args.model!r} is {reg['status']}: {reg.get('note', '')}"
        )
    if not plan:
        print("nothing to do")
        return

    import numpy as np
    import soundfile as sf

    load_fn, gen_fn = LOADERS[args.model]
    print(f"loading {args.model} ...")
    t0 = time.time()
    model = load_fn()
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
            audio, native_sr = gen_fn(model, prompt, args.duration)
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
