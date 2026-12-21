"""Generate a listening page (wavs + index.html + meta.json) from a checkpoint.

Samples N probes per language group from the validation manifest (same voice prompt per
group, like cer_watch), generates audio, transcribes with the omnilingual CTC ASR, and
writes a self-contained page for the browser.

    python training/scripts/listen_page.py --run-dir runs/distill_africa_14m_twi_eng \
        --checkpoint best_model_step00096000.safetensors --valid .../valid_twi_eng.jsonl \
        --out <dir> --n-per-lang 8
"""

import argparse
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "recipes" / "africa"))

from training.args import load_args  # noqa: E402
from training.eval.cer_watch import GROUPS, normalize, voice_state  # noqa: E402

ASR_DIR = ("/mnt/volume_d2wey28/models/sherpa/"
           "sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-v2-2026-02-05")


def cer(ref: str, hyp: str) -> float:
    a, b = normalize(ref), normalize(hyp)
    if not a:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / len(a)


def nested(d: dict) -> dict:
    out: dict = {}
    for k, v in d.items():
        parts = k.split(".")
        t = out
        for p in parts[:-1]:
            t = t.setdefault(p, {})
        t[parts[-1]] = v
    return out


def build_model(run_dir: Path, checkpoint: Path, cfg: float):
    from pocket_tts import TTSModel

    from guidance import GuidedTTSModel

    args = load_args(run_dir / "args.yaml")
    mcfg = Path(args.model_config)
    if not mcfg.is_absolute() and not mcfg.exists():
        import pocket_tts
        cand = Path(pocket_tts.__file__).parent / "config" / mcfg.name
        mcfg = cand if cand.exists() else REPO / mcfg
    raw = yaml.safe_load(mcfg.read_text())
    over = args.model_overrides or {}
    if any("." in k for k in over):
        merge(raw, nested(over))
    else:
        merge(raw, over)
    raw["capitalize_first_letter"] = False
    raw["weights_path"] = str(checkpoint)
    tmp = run_dir / "listen_config.yaml"
    tmp.write_text(yaml.safe_dump(raw, sort_keys=False))
    model = TTSModel.load_model(config=str(tmp))
    if cfg != 1.0:
        model = GuidedTTSModel.wrap(model, cfg)
    return model


def merge(dst: dict, src: dict) -> None:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            merge(dst[k], v)
        else:
            dst[k] = v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-per-lang", type=int, default=8)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    import sherpa_onnx

    run_dir = Path(args.run_dir)
    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = run_dir / ckpt
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in open(args.valid, encoding="utf-8")]
    rng = random.Random(args.seed)
    probes = []
    for group, labels in GROUPS.items():
        pool = [r for r in rows if r["language"] in labels]
        if not pool:
            continue
        voice = pool[0]
        for r in rng.sample(pool, min(args.n_per_lang, len(pool))):
            probes.append((group, voice, r))

    rec = sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
        model=f"{ASR_DIR}/model.onnx", tokens=f"{ASR_DIR}/tokens.txt", num_threads=8)

    print(f"building model from {ckpt}", flush=True)
    model = build_model(run_dir, ckpt, args.cfg)
    meta = []
    states: dict = {}
    with torch.no_grad():
        for i, (group, voice, row) in enumerate(probes):
            key = voice["path"]
            if key not in states:
                states[key] = voice_state(model, voice)
            audio = model.generate_audio(states[key], row["transcript"], max_tokens=500)
            wav = audio.detach().cpu().numpy().astype("float32")
            name = f"{group}{i:02d}"
            sf.write(out / f"{name}.wav", wav, model.sample_rate)
            st = rec.create_stream()
            st.accept_waveform(model.sample_rate, wav)
            rec.decode_stream(st)
            ref = row.get("transcript_orig") or row["transcript"]
            meta.append({
                "name": name,
                "group": group,
                "text": row["transcript"],
                "orig": row.get("transcript_orig", ""),
                "path": f"{name}.wav",
                "seconds": round(len(wav) / model.sample_rate, 2),
                "asr": st.result.text,
                "cer": round(cer(ref, st.result.text), 3),
            })
            print(f"{name} {meta[-1]['seconds']}s cer {meta[-1]['cer']} | {st.result.text[:60]}", flush=True)

    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    cards = []
    for m in meta:
        cards.append(
            "<div style='margin:14px 0;padding:10px;border:1px solid #ddd'>"
            f"<div><b>{m['name']}</b> ({m['seconds']}s, CER {m['cer']})</div>"
            f"<div style='margin:6px 0'><b>orig:</b> {m['orig']}</div>"
            f"<div style='color:#666'><b>ipa:</b> {m['text']}</div>"
            f"<div style='color:#666'><b>asr:</b> {m['asr']}</div>"
            f"<audio controls src='{m['path']}'></audio></div>")
    avg = {}
    page = (
        "<html><head><meta charset='utf-8'><title>listen</title></head>"
        "<body style='font-family:sans-serif;max-width:900px;margin:24px auto'>"
        f"<h2>{run_dir.name} — {ckpt.name} (cfg {args.cfg})</h2>"
        + "".join(cards) + "</body></html>")
    (out / "index.html").write_text(page)
    print("wrote", out / "index.html")


if __name__ == "__main__":
    main()
