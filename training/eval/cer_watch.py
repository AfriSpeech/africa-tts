"""Watch a pocket-tts training run and report CER per checkpoint with the omnilingual CTC ASR.

Every --interval seconds it looks for a new best_model.safetensors (by content hash) in the
run dir, generates a fixed set of probe sentences from the validation manifest (Twi and
English groups, one fixed voice prompt per group so the CER trend tracks the model, not the
prompt), transcribes them with the sherpa-onnx omnilingual ASR (300M CTC), and appends the
CER to <run_dir>/eval_cer.json + eval_cer.md. Sampling uses CFG (--cfg, default 2.0) through
recipes/africa/guidance.py: a from-scratch or teacher-style model is CFG-capable (dropout
trained), a distilled student needs cfg 1.

    python training/eval/cer_watch.py --run-dir runs/scratch_7m_twi_en \
        --valid /mnt/volume_d2wey28/data/africa-tts/valid_twi_en_v2.jsonl [--cfg 2.0]
"""

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
import time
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
from training.modules.builders import load_model_config  # noqa: E402

LOCAL = ("Twi", "twi_twi")
ENGLISH = ("english_eng", "English (HiFiTTS-2)")
GROUPS = {"twi": LOCAL, "english": ENGLISH}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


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


def pick_probes(valid: Path, per_group: int, seed: int) -> dict[str, list[dict]]:
    import random

    rng = random.Random(seed)
    rows = [json.loads(line) for line in open(valid)]
    out = {}
    for group, labels in GROUPS.items():
        pool = [r for r in rows if r["language"] in labels]
        if not pool:
            continue
        voice = pool[0]
        probes = rng.sample(pool, min(per_group, len(pool)))
        out[group] = [{"voice": voice, "row": p} for p in probes]
    return out


def build_model(run_dir: Path, checkpoint: Path, cfg: float, tmp: Path):
    from pocket_tts import TTSModel

    from guidance import GuidedTTSModel

    args = load_args(run_dir / "args.yaml")
    raw = yaml.safe_load(Path(args.model_config).read_text())
    raw.update(args.model_overrides)
    raw["weights_path"] = str(checkpoint)
    cfg_path = tmp / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    model = TTSModel.load_model(config=str(cfg_path))
    if cfg != 1.0:
        model = GuidedTTSModel.wrap(model, cfg)
    return model


def evaluate(run_dir: Path, checkpoint: Path, probes: dict, rec, cfg: float, tmp: Path) -> dict:
    model = build_model(run_dir, checkpoint, cfg, tmp)
    states: dict[str, dict] = {}
    per_lang: dict[str, list[float]] = {}
    with torch.no_grad():
        for group, items in probes.items():
            for p in items:
                vpath = p["voice"]["path"]
                if vpath not in states:
                    states[vpath] = model.get_state_for_audio_prompt(vpath)
                audio = model.generate_audio(states[vpath], p["row"]["transcript"])
                wav = tmp / "probe.wav"
                sf.write(wav, audio.detach().cpu().numpy().astype("float32"), model.sample_rate)
                st = rec.create_stream()
                wav_np, sr = sf.read(wav, dtype="float32")
                st.accept_waveform(sr, wav_np)
                rec.decode_stream(st)
                hyp = st.result.text
                ref = p["row"].get("transcript_orig") or p["row"]["transcript"]
                per_lang.setdefault(group, []).append(cer(ref, hyp))
    per = {g: sum(v) / len(v) for g, v in per_lang.items()}
    avg = sum(sum(v) for v in per_lang.values()) / sum(len(v) for v in per_lang.values())
    return {"cer": avg, "per_lang": per}


def render_md(rows: list[dict]) -> str:
    langs = ["twi", "english"]
    lines = [
        "# CER evaluation (omnilingual ASR 300M CTC)",
        "",
        "| checkpoint | step | avg CER | " + " | ".join(langs) + " |",
        "|---|---:|---:|" + "---:|" * len(langs),
    ]
    for r in rows:
        cells = " | ".join(f"{r['per_lang'].get(l, float('nan')):.3f}" for l in langs)
        lines.append(f"| {r['checkpoint']} | {r.get('step', '')} | {r['cer']:.3f} | {cells} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument(
        "--asr-dir",
        default="/mnt/volume_d2wey28/models/sherpa/"
        "sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-v2-2026-02-05",
    )
    ap.add_argument("--interval", type=int, default=600)
    ap.add_argument("--probes", type=int, default=4)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    import sherpa_onnx

    run_dir = Path(args.run_dir)
    rec = sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
        model=f"{args.asr_dir}/model.onnx", tokens=f"{args.asr_dir}/tokens.txt", num_threads=8
    )
    probes = pick_probes(Path(args.valid), args.probes, args.seed)
    state_file = run_dir / "eval_cer.json"
    done: dict[str, dict] = {}
    if state_file.exists():
        done = json.loads(state_file.read_text()).get("done", {})
    print(f"watching {run_dir} every {args.interval}s | probes: "
          + ", ".join(f"{g}:{len(v)}" for g, v in probes.items()), flush=True)

    while True:
        for name in ("best_model.safetensors", "model.safetensors"):
            f = run_dir / name
            if not f.exists():
                continue
            digest = sha256(f)
            if digest in done:
                continue
            best = {}
            best_json = run_dir / "best.json"
            if best_json.exists():
                best = json.loads(best_json.read_text())
            with tempfile.TemporaryDirectory() as td:
                res = evaluate(run_dir, f, probes, rec, args.cfg, Path(td))
            done[digest] = {
                "checkpoint": name,
                "step": best.get("step", ""),
                "cer": res["cer"],
                "per_lang": res["per_lang"],
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            state_file.write_text(json.dumps({"done": done}, indent=1))
            (run_dir / "eval_cer.md").write_text(render_md(list(done.values())))
            print(f"[{time.strftime('%H:%M:%S')}] {name} step {best.get('step', '?')}: "
                  f"CER {res['cer']:.3f} {res['per_lang']}", flush=True)
        if args.once:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()