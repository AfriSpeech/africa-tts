"""In-training probe-CER scoring and top-N best-checkpoint selection.

Used by train.py when args.best_cer_valid is set: at each validation we generate a fixed set
of probe sentences (same as cer_watch.py) with the current EMA weights, score them with the
sherpa-onnx omnilingual CTC ASR, and keep the top-N checkpoints by a combined score:

    score = cer + best_cer_loss_weight * valid_loss        (lower is better)

This tracks real intelligibility (CER) while still preferring lower loss on ties/drift.
The best-so-far is also mirrored to best_model.safetensors / best_checkpoint.pt for compat.
"""
from __future__ import annotations

import json
import logging
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "recipes" / "africa") not in sys.path:
    sys.path.insert(0, str(REPO / "recipes" / "africa"))

# lazy globals (loaded once per process)
_ASR = None
_PROBES = None


def _get_asr(asr_dir: str):
    global _ASR
    if _ASR is None:
        import sherpa_onnx
        _ASR = sherpa_onnx.OfflineRecognizer.from_omnilingual_asr_ctc(
            model=f"{asr_dir}/model.onnx", tokens=f"{asr_dir}/tokens.txt", num_threads=8,
        )
    return _ASR


def _get_probes(valid: str, n: int):
    global _PROBES
    key = (valid, n)
    if _PROBES is None or _PROBES[0] != key:
        from training.eval.cer_watch import pick_probes
        _PROBES = (key, pick_probes(Path(valid), n, seed=42))
    return _PROBES[1]


def score_cer_probes(model, ema, mimi, args, device) -> float:
    """Export current (EMA) weights to a temp model.safetensors, generate fixed probes, return avg CER."""
    from pocket_tts import TTSModel
    from recipes.africa.guidance import GuidedTTSModel
    from training.checkpointing import export_pocket_safetensors
    from training.eval.cer_watch import cer, voice_state
    import yaml

    probes = _get_probes(args.best_cer_valid, args.best_cer_probes)
    rec = _get_asr(args.best_cer_asr_dir)
    if not probes:
        return float("nan")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # export EMA (or raw) to pocket-tts format
        export_pocket_safetensors(td / "model.safetensors", model.flow_lm, mimi, ema)
        cfg_src = Path(args.model_config)
        if not cfg_src.exists():
            import pocket_tts
            cfg_src = Path(pocket_tts.__file__).resolve().parent / "config" / Path(args.model_config).name
        raw = yaml.safe_load(cfg_src.read_text())
        # model_overrides are dotted keys (e.g. flow_lm.transformer.num_layers) — apply nested.
        for k, v in (args.model_overrides or {}).items():
            node = raw
            parts = k.split(".")
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = v
        raw["capitalize_first_letter"] = False
        raw["weights_path"] = str(td / "model.safetensors")
        cfg_path = td / "config.yaml"
        cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False))
        tts = TTSModel.load_model(config=str(cfg_path))
        if args.best_cer_cfg != 1.0:
            tts = GuidedTTSModel.wrap(tts, args.best_cer_cfg)
        states = {}
        per = []
        with torch.no_grad():
            for group, items in probes.items():
                for p in items:
                    vpath = p["voice"]["path"]
                    if vpath not in states:
                        states[vpath] = voice_state(tts, p["voice"])
                    audio = tts.generate_audio(states[vpath], p["row"]["transcript"], max_tokens=375)
                    if audio.shape[-1] > 375 * tts.sample_rate // 12.5:
                        per.append(1.0)
                        continue
                    wav = td / "probe.wav"
                    sf.write(wav, audio.detach().cpu().numpy().astype("float32"), tts.sample_rate)
                    st = rec.create_stream()
                    wav_np, sr = sf.read(wav, dtype="float32")
                    st.accept_waveform(sr, wav_np); rec.decode_stream(st)
                    ref = p["row"].get("transcript_orig") or p["row"]["transcript"]
                    per.append(cer(ref, st.result.text))
    return sum(per) / max(1, len(per))


def _load_leaderboard(run_dir: Path) -> list[dict]:
    rec = run_dir / "best.json"
    if not rec.exists():
        return []
    data = json.loads(rec.read_text())
    # back-compat: old format {"step":..,"metric":..,"value":..}
    if "leaders" in data:
        return data["leaders"]
    if "value" in data:
        return [{"step": data["step"], "loss": data["value"], "cer": None,
                 "score": data["value"], "path": "best_model.safetensors"}]
    return []


def _save_leaderboard(run_dir: Path, leaders: list[dict], metric: str):
    (run_dir / "best.json").write_text(json.dumps({
        "metric": metric,
        "best_step": leaders[0]["step"] if leaders else None,
        "best_score": leaders[0]["score"] if leaders else None,
        "leaders": leaders,
    }, indent=2) + "\n")


def maybe_save_best(args, step: int, loss: float, cer_value, score: float, model, ema, mimi):
    """Keep top-N checkpoints by score (lower=better). Returns (improved_rank1, best_step)."""
    from training.checkpointing import export_pocket_safetensors
    run_dir = Path(args.run_dir)
    leaders = _load_leaderboard(run_dir)

    # decide if this qualifies (better than worst kept, or room remains)
    qualifies = (len(leaders) < args.best_keep_n) or (score < leaders[-1]["score"])
    # always record the current eval for history
    entry = {"step": step, "loss": loss, "cer": cer_value, "score": score,
             "path": f"best_model_step{step:08d}.safetensors", "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    if not qualifies:
        # still update history log
        _append_history(run_dir, entry)
        best_step = leaders[0]["step"] if leaders else 0
        logger.info(f"step {step}: loss {loss:.4f} cer {cer_value} score {score:.4f} (not in top {args.best_keep_n})")
        return False, best_step

    # export this checkpoint as a ranked best
    ckpt_path = run_dir / f"best_checkpoint_step{step:08d}.pt"
    tmp = ckpt_path.with_suffix(".tmp")
    payload = {"step": step, "model": model.state_dict(), "ema": ema.state_dict() if ema else None}
    torch.save(payload, tmp); tmp.rename(ckpt_path)
    export_pocket_safetensors(run_dir / entry["path"], model.flow_lm, mimi, ema)

    # insert, keep top N
    # replace existing entry for same step if any
    leaders = [l for l in leaders if l.get("step") != step]
    leaders.append(entry)
    leaders.sort(key=lambda x: x["score"])
    removed = leaders[args.best_keep_n:]
    leaders = leaders[:args.best_keep_n]

    # delete demoted files
    for r in removed:
        for k in ("path",):
            p = run_dir / r.get(k, "")
            if p.exists() and p.name not in {l.get("path") for l in leaders}:
                p.unlink(missing_ok=True)
        cp = run_dir / f"best_checkpoint_step{r['step']:08d}.pt"
        if cp.exists() and r["step"] not in {l["step"] for l in leaders}:
            cp.unlink(missing_ok=True)

    # mirror rank-1 to canonical names for compat
    top = leaders[0]
    shutil.copy2(run_dir / top["path"], run_dir / "best_model.safetensors")
    top_ck = run_dir / f"best_checkpoint_step{top['step']:08d}.pt"
    if top_ck.exists():
        shutil.copy2(top_ck, run_dir / "best_checkpoint.pt")

    _save_leaderboard(run_dir, leaders, args.keep_best_metric)
    _append_history(run_dir, entry)
    logger.info(f"step {step}: loss {loss:.4f} cer {cer_value} score {score:.4f} -> rank "
                f"{[l['step'] for l in leaders].index(step)+1}/{len(leaders)} (best step {top['step']})")
    return top["step"] == step, top["step"]


def _append_history(run_dir: Path, entry: dict):
    hist = run_dir / "best_history.jsonl"
    with open(hist, "a") as f:
        f.write(json.dumps(entry) + "\n")
