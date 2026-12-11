"""Pocket TTS manifest rows from ghanaopenai/ghana-podcasts-twi-en parquet shards.

Keeps only the Twi segments (the dataset is dual-language: drop everything whose
language is not twi), drops clips whose transcript contains a number and clips outside
1-30 s, decodes each segment's MP3 bytes to 24 kHz mono FLAC, and writes manifest rows in
the format recipes/africa/data/align_ctc.py expects ({path, duration, transcript} plus the
tags to_ipa.py reads: language, g2p, align, iso).

Usage:
    python prepare_podcasts_twi.py SHARD_DIR OUT_DIR [--language twi] [--workers 12]
Output: OUT_DIR/audio/<shard>.flac..., OUT_DIR/manifest.jsonl, summary.json
"""

import argparse
import io
import json
import sys
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly


def has_number(text: str) -> bool:
    return any(unicodedata.category(c) in ("Nd", "No", "Nl") for c in text)


def to_24k_mono(wav: np.ndarray, sr: int) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 24000:
        g = np.gcd(sr, 24000)
        wav = resample_poly(wav, 24000 // g, sr // g).astype(np.float32)
    return np.ascontiguousarray(wav, dtype=np.float32)


def do_shard(job: tuple[str, str, str, str]) -> tuple[list[dict], Counter]:
    shard, out, language, source = job
    t = pq.read_table(shard, columns=["audio", "transcription", "language", "duration"])
    rows: list[dict] = []
    st: Counter = Counter()
    name = Path(shard).stem
    audio_dir = Path(out) / "audio" / name
    audio_dir.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(t.to_pylist()):
        st["segments"] += 1
        if (r.get("language") or "").lower() != language:
            st["lang_dropped"] += 1
            continue
        text = (r.get("transcription") or "").strip()
        if not text:
            st["empty"] += 1
            continue
        if has_number(text):
            st["number"] += 1
            continue
        dur = float(r.get("duration") or 0.0)
        if dur < 1.0 or dur > 30.0:
            st["length"] += 1
            continue
        try:
            wav, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=False)
        except Exception:
            st["bad_audio"] += 1
            continue
        wav = to_24k_mono(wav, sr)
        if len(wav) < 24000 or len(wav) > 30 * 24000:
            st["length"] += 1
            continue
        flac = audio_dir / f"{i:05d}.flac"
        sf.write(flac, wav, 24000, format="FLAC")
        rows.append(
            {
                "path": str(flac),
                "duration": round(len(wav) / 24000, 3),
                "transcript": text,
                "language": "Twi" if language == "twi" else language,
                "source": source,
                "iso": "twi",
                "align": "aka",
                "g2p": "twi",
            }
        )
        st["kept"] += 1
    return rows, st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("shard_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--language", default="twi")
    ap.add_argument("--source", default="ghana-podcasts")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--shards", type=int, default=None, help="cap the number of shards (sorted)")
    args = ap.parse_args()

    shards = sorted(Path(args.shard_dir).glob("train-*.parquet"))
    if args.shards:
        shards = shards[: args.shards]
    jobs = [(str(s), args.out_dir, args.language, args.source) for s in shards]
    rows: list[dict] = []
    total: Counter = Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for shard_rows, st in pool.map(do_shard, jobs):
            rows.extend(shard_rows)
            total.update(st)
    out = Path(args.out_dir)
    (out / "manifests").mkdir(parents=True, exist_ok=True)
    manifest = out / "manifests" / f"{args.language}.jsonl"
    with open(manifest, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    hours = sum(r["duration"] for r in rows) / 3600
    print(f"{len(shards)} shards -> {len(rows)} rows ({hours:.1f} h) -> {manifest}")
    print(f"  stats: {dict(total)}")
    (out / "summary.json").write_text(json.dumps({"rows": len(rows), "hours": hours, **dict(total)}, indent=1))


if __name__ == "__main__":
    main()