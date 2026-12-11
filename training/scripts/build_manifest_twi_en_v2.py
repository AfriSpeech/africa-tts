"""Build the Twi + English finetune manifests for the 2M run (v2: podcasts added).

Twi pool = the teacher's Twi rows (train_final.jsonl: Twi + twi_twi labels, already IPA) plus
the new IPA podcast rows (ghana-podcasts-twi-en, aligned + converted by
recipes/africa/data/{prepare_podcasts_twi,align_ctc,to_ipa}.py). English is drawn from the
teacher's two English sources in their training proportions (english_eng 40.5% :
English (HiFiTTS-2) 59.5% by rows), sized to --ratio percent of the Twi row count.

Validation keeps the previous valid set (Twi 645 + English 1,155 rows) plus a held-out slice
of the new podcast rows, so early stopping sees the new domain.

    python training/scripts/build_manifest_twi_en_v2.py --out-dir /mnt/volume_d2wey28/data/africa-tts
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

LOCAL = ("Twi", "twi_twi")
ENGLISH = ("english_eng", "English (HiFiTTS-2)")
PODCAST_IPA = [
    "/mnt/volume_d2wey28/data/twi-extra/ipa/twi1.jsonl",
    "/mnt/volume_d2wey28/data/twi-extra/ipa/twi2.jsonl",
    "/mnt/volume_d2wey28/data/twi-extra/ipa/twi3.jsonl",
]
TRAIN_FINAL = "/mnt/volume_d2wey28/data/africa-tts/train_final.jsonl"
VALID_PREV = "/mnt/volume_d2wey28/data/africa-tts/valid_twi_en.jsonl"


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/mnt/volume_d2wey28/data/africa-tts")
    ap.add_argument("--ratio", type=float, default=30.0, help="percent of rows that are English")
    ap.add_argument("--valid-podcast", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = read_jsonl(TRAIN_FINAL)
    twi = [r for r in rows if r["language"] in LOCAL]
    english_pool = [r for r in rows if r["language"] in ENGLISH]

    podcast = []
    for p in PODCAST_IPA:
        podcast.extend(read_jsonl(p))
    podcast = [r for r in podcast if r.get("words")]
    print(f"podcast IPA rows kept: {len(podcast):,}")

    rng = random.Random(args.seed)
    valid_pod = rng.sample(podcast, min(args.valid_podcast, len(podcast)))
    podcast_train = [r for r in podcast if r not in valid_pod]
    twi = twi + podcast_train

    n_en = min(len(english_pool), round(len(twi) * args.ratio / (100 - args.ratio)))
    per_label = Counter(r["language"] for r in english_pool)
    quotas = {k: round(v * n_en / len(english_pool)) for k, v in per_label.items()}
    picked: list[dict] = []
    for label, quota in quotas.items():
        pool = [r for r in english_pool if r["language"] == label]
        picked.extend(rng.sample(pool, min(quota, len(pool))))
    train = twi + picked
    rng.shuffle(train)

    valid = read_jsonl(VALID_PREV) + valid_pod
    rng.shuffle(valid)

    out = Path(args.out_dir)
    train_path = out / "train_twi_en_v2.jsonl"
    valid_path = out / "valid_twi_en_v2.jsonl"
    with open(train_path, "w") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(valid_path, "w") as f:
        for r in valid:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts = Counter(r["language"] for r in train)
    twi_h = sum(r["duration"] for r in train if r["language"] in LOCAL) / 3600
    en_h = sum(r["duration"] for r in train if r["language"] in ENGLISH) / 3600
    en_hours_by = Counter()
    for r in train:
        if r["language"] in ENGLISH:
            en_hours_by[r["language"]] += r["duration"]
    print(f"train: {len(train):,} rows -> {train_path}")
    for k, v in counts.most_common():
        print(f"  {k}: {v:,}")
    print(
        f"  Twi {twi_h:.1f} h : English {en_h:.1f} h"
        f" (ghanain {en_hours_by['english_eng']/3600:.1f} h :"
        f" hifitts {en_hours_by['English (HiFiTTS-2)']/3600:.1f} h)"
    )
    print(f"valid: {len(valid):,} rows -> {valid_path} ({len(valid_pod)} podcast)")


if __name__ == "__main__":
    main()