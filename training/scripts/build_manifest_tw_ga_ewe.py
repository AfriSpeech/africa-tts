"""Build the Twi/Ga/Ewe + English distillation manifests from the Africa-TTS teacher data.

Filters data/africa-tts/train_final.jsonl to the six language labels (Twi, twi_twi, Ga, Ewe,
english_eng, English (HiFiTTS-2)), keeps every Ghanaian-language row and caps English by a
deterministic sample so the mix is --ratio local : 100-ratio English by rows, and writes the
validation split from valid_ghana.jsonl (all rows of the same labels).

    python training/scripts/build_manifest_tw_ga_ewe.py \
        --train /mnt/volume_d2wey28/data/africa-tts/train_final.jsonl \
        --valid /mnt/volume_d2wey28/data/africa-tts/valid_ghana.jsonl \
        --out-train /mnt/volume_d2wey28/data/africa-tts/train_tw_ga_ewe.jsonl \
        --out-valid /mnt/volume_d2wey28/data/africa-tts/valid_tw_ga_ewe.jsonl \
        --ratio 70
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

LOCAL = ("Twi", "twi_twi", "Ga", "Ewe")
ENGLISH = ("english_eng", "English (HiFiTTS-2)")


def keep_counts(rows: list[dict]) -> Counter:
    return Counter(r["language"] for r in rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--out-train", required=True)
    parser.add_argument("--out-valid", required=True)
    parser.add_argument("--ratio", type=float, default=70.0, help="percent of rows that are Ghanaian")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = []
    with open(args.train) as f:
        for line in f:
            r = json.loads(line)
            if r["language"] in LOCAL + ENGLISH:
                rows.append(r)
    local = [r for r in rows if r["language"] in LOCAL]
    english = [r for r in rows if r["language"] in ENGLISH]
    # Cap English so that local / (local + english) == ratio; sample per English label to keep
    # the english_eng : HiFiTTS-2 balance of the source.
    n_en = min(len(english), round(len(local) * (100 - args.ratio) / args.ratio))
    per_label = Counter(r["language"] for r in english)
    quotas = {k: round(v * n_en / len(english)) for k, v in per_label.items()}
    rng = random.Random(args.seed)
    picked: list[dict] = []
    for label, quota in quotas.items():
        pool = [r for r in english if r["language"] == label]
        picked.extend(rng.sample(pool, min(quota, len(pool))))
    train = local + picked
    rng.shuffle(train)

    Path(args.out_train).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_train, "w") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    valid = []
    with open(args.valid) as f:
        for line in f:
            r = json.loads(line)
            if r["language"] in LOCAL + ENGLISH:
                valid.append(r)
    with open(args.out_valid, "w") as f:
        for r in valid:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    total = len(train)
    counts = keep_counts(train)
    local_n = sum(v for k, v in counts.items() if k in LOCAL)
    print(f"train: {total} rows -> {args.out_train}")
    for k, v in counts.most_common():
        print(f"  {k}: {v}")
    print(
        f"  mix: {local_n / total * 100:.1f}% Ghanaian : "
        f"{(total - local_n) / total * 100:.1f}% English"
    )
    print(f"valid: {len(valid)} rows -> {args.out_valid} ({dict(keep_counts(valid))})")


if __name__ == "__main__":
    main()