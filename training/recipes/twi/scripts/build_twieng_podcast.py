"""Combine the Twi+English manifests with quality-filtered podcast Twi clips.

Input podcast rows are TTS-format manifest rows carrying cer/asr/utmos/spk_sim from
select_podcast_pairs.py + score_twi.py. Rows are kept when utmos >= --utmos-min and
spk_sim >= --spk-min, ranked by cer, and taken until --train-hours of audio. The valid
split takes up to --valid-clips of the best survivors, and both are concatenated with the
existing Twi+English manifests.

    python build_twieng_podcast.py \
        --scored-train .../scores_podcast_train.jsonl \
        --scored-valid .../scores_podcast_valid.jsonl \
        --base-train .../train_twi_eng.jsonl --base-valid .../valid_twi_eng.jsonl \
        --out-train .../train_twi_eng_podcast.jsonl --out-valid .../valid_twi_eng_podcast.jsonl \
        --train-hours 41 --valid-clips 300
"""

import argparse
import json


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def hours(rows):
    return sum(float(r["duration"]) for r in rows) / 3600.0


def keep(row, utmos_min, spk_min):
    utmos, spk = row.get("utmos"), row.get("spk_sim")
    return utmos is not None and spk is not None and utmos >= utmos_min and spk >= spk_min


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored-train", required=True)
    ap.add_argument("--scored-valid", required=True)
    ap.add_argument("--base-train", required=True)
    ap.add_argument("--base-valid", required=True)
    ap.add_argument("--out-train", required=True)
    ap.add_argument("--out-valid", required=True)
    ap.add_argument("--train-hours", type=float, default=41.0)
    ap.add_argument("--valid-clips", type=int, default=300)
    ap.add_argument("--utmos-min", type=float, default=1.7)
    ap.add_argument("--spk-min", type=float, default=0.8)
    args = ap.parse_args()

    cand = [r for r in load(args.scored_train) if keep(r, args.utmos_min, args.spk_min)]
    print(f"podcast train candidates: {len(cand):,} clips, {hours(cand):.1f}h pass quality")
    # Podcast audio is phone/low-fi: UTMOS tops out well below studio speech, so rank the
    # survivors by UTMOS (ties -> lower CER) instead of a hard studio-level threshold.
    cand.sort(key=lambda r: (-float(r["utmos"]), float(r["cer"]), r["path"]))
    limit_sec = args.train_hours * 3600.0
    picked, picked_sec = [], 0.0
    for row in cand:
        if picked_sec >= limit_sec:
            break
        picked.append(row)
        picked_sec += float(row["duration"])
    picked_h = picked_sec / 3600.0
    if picked_h < args.train_hours:
        print(f"WARNING only {picked_h:.1f}h passed; train target {args.train_hours:.1f}h")

    vcand = [r for r in load(args.scored_valid) if keep(r, args.utmos_min, args.spk_min)]
    vcand.sort(key=lambda r: (float(r["cer"]), r["path"], float(r.get("start", 0.0))))
    vpick = vcand[: args.valid_clips]
    print(f"podcast valid candidates: {len(vcand):,}; picked {len(vpick):,}")

    base_train, base_valid = load(args.base_train), load(args.base_valid)
    train = base_train + picked
    valid = base_valid + vpick
    write(args.out_train, train)
    write(args.out_valid, valid)
    print(
        f"base train {len(base_train):,} rows {hours(base_train):.1f}h + podcast "
        f"{len(picked):,} rows {picked_h:.1f}h -> {len(train):,} rows {hours(train):.1f}h\n"
        f"base valid {len(base_valid):,} + podcast {len(vpick):,} -> {len(valid):,} rows"
    )


if __name__ == "__main__":
    main()
