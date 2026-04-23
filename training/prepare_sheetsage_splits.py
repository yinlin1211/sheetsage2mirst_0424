#!/usr/bin/env python3
"""
Create train/val/test splits for sheetsage_mir_dataset.

The default stratification uses real audio duration instead of note/report
duration, because training cost and segment sampling depend on waveform length.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import median

import soundfile as sf


DEFAULT_AUDIO_DIR = Path(
    "/mnt/ssd/lian/给claudecode/v10_hooktheory/sheetsage_mir_dataset/mir_6268_vocal"
)
DEFAULT_LABEL_PATH = Path(
    "/mnt/ssd/lian/给claudecode/v10_hooktheory/sheetsage_mir_dataset/melody_data.json"
)
DEFAULT_REPORT_PATH = Path(
    "/mnt/ssd/lian/给claudecode/v10_hooktheory/sheetsage_mir_dataset/melody_data_report.json"
)
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/ssd/lian/给claudecode/v10_hooktheory/sheetsage_splits_v1"
)
DEFAULT_BUCKET_EDGES = [10.0, 20.0, 30.0, 40.0, 60.0]
AUDIO_EXTENSIONS = ("*.mp3", "*.wav", "*.flac")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR)
    parser.add_argument("--label-path", type=Path, default=DEFAULT_LABEL_PATH)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--duration-source",
        choices=("audio", "report"),
        default="audio",
        help="Use real audio duration or melody_data_report duration for stratification.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument(
        "--bucket-edges",
        type=float,
        nargs="*",
        default=DEFAULT_BUCKET_EDGES,
        help="Duration bucket edges in seconds. Final bucket is [last_edge, +inf).",
    )
    parser.add_argument("--seed", type=int, default=3407)
    return parser.parse_args()


def song_id_from_audio_path(path: Path) -> str:
    stem = path.stem
    if stem.endswith("_vocals"):
        stem = stem[: -len("_vocals")]
    return f"{stem[-11:]}_vocal"


def build_audio_index(audio_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for pattern in AUDIO_EXTENSIONS:
        for path in sorted(audio_dir.glob(pattern)):
            song_id = song_id_from_audio_path(path)
            if song_id in index:
                raise ValueError(f"Duplicate audio mapping for {song_id}: {path} and {index[song_id]}")
            index[song_id] = path
    return index


def bucket_name(duration: float, edges: list[float]) -> str:
    prev = 0.0
    for edge in edges:
        if duration < edge:
            if prev == 0.0:
                return f"<{int(edge)}s"
            return f"{int(prev)}-{int(edge)}s"
        prev = edge
    return f">={int(edges[-1])}s"


def largest_remainder_counts(size: int, ratios: list[float]) -> list[int]:
    raw = [size * ratio for ratio in ratios]
    counts = [int(math.floor(v)) for v in raw]
    remainder = size - sum(counts)
    order = sorted(
        range(len(ratios)),
        key=lambda idx: (raw[idx] - counts[idx], ratios[idx]),
        reverse=True,
    )
    for idx in order[:remainder]:
        counts[idx] += 1
    return counts


def split_bucket(items: list[dict], ratios: list[float], rng: random.Random) -> tuple[list[dict], list[dict], list[dict]]:
    shuffled = items[:]
    rng.shuffle(shuffled)
    n_train, n_val, n_test = largest_remainder_counts(len(shuffled), ratios)
    train = shuffled[:n_train]
    val = shuffled[n_train:n_train + n_val]
    test = shuffled[n_train + n_val:n_train + n_val + n_test]
    return train, val, test


def summarize(split_items: list[dict], bucket_order: list[str]) -> dict:
    durations = [item["duration"] for item in split_items]
    note_counts = [item["note_count"] for item in split_items]
    bucket_counts = {bucket: 0 for bucket in bucket_order}
    for item in split_items:
        bucket_counts[item["bucket"]] += 1

    total_seconds = sum(durations)
    total_notes = sum(note_counts)
    return {
        "count": len(split_items),
        "total_duration_seconds": round(total_seconds, 2),
        "total_duration_hours": round(total_seconds / 3600.0, 2),
        "total_notes": total_notes,
        "mean_duration_seconds": round(total_seconds / len(split_items), 2) if split_items else 0.0,
        "median_duration_seconds": round(median(durations), 2) if split_items else 0.0,
        "mean_notes_per_sample": round(total_notes / len(split_items), 2) if split_items else 0.0,
        "bucket_counts": bucket_counts,
    }


def main() -> None:
    args = parse_args()

    ratios = [args.train_ratio, args.val_ratio, args.test_ratio]
    if any(r <= 0 for r in ratios):
        raise ValueError("All split ratios must be positive.")
    ratio_sum = sum(ratios)
    ratios = [r / ratio_sum for r in ratios]

    with args.label_path.open("r", encoding="utf-8") as f:
        annotations = json.load(f)
    with args.report_path.open("r", encoding="utf-8") as f:
        report = json.load(f)

    audio_index = build_audio_index(args.audio_dir)

    label_ids = set(annotations.keys())
    report_ids = set(report["files"].keys())
    audio_ids = set(audio_index.keys())
    valid_ids = sorted(label_ids & report_ids & audio_ids)

    durations_by_id: dict[str, float] = {}
    if args.duration_source == "audio":
        for song_id in valid_ids:
            info = sf.info(str(audio_index[song_id]))
            durations_by_id[song_id] = float(info.frames) / float(info.samplerate)
    else:
        for song_id in valid_ids:
            durations_by_id[song_id] = float(report["files"][song_id]["duration"])

    entries = []
    bucket_groups: dict[str, list[dict]] = defaultdict(list)
    bucket_order: list[str] = []
    for song_id in valid_ids:
        duration = durations_by_id[song_id]
        bucket = bucket_name(duration, args.bucket_edges)
        entry = {
            "song_id": song_id,
            "duration": duration,
            "note_count": len(annotations[song_id]),
            "bucket": bucket,
        }
        entries.append(entry)
        bucket_groups[bucket].append(entry)
        if bucket not in bucket_order:
            bucket_order.append(bucket)

    rng = random.Random(args.seed)
    split_to_items = {"train": [], "val": [], "test": []}
    for bucket in bucket_order:
        train_items, val_items, test_items = split_bucket(bucket_groups[bucket], ratios, rng)
        split_to_items["train"].extend(train_items)
        split_to_items["val"].extend(val_items)
        split_to_items["test"].extend(test_items)

    for split_name in split_to_items:
        split_to_items[split_name].sort(key=lambda item: item["song_id"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "val", "test"):
        out_path = args.output_dir / f"{split_name}.txt"
        out_path.write_text(
            "".join(f"{item['song_id']}\n" for item in split_to_items[split_name]),
            encoding="utf-8",
        )

    summary = {
        "duration_source": args.duration_source,
        "seed": args.seed,
        "ratios": {
            "train": ratios[0],
            "val": ratios[1],
            "test": ratios[2],
        },
        "bucket_edges_seconds": args.bucket_edges,
        "source_counts": {
            "labels": len(label_ids),
            "report": len(report_ids),
            "audio": len(audio_ids),
            "usable": len(valid_ids),
        },
        "missing_counts": {
            "missing_in_report": len(label_ids - report_ids),
            "missing_in_audio": len(label_ids - audio_ids),
        },
        "splits": {
            split_name: summarize(split_to_items[split_name], bucket_order)
            for split_name in ("train", "val", "test")
        },
    }
    with (args.output_dir / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
