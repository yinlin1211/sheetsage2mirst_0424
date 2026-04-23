#!/usr/bin/env python3
"""
Precompute CQT features for sheetsage_mir_dataset.

Outputs {song_id}.npy under <output_dir>/npy so the current training code can
read them directly via dataset.py.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool, cpu_count
from pathlib import Path

import librosa
import matplotlib
import numpy as np
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_AUDIO_DIR = Path(
    "/mnt/ssd/lian/给claudecode/v10_hooktheory/sheetsage_mir_dataset/mir_6268_vocal"
)
DEFAULT_LABEL_PATH = Path(
    "/mnt/ssd/lian/给claudecode/v10_hooktheory/sheetsage_mir_dataset/melody_data.json"
)
DEFAULT_OUTPUT_DIR = Path(
    "/mnt/ssd/lian/给claudecode/v10_hooktheory/sheetsage_cqt_50ms"
)
AUDIO_EXTENSIONS = ("*.mp3", "*.wav", "*.flac")

G_ANNOTATIONS = {}
G_AUDIO_INDEX = {}
G_OUTPUT_NPY = None
G_OUTPUT_PNG = None
G_SAVE_PNG = False
G_OVERWRITE = False
G_SAMPLE_RATE = 16000
G_HOP_LENGTH = 800
G_CQT_BINS = 288
G_BINS_PER_OCTAVE = 48
G_FMIN = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-dir", type=Path, default=DEFAULT_AUDIO_DIR)
    parser.add_argument("--label-path", type=Path, default=DEFAULT_LABEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--ids-file", type=Path, default=None,
                        help="Optional split txt file. If omitted, process all labels.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Optional cap for smoke tests.")
    parser.add_argument("--workers", type=int, default=min(cpu_count(), 16))
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--hop-length", type=int, default=800)
    parser.add_argument("--cqt-bins", type=int, default=288)
    parser.add_argument("--bins-per-octave", type=int, default=48)
    parser.add_argument("--fmin-note", type=str, default="G1")
    parser.add_argument("--save-png", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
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


def save_png(cqt_db: np.ndarray, notes: list[list[float]], song_id: str, out_path: Path) -> None:
    frame_sec = G_HOP_LENGTH / G_SAMPLE_RATE
    num_frames = cqt_db.shape[1]
    duration = num_frames * frame_sec

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.imshow(
        cqt_db,
        aspect="auto",
        origin="lower",
        cmap="magma",
        extent=[0, duration, 0, cqt_db.shape[0]],
        interpolation="nearest",
    )

    for onset, offset, pitch in notes:
        freq = librosa.midi_to_hz(float(pitch))
        bin_idx = int(round(np.log2(freq / G_FMIN) * G_BINS_PER_OCTAVE))
        if 0 <= bin_idx < cqt_db.shape[0]:
            ax.plot([float(onset), float(offset)], [bin_idx, bin_idx], color="cyan", linewidth=1.0, alpha=0.8)

    octave_ticks = [i * G_BINS_PER_OCTAVE for i in range(7)]
    octave_labels = ["G1", "G2", "G3", "G4", "G5", "G6", "G7"]
    ax.set_yticks(octave_ticks)
    ax.set_yticklabels(octave_labels, fontsize=8)
    ax.set_xlabel("Time (s)", fontsize=9)
    ax.set_ylabel("Pitch", fontsize=9)
    ax.set_title(f"{song_id}  frames={num_frames}  duration={duration:.1f}s", fontsize=8)
    plt.tight_layout()
    plt.savefig(str(out_path), dpi=80, bbox_inches="tight")
    plt.close(fig)


def init_worker(
    annotations: dict,
    audio_index: dict,
    output_npy: Path,
    output_png: Path | None,
    save_png_flag: bool,
    overwrite_flag: bool,
    sample_rate: int,
    hop_length: int,
    cqt_bins: int,
    bins_per_octave: int,
    fmin: float,
) -> None:
    global G_ANNOTATIONS, G_AUDIO_INDEX, G_OUTPUT_NPY, G_OUTPUT_PNG
    global G_SAVE_PNG, G_OVERWRITE, G_SAMPLE_RATE, G_HOP_LENGTH
    global G_CQT_BINS, G_BINS_PER_OCTAVE, G_FMIN

    G_ANNOTATIONS = annotations
    G_AUDIO_INDEX = audio_index
    G_OUTPUT_NPY = output_npy
    G_OUTPUT_PNG = output_png
    G_SAVE_PNG = save_png_flag
    G_OVERWRITE = overwrite_flag
    G_SAMPLE_RATE = sample_rate
    G_HOP_LENGTH = hop_length
    G_CQT_BINS = cqt_bins
    G_BINS_PER_OCTAVE = bins_per_octave
    G_FMIN = fmin


def process_one(song_id: str) -> tuple[str, str, str | None]:
    npy_path = G_OUTPUT_NPY / f"{song_id}.npy"
    png_path = G_OUTPUT_PNG / f"{song_id}.png" if G_SAVE_PNG else None
    audio_path = G_AUDIO_INDEX.get(song_id)
    notes = G_ANNOTATIONS.get(song_id)

    if audio_path is None:
        return song_id, "error", "audio missing"
    if notes is None:
        return song_id, "error", "annotation missing"

    if not G_OVERWRITE and npy_path.exists() and (not G_SAVE_PNG or (png_path is not None and png_path.exists())):
        return song_id, "skip", None

    try:
        audio, _ = librosa.load(str(audio_path), sr=G_SAMPLE_RATE, mono=True)
        cqt_complex = librosa.cqt(
            audio,
            sr=G_SAMPLE_RATE,
            hop_length=G_HOP_LENGTH,
            fmin=G_FMIN,
            n_bins=G_CQT_BINS,
            bins_per_octave=G_BINS_PER_OCTAVE,
        )
        magnitude = np.abs(cqt_complex)
        ref_value = max(float(np.max(magnitude)), 1e-10)
        cqt_db = librosa.amplitude_to_db(magnitude, ref=ref_value).astype(np.float32)

        np.save(str(npy_path), cqt_db)
        if G_SAVE_PNG and png_path is not None:
            save_png(cqt_db, notes, song_id, png_path)
        return song_id, "ok", None
    except Exception as exc:  # pragma: no cover - operational path
        return song_id, "error", str(exc)


def main() -> None:
    args = parse_args()

    with args.label_path.open("r", encoding="utf-8") as f:
        annotations = json.load(f)
    audio_index = build_audio_index(args.audio_dir)

    if args.ids_file is not None:
        requested_ids = [
            line.strip()
            for line in args.ids_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        requested_ids = sorted(annotations.keys())

    song_ids = [song_id for song_id in requested_ids if song_id in annotations and song_id in audio_index]
    if args.limit is not None:
        song_ids = song_ids[:args.limit]

    output_npy = args.output_dir / "npy"
    output_png = args.output_dir / "png"
    output_npy.mkdir(parents=True, exist_ok=True)
    if args.save_png:
        output_png.mkdir(parents=True, exist_ok=True)

    fmin = librosa.note_to_hz(args.fmin_note)
    init_args = (
        annotations,
        audio_index,
        output_npy,
        output_png if args.save_png else None,
        args.save_png,
        args.overwrite,
        args.sample_rate,
        args.hop_length,
        args.cqt_bins,
        args.bins_per_octave,
        fmin,
    )

    ok_count = 0
    skip_count = 0
    err_count = 0
    errors: list[str] = []

    if args.workers <= 1:
        init_worker(*init_args)
        iterator = map(process_one, song_ids)
        for song_id, status, message in tqdm(iterator, total=len(song_ids), desc="CQT precompute"):
            if status == "ok":
                ok_count += 1
            elif status == "skip":
                skip_count += 1
            else:
                err_count += 1
                errors.append(f"{song_id}: {message}")
    else:
        with Pool(processes=args.workers, initializer=init_worker, initargs=init_args) as pool:
            iterator = pool.imap_unordered(process_one, song_ids)
            for song_id, status, message in tqdm(iterator, total=len(song_ids), desc="CQT precompute"):
                if status == "ok":
                    ok_count += 1
                elif status == "skip":
                    skip_count += 1
                else:
                    err_count += 1
                    errors.append(f"{song_id}: {message}")

    summary = {
        "requested": len(requested_ids),
        "processed_candidates": len(song_ids),
        "ok": ok_count,
        "skip": skip_count,
        "error": err_count,
        "sample_rate": args.sample_rate,
        "hop_length": args.hop_length,
        "cqt_bins": args.cqt_bins,
        "bins_per_octave": args.bins_per_octave,
        "fmin_note": args.fmin_note,
        "save_png": args.save_png,
        "output_dir": str(args.output_dir),
    }
    with (args.output_dir / "last_run_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"summary": summary, "errors": errors}, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if errors:
        print("Errors:")
        for message in errors[:20]:
            print(f"  {message}")


if __name__ == "__main__":
    main()
