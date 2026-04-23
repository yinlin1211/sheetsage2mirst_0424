#!/usr/bin/env python3
"""
Setup quality chunks dataset for CFT training.
1. Create symlink directory for chunk audio
2. Generate label JSON in CFT format
3. Generate train/val/test splits (stratified by duration)
4. Precompute CQT features

Output:
  sheetsage_quality_dataset/
    audio/          -> symlink to chunk_audio/
    labels.json
  sheetsage_quality_splits/
    train.txt, val.txt, test.txt
  sheetsage_quality_cqt/
    npy/
"""

import json
import math
import os
import random
from multiprocessing import Pool, cpu_count
from pathlib import Path

import librosa
import numpy as np
from tqdm import tqdm

BASE_DIR = Path("/mnt/ssd/lian/给claudecode/v10_hooktheory")
CHUNKS_META = Path("/mnt/ssd/lian/自动科研/sheetsage精度提高/output/dataset_metadata.json")
CHUNKS_ANN = Path("/mnt/ssd/lian/自动科研/sheetsage精度提高/output/dataset.json")
CHUNKS_AUDIO = Path("/mnt/ssd/lian/自动科研/sheetsage精度提高/output/chunk_audio")

DATASET_DIR = BASE_DIR / "sheetsage_quality_dataset"
SPLITS_DIR = BASE_DIR / "sheetsage_quality_splits"
CQT_DIR = BASE_DIR / "sheetsage_quality_cqt"

SAMPLE_RATE = 16000
HOP_LENGTH = 800
CQT_BINS = 288
BINS_PER_OCTAVE = 48
FMIN = librosa.note_to_hz("G1")


def create_label_json():
    with open(CHUNKS_ANN) as f:
        annotations = json.load(f)

    # CFT format: same as MIR-ST500, {song_id: [[onset, offset, midi], ...]}
    # Filter to valid pitch range (MIDI 36-83)
    filtered = {}
    for chunk_id, notes in annotations.items():
        valid = [[float(n[0]), float(n[1]), int(n[2])] for n in notes
                 if 36 <= int(n[2]) <= 83]
        if valid:
            filtered[chunk_id] = valid

    out_path = DATASET_DIR / "labels.json"
    with open(out_path, "w") as f:
        json.dump(filtered, f, ensure_ascii=False)

    print(f"Labels: {len(filtered)} chunks saved to {out_path}")
    return filtered


def create_splits(annotations, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=3407):
    with open(CHUNKS_META) as f:
        meta = json.load(f)

    valid_ids = [cid for cid in annotations if cid in meta]
    rng = random.Random(seed)

    # Stratify by duration bucket
    buckets = {}
    for cid in valid_ids:
        dur = meta[cid]["duration"]
        if dur < 7:
            b = "<7s"
        elif dur < 10:
            b = "7-10s"
        elif dur < 13:
            b = "10-13s"
        else:
            b = "13+s"
        buckets.setdefault(b, []).append(cid)

    train_ids, val_ids, test_ids = [], [], []
    for b, ids in buckets.items():
        rng.shuffle(ids)
        n = len(ids)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        train_ids.extend(ids[:n_train])
        val_ids.extend(ids[n_train:n_train + n_val])
        test_ids.extend(ids[n_train + n_val:])

    rng.shuffle(train_ids)
    rng.shuffle(val_ids)
    rng.shuffle(test_ids)

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for name, ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        with open(SPLITS_DIR / f"{name}.txt", "w") as f:
            f.write("\n".join(ids) + "\n")

    print(f"Splits: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
    return train_ids, val_ids, test_ids


# --- CQT precompute ---
G_AUDIO_DIR = None
G_SAMPLE_RATE = SAMPLE_RATE
G_HOP_LENGTH = HOP_LENGTH
G_CQT_BINS = CQT_BINS
G_BINS_PER_OCTAVE = BINS_PER_OCTAVE
G_FMIN = FMIN
G_OUTPUT_NPY = None
G_OVERWRITE = False


def init_worker(audio_dir, output_npy, overwrite):
    global G_AUDIO_DIR, G_OUTPUT_NPY, G_OVERWRITE
    G_AUDIO_DIR = audio_dir
    G_OUTPUT_NPY = output_npy
    G_OVERWRITE = overwrite


def compute_cqt_one(chunk_id):
    npy_path = G_OUTPUT_NPY / f"{chunk_id}.npy"
    if not G_OVERWRITE and npy_path.exists():
        return chunk_id, "skip", None

    audio_path = os.path.join(G_AUDIO_DIR, f"{chunk_id}.mp3")
    if not os.path.exists(audio_path):
        return chunk_id, "error", "audio missing"

    try:
        audio, _ = librosa.load(audio_path, sr=G_SAMPLE_RATE, mono=True)
        cqt_complex = librosa.cqt(
            audio, sr=G_SAMPLE_RATE, hop_length=G_HOP_LENGTH,
            fmin=G_FMIN, n_bins=G_CQT_BINS, bins_per_octave=G_BINS_PER_OCTAVE,
        )
        magnitude = np.abs(cqt_complex)
        ref_value = max(float(np.max(magnitude)), 1e-10)
        cqt_db = librosa.amplitude_to_db(magnitude, ref=ref_value).astype(np.float32)
        np.save(str(npy_path), cqt_db)
        return chunk_id, "ok", None
    except Exception as e:
        return chunk_id, "error", str(e)[:100]


def precompute_cqt(chunk_ids, workers=16):
    output_npy = CQT_DIR / "npy"
    output_npy.mkdir(parents=True, exist_ok=True)

    ok = skip = err = 0
    with Pool(processes=workers, initializer=init_worker,
              initargs=(str(CHUNKS_AUDIO), output_npy, False)) as pool:
        for chunk_id, status, msg in tqdm(
            pool.imap_unordered(compute_cqt_one, chunk_ids),
            total=len(chunk_ids), desc="CQT precompute"
        ):
            if status == "ok":
                ok += 1
            elif status == "skip":
                skip += 1
            else:
                err += 1
                if err <= 5:
                    print(f"  Error: {chunk_id}: {msg}")

    print(f"CQT: ok={ok}, skip={skip}, error={err}")


def main():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    # Symlink audio dir
    audio_link = DATASET_DIR / "audio"
    if not audio_link.exists():
        audio_link.symlink_to(CHUNKS_AUDIO)
        print(f"Symlink: {audio_link} -> {CHUNKS_AUDIO}")

    # 1. Labels
    annotations = create_label_json()

    # 2. Splits
    train_ids, val_ids, test_ids = create_splits(annotations)
    all_ids = train_ids + val_ids + test_ids

    # 3. CQT
    print(f"\nPrecomputing CQT for {len(all_ids)} chunks...")
    precompute_cqt(all_ids, workers=16)

    # Verify
    output_npy = CQT_DIR / "npy"
    npy_files = set(f.stem for f in output_npy.glob("*.npy"))
    missing = set(all_ids) - npy_files
    print(f"\nVerification: {len(npy_files)}/{len(all_ids)} CQT files, {len(missing)} missing")

    # Print config snippet
    print(f"\n--- config_quality.yaml snippet ---")
    print(f"""
data:
  audio_dir: '{DATASET_DIR}/audio'
  label_path: '{DATASET_DIR}/labels.json'
  splits_dir: '{SPLITS_DIR}'
  cqt_cache_dir: '{CQT_DIR}/npy'
  sample_rate: {SAMPLE_RATE}
  segment_frames: 256
  max_samples_per_epoch: 8000
""")


if __name__ == "__main__":
    main()
