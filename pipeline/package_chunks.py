#!/usr/bin/env python3
"""
Package quality chunks into final dataset:
1. Clip vocal mp3 for each chunk -> output/chunk_audio/ (parallel ffmpeg)
2. Generate MIR-ST500-compatible JSON: {chunk_id: [[onset, offset, pitch], ...]}
3. Include metadata for each chunk

Output:
  output/chunk_audio/   - clipped mp3 files
  output/dataset.json   - MIR-ST500-compatible annotation format
"""

import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, "Hooktheory.json")
VOCAL_DIR = "/mnt/ssd/lian/hooktheory_process/vocal"
ORIG_DIR = "/mnt/ssd/lian/hooktheory_process/裁剪后的原始音频"
CHUNKS_PATH = os.path.join(BASE_DIR, "output", "quality_chunks.json")
INDEX_PATH = os.path.join(BASE_DIR, "output", "id_index.json")
INFERENCE_PATH = os.path.join(BASE_DIR, "output", "octave_inference.json")
OUT_DIR = os.path.join(BASE_DIR, "output")
AUDIO_DIR = os.path.join(OUT_DIR, "chunk_audio")


def find_vocal_mp3(rmvpe_fname):
    stem = rmvpe_fname.replace("_f0.npy", "")
    mp3_path = os.path.join(VOCAL_DIR, f"{stem}.mp3")
    if os.path.exists(mp3_path):
        return mp3_path
    return None


def clip_audio(args):
    """Clip one chunk audio file."""
    chunk_id, vocal_path, onset_sec, duration = args
    out_mp3 = os.path.join(AUDIO_DIR, f"{chunk_id}.mp3")
    if os.path.exists(out_mp3):
        return chunk_id, True
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", vocal_path,
             "-ss", f"{onset_sec:.3f}", "-t", f"{duration:.3f}",
             "-acodec", "libmp3lame", "-q:a", "2", out_mp3],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=30
        )
        if os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 100:
            return chunk_id, True
        return chunk_id, False
    except Exception:
        return chunk_id, False


def main():
    os.makedirs(AUDIO_DIR, exist_ok=True)

    with open(CHUNKS_PATH) as f:
        chunks_data = json.load(f)
    with open(INDEX_PATH) as f:
        index = json.load(f)
    with open(JSON_PATH) as f:
        ht = json.load(f)
    with open(INFERENCE_PATH) as f:
        inference = json.load(f)

    chunks = chunks_data["chunks"]
    print(f"Total chunks: {len(chunks)}")

    # Build clip tasks
    clip_tasks = []
    for c in chunks:
        htid = c["htid"]
        if htid not in index:
            continue
        rmvpe_fname = index[htid]["rmvpe_path"]
        vocal_path = find_vocal_mp3(rmvpe_fname)
        if not vocal_path:
            continue
        onset_sec = c["onset_sec"]
        duration = c["offset_sec"] - c["onset_sec"]
        clip_tasks.append((c["chunk_id"], vocal_path, onset_sec, duration))

    # Parallel audio clipping
    print(f"Clipping {len(clip_tasks)} audio files (parallel)...")
    success_ids = set()
    with ProcessPoolExecutor(max_workers=32) as executor:
        futures = {executor.submit(clip_audio, t): t[0] for t in clip_tasks}
        for f in tqdm(as_completed(futures), total=len(futures), desc="Clipping"):
            chunk_id, ok = f.result()
            if ok:
                success_ids.add(chunk_id)

    print(f"Audio clips created: {len(success_ids)}/{len(clip_tasks)}")

    # Build annotations and metadata
    annotations = {}
    metadata = {}

    for c in chunks:
        chunk_id = c["chunk_id"]
        if chunk_id not in success_ids:
            continue

        htid = c["htid"]
        attrs = ht[htid]
        entry = index[htid]
        inf = inference.get(htid, {})
        duration = c["offset_sec"] - c["onset_sec"]

        # MIR-ST500 format: [[onset, offset, pitch], ...]
        notes = [[n[0], n[1], n[2]] for n in c["notes"]]
        annotations[chunk_id] = notes

        metadata[chunk_id] = {
            "htid": htid,
            "youtube_id": entry.get("youtube_id", ""),
            "artist": attrs.get("hooktheory", {}).get("artist", ""),
            "song": attrs.get("hooktheory", {}).get("song", ""),
            "split": entry.get("split", ""),
            "onset_sec": c["onset_sec"],
            "offset_sec": c["offset_sec"],
            "duration": round(duration, 2),
            "default_octave": inf.get("default_octave", 4),
            "time_offset_ms": inf.get("time_offset_ms", 0),
            "recall": c["recall"],
            "precision": c["precision"],
            "coverage": c["coverage"],
            "n_notes": c["n_notes"],
        }

    ann_path = os.path.join(OUT_DIR, "dataset.json")
    with open(ann_path, "w") as f:
        json.dump(annotations, f, indent=2, ensure_ascii=False)

    meta_path = os.path.join(OUT_DIR, "dataset_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\nAnnotations: {ann_path} ({len(annotations)} entries)")
    print(f"Metadata: {meta_path}")


if __name__ == "__main__":
    main()
