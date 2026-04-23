#!/usr/bin/env python3
"""
Extract quality chunks from HookTheory JSON + RMVPE.
For each sample, slide windows across the frame sequences,
compute recall/precision/coverage, and greedily select non-overlapping
high-quality sub-segments that meet MIR-ST500 level standards.

Output: output/quality_chunks.json, output/quality_chunks_midi/
"""

import json
import multiprocessing as mp
import os

import numpy as np
import pretty_midi
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, "Hooktheory.json")
RMVPE_DIR = os.path.join(BASE_DIR, "rmvpe")
OUT_DIR = os.path.join(BASE_DIR, "output")
INDEX_PATH = os.path.join(OUT_DIR, "id_index.json")
INFERENCE_PATH = os.path.join(OUT_DIR, "octave_inference.json")
CHUNKS_MIDI_DIR = os.path.join(OUT_DIR, "quality_chunks_midi")

FPS = 100
RMVPE_HOP = 0.01
PITCH_TOL = 2

MIN_DURATION = 5.0
MAX_DURATION = 15.0
MIN_NOTES = 10
MIN_RECALL = 0.7
MIN_PRECISION = 0.7
MIN_COVERAGE = 0.7

WINDOW_SIZES = [5, 8, 10, 12, 15]
WINDOW_STEP = 1.0


def hz_to_midi_scalar(hz):
    if hz <= 0:
        return 0.0
    return 69.0 + 12.0 * np.log2(hz / 440.0)


def beat_to_time_fn(beats, times):
    beats = np.asarray(beats, dtype=float)
    times = np.asarray(times, dtype=float)
    def fn(beat):
        return float(np.interp(beat, beats, times))
    return fn


def json_to_melody_frames(attrs, default_octave, fps=FPS):
    refined = attrs["alignment"]["refined"]
    beat_to_time = beat_to_time_fn(refined["beats"], refined["times"])
    melody = attrs["annotations"]["melody"]
    num_beats = attrs["annotations"]["num_beats"]

    segment_start_time = float(refined["times"][0])
    segment_end_time = beat_to_time(num_beats)
    segment_dur = segment_end_time - segment_start_time
    total_frames = int(segment_dur * fps) + 1
    frames = np.zeros(total_frames)

    for n in melody:
        onset_sec = beat_to_time(n["onset"]) - segment_start_time
        offset_sec = beat_to_time(n["offset"]) - segment_start_time
        pitch = (1 + default_octave + n["octave"]) * 12 + n["pitch_class"]
        if offset_sec <= onset_sec:
            offset_sec = onset_sec + 0.05
        i0 = max(0, int(onset_sec * fps))
        i1 = min(total_frames, int(offset_sec * fps) + 1)
        if i0 < i1:
            frames[i0:i1] = pitch

    return frames


def json_to_melody_notes(attrs, default_octave):
    """Extract note list [(onset_sec, offset_sec, midi_pitch), ...] in segment-relative time."""
    refined = attrs["alignment"]["refined"]
    beat_to_time = beat_to_time_fn(refined["beats"], refined["times"])
    melody = attrs["annotations"]["melody"]
    segment_start_time = float(refined["times"][0])

    notes = []
    for n in melody:
        onset_sec = beat_to_time(n["onset"]) - segment_start_time
        offset_sec = beat_to_time(n["offset"]) - segment_start_time
        pitch = (1 + default_octave + n["octave"]) * 12 + n["pitch_class"]
        if offset_sec <= onset_sec:
            offset_sec = onset_sec + 0.05
        notes.append((onset_sec, offset_sec, pitch))
    return notes


def rmvpe_to_frames(f0, fps=FPS):
    if f0 is None or len(f0) == 0:
        return np.array([])
    dur_sec = len(f0) * RMVPE_HOP
    total_frames = int(dur_sec * fps) + 1
    frames = np.zeros(total_frames)
    for i in range(len(f0)):
        if f0[i] > 0:
            fi = int(i * RMVPE_HOP * fps)
            if 0 <= fi < total_frames:
                frames[fi] = hz_to_midi_scalar(float(f0[i]))
    return frames


def compute_chunk_metrics(midi_frames, rmvpe_frames, f0, f1):
    """Compute recall, precision, coverage for a frame range [f0, f1)."""
    midi = midi_frames[f0:f1]
    rmvpe = rmvpe_frames[f0:f1]
    if len(midi) == 0 or len(rmvpe) == 0:
        return 0.0, 0.0, 0.0

    midi_v = midi > 0
    rmvpe_v = rmvpe > 0
    both_v = midi_v & rmvpe_v

    n_rv = int(np.sum(rmvpe_v))
    n_mv = int(np.sum(midi_v))

    if n_rv == 0 or n_mv == 0:
        return 0.0, 0.0, 0.0

    coverage = float(np.sum(both_v)) / n_rv

    pitch_diff = np.abs(midi[both_v] - rmvpe[both_v])
    matched = int(np.sum(pitch_diff <= PITCH_TOL))

    recall = float(matched) / n_rv
    precision = float(matched) / n_mv

    return recall, precision, coverage


def process_one(args):
    htid, rmvpe_fname, attrs_json_str, inf_result_json_str = args

    try:
        attrs = json.loads(attrs_json_str)
        inf = json.loads(inf_result_json_str)

        if "error" in inf:
            return htid, []

        rmvpe_path = os.path.join(RMVPE_DIR, rmvpe_fname)
        f0 = np.load(rmvpe_path)
        if len(f0) == 0:
            return htid, []

        rmvpe_frames = rmvpe_to_frames(f0)
        if len(rmvpe_frames) == 0:
            return htid, []

        default_octave = inf["default_octave"]
        time_offset_ms = inf.get("time_offset_ms", 0)
        shift = int(time_offset_ms / 1000 * FPS)

        midi_frames = json_to_melody_frames(attrs, default_octave)
        if len(midi_frames) == 0:
            return htid, []

        # Apply time alignment
        n = min(len(midi_frames), len(rmvpe_frames))
        midi_aligned = np.zeros(n)
        if shift >= 0:
            src_end = min(n - shift, len(midi_frames))
            if src_end > 0 and shift < n:
                midi_aligned[shift:shift + src_end] = midi_frames[:src_end]
        else:
            s = -shift
            src_end = min(n - s, len(midi_frames))
            if src_end > 0 and s < n:
                midi_aligned[:src_end] = midi_frames[s:s + src_end]

        rmvpe_aligned = rmvpe_frames[:n]

        # Extract notes for later use
        notes = json_to_melody_notes(attrs, default_octave)
        # Shift notes by time offset
        offset_sec = time_offset_ms / 1000.0
        shifted_notes = [(o + offset_sec, off + offset_sec, p) for o, off, p in notes]

        # Sliding window scan
        candidates = []
        for win_size in WINDOW_SIZES:
            win_frames = int(win_size * FPS)
            step_frames = int(WINDOW_STEP * FPS)

            for start_f in range(0, n - win_frames + 1, step_frames):
                end_f = start_f + win_frames

                rec, prec, cov = compute_chunk_metrics(
                    midi_aligned, rmvpe_aligned, start_f, end_f
                )

                if rec >= MIN_RECALL and prec >= MIN_PRECISION and cov >= MIN_COVERAGE:
                    start_sec = start_f / FPS
                    end_sec = end_f / FPS

                    # Count notes in this chunk
                    chunk_notes = [
                        (o, off, p) for o, off, p in shifted_notes
                        if o < end_sec and off > start_sec
                    ]
                    if len(chunk_notes) < MIN_NOTES:
                        continue

                    candidates.append({
                        "start_f": start_f,
                        "end_f": end_f,
                        "start_sec": start_sec,
                        "end_sec": end_sec,
                        "duration": win_size,
                        "recall": round(rec, 4),
                        "precision": round(prec, 4),
                        "coverage": round(cov, 4),
                        "n_notes": len(chunk_notes),
                    })

        # Greedy selection: pick best candidates, no overlap, by recall descending
        candidates.sort(key=lambda c: c["recall"], reverse=True)

        selected = []
        used_ranges = []

        for c in candidates:
            # Check overlap with already selected
            overlap = False
            for u_start, u_end in used_ranges:
                if c["start_f"] < u_end and c["end_f"] > u_start:
                    overlap = True
                    break
            if overlap:
                continue

            selected.append(c)
            used_ranges.append((c["start_f"], c["end_f"]))

        return htid, selected

    except Exception as e:
        return htid, []


def notes_to_midi(chunk_notes, chunk_id):
    """Convert note list to pretty_midi.PrettyMIDI."""
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0, name="MELODY")
    for onset, offset, pitch in chunk_notes:
        note = pretty_midi.Note(
            velocity=80, pitch=int(pitch),
            start=max(0, onset), end=max(0.01, offset)
        )
        inst.notes.append(note)
    pm.instruments.append(inst)
    return pm


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CHUNKS_MIDI_DIR, exist_ok=True)

    with open(JSON_PATH) as f:
        ht = json.load(f)
    with open(INDEX_PATH) as f:
        index = json.load(f)
    with open(INFERENCE_PATH) as f:
        inference = json.load(f)

    tasks = []
    for htid, entry in index.items():
        rmvpe_fname = entry["rmvpe_path"]
        if not os.path.exists(os.path.join(RMVPE_DIR, rmvpe_fname)):
            continue
        if htid not in inference or "error" in inference[htid]:
            continue
        attrs = ht[htid]
        tasks.append((htid, rmvpe_fname, json.dumps(attrs), json.dumps(inference[htid])))

    print(f"Processing {len(tasks)} samples...")
    print(f"Filter thresholds: recall>={MIN_RECALL}, precision>={MIN_PRECISION}, coverage>={MIN_COVERAGE}")
    print(f"Duration: {MIN_DURATION}-{MAX_DURATION}s, min_notes={MIN_NOTES}")
    print(f"Window sizes: {WINDOW_SIZES}, step: {WINDOW_STEP}s")

    n_proc = min(32, mp.cpu_count())
    all_results = {}

    with mp.Pool(processes=n_proc) as pool:
        for htid, chunks in tqdm(
            pool.imap_unordered(process_one, tasks, chunksize=10),
            total=len(tasks),
            desc="Extracting chunks",
        ):
            all_results[htid] = chunks

    # Build output
    total_chunks = 0
    output_chunks = []

    for htid in sorted(all_results.keys()):
        chunks = all_results[htid]
        if not chunks:
            continue

        inf = inference[htid]
        attrs = ht[htid]
        default_octave = inf["default_octave"]
        offset_sec = inf.get("time_offset_ms", 0) / 1000.0

        # Get notes for this sample
        notes = json_to_melody_notes(attrs, default_octave)
        shifted_notes = [(o + offset_sec, off + offset_sec, p) for o, off, p in notes]

        for ci, c in enumerate(chunks):
            chunk_id = f"{htid}_c{ci}"

            # Extract notes within chunk, reset onset to 0
            chunk_notes_raw = [
                (o, off, p) for o, off, p in shifted_notes
                if o < c["end_sec"] and off > c["start_sec"]
            ]
            # Clip to chunk boundaries and reset onset
            chunk_notes = []
            for o, off, p in chunk_notes_raw:
                o_clip = max(o, c["start_sec"]) - c["start_sec"]
                off_clip = min(off, c["end_sec"]) - c["start_sec"]
                chunk_notes.append([round(o_clip, 4), round(off_clip, 4), int(p)])

            entry = {
                "chunk_id": chunk_id,
                "htid": htid,
                "onset_sec": round(c["start_sec"], 3),
                "offset_sec": round(c["end_sec"], 3),
                "duration": round(c["duration"], 1),
                "recall": c["recall"],
                "precision": c["precision"],
                "coverage": c["coverage"],
                "n_notes": len(chunk_notes),
                "notes": chunk_notes,
            }
            output_chunks.append(entry)
            total_chunks += 1

            # Save MIDI
            try:
                midi_notes = [
                    (n[0], n[1], n[2]) for n in chunk_notes
                ]
                pm = notes_to_midi(midi_notes, chunk_id)
                midi_path = os.path.join(CHUNKS_MIDI_DIR, f"{chunk_id}.mid")
                pm.write(midi_path)
            except Exception:
                pass

    metadata = {
        "total_chunks": total_chunks,
        "filter_thresholds": {
            "recall": MIN_RECALL,
            "precision": MIN_PRECISION,
            "coverage": MIN_COVERAGE,
        },
        "duration_range": f"{MIN_DURATION}-{MAX_DURATION}s",
        "min_notes": MIN_NOTES,
        "window_sizes": WINDOW_SIZES,
        "window_step": WINDOW_STEP,
        "total_samples": len(tasks),
        "samples_with_chunks": sum(1 for v in all_results.values() if v),
    }

    output = {
        "metadata": metadata,
        "chunks": output_chunks,
    }

    out_path = os.path.join(OUT_DIR, "quality_chunks.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nChunks saved to {out_path}")
    print(f"Total chunks: {total_chunks}")
    print(f"Samples with chunks: {metadata['samples_with_chunks']}/{metadata['total_samples']}")

    # Quick stats
    if output_chunks:
        recalls = [c["recall"] for c in output_chunks]
        precisions = [c["precision"] for c in output_chunks]
        coverages = [c["coverage"] for c in output_chunks]
        durations = [c["duration"] for c in output_chunks]
        n_notes = [c["n_notes"] for c in output_chunks]

        print(f"\nRecall:    mean={np.mean(recalls):.4f}, median={np.median(recalls):.4f}")
        print(f"Precision: mean={np.mean(precisions):.4f}, median={np.median(precisions):.4f}")
        print(f"Coverage:  mean={np.mean(coverages):.4f}, median={np.median(coverages):.4f}")
        print(f"Duration:  mean={np.mean(durations):.1f}s")
        print(f"N_notes:   mean={np.mean(n_notes):.1f}")


if __name__ == "__main__":
    main()
