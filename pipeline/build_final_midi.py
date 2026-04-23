#!/usr/bin/env python3
"""
Build final corrected MIDI files using inferred octave and alignment.
Combines:
  - JSON melody/harmony annotations
  - Inferred default_octave from infer_octave_and_align.py
  - RMVPE-based vocal filtering (optional)
Outputs: output/final_midi/{htid}.mid
"""

import json
import os
import copy
import numpy as np
import pretty_midi
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, "Hooktheory.json")
RMVPE_DIR = os.path.join(BASE_DIR, "rmvpe")
OUT_DIR = os.path.join(BASE_DIR, "output")
INDEX_PATH = os.path.join(OUT_DIR, "id_index.json")
INFERENCE_PATH = os.path.join(OUT_DIR, "octave_inference.json")
FINAL_MIDI_DIR = os.path.join(OUT_DIR, "final_midi")

SEGMENT_PITCH = 75
RMVPE_HOP = 0.01
PITCH_TOL = 2
RMVPE_COVER_THRESH = 0.3
RMVPE_PITCH_THRESH = 0.3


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


def filter_notes_by_rmvpe(notes, f0, time_offset=0.0):
    """Filter out notes that don't correspond to vocal activity detected by RMVPE."""
    if f0 is None or len(f0) == 0:
        return notes, len(notes), 0

    kept = []
    removed = 0
    for note in notes:
        note_start = note.start - time_offset  # Convert back to RMVPE timeline
        note_end = note.end - time_offset
        i_start = max(0, int(note_start / RMVPE_HOP))
        i_end = min(int(note_end / RMVPE_HOP) + 1, len(f0))
        if i_end <= i_start:
            kept.append(note)
            continue
        seg = f0[i_start:i_end]
        coverage = np.mean(seg > 0)
        if coverage < RMVPE_COVER_THRESH:
            removed += 1
            continue
        nz_hz = seg[seg > 0]
        nz_midi = np.array([hz_to_midi_scalar(float(h)) for h in nz_hz])
        pitch_match = np.mean(np.abs(nz_midi - note.pitch) <= PITCH_TOL)
        if pitch_match >= RMVPE_PITCH_THRESH:
            kept.append(note)
        else:
            removed += 1

    return kept, len(kept), removed


def build_midi_for_sample(htid, attrs, inference_result, rmvpe_path=None,
                          apply_vocal_filter=True):
    """Build a corrected MIDI for one sample.

    Time coordinates are segment-relative (beat 0 = t=0), matching RMVPE.
    """
    refined = attrs["alignment"]["refined"]
    beat_to_time = beat_to_time_fn(refined["beats"], refined["times"])
    melody_annot = attrs["annotations"]["melody"]
    harmony_annot = attrs["annotations"].get("harmony", [])
    num_beats = attrs["annotations"]["num_beats"]

    # Use inferred octave and alignment
    default_octave = inference_result.get("default_octave", 4)
    time_offset_ms = inference_result.get("time_offset_ms", 0.0)
    time_offset = time_offset_ms / 1000.0

    # Segment-relative times (beat 0 = t=0)
    segment_start_abs = float(refined["times"][0])
    segment_end_abs = beat_to_time(num_beats)
    segment_dur = segment_end_abs - segment_start_abs

    # Generate melody notes (segment-relative time + time_offset)
    melody_notes = []
    for n in melody_annot:
        # Convert beat to absolute time, then to segment-relative
        onset_abs = beat_to_time(n["onset"])
        offset_abs = beat_to_time(n["offset"])
        onset_sec = onset_abs - segment_start_abs + time_offset
        offset_sec = offset_abs - segment_start_abs + time_offset
        pitch = (1 + default_octave + n["octave"]) * 12 + n["pitch_class"]
        if offset_sec <= onset_sec:
            offset_sec = onset_sec + 0.05
        onset_sec = max(0.0, onset_sec)
        offset_sec = max(onset_sec + 0.01, offset_sec)
        melody_notes.append(pretty_midi.Note(
            start=onset_sec, end=offset_sec, pitch=pitch, velocity=100
        ))

    # Optional: filter non-vocal notes using RMVPE
    # RMVPE is already in segment-relative time (t=0 = segment start)
    total_notes = len(melody_notes)
    removed_notes = 0
    f0 = None
    if apply_vocal_filter and rmvpe_path and os.path.exists(rmvpe_path):
        f0 = np.load(rmvpe_path)
        melody_notes, kept, removed_notes = filter_notes_by_rmvpe(melody_notes, f0)

    # Generate harmony notes
    harmony_notes = []
    for h in harmony_annot:
        onset_abs = beat_to_time(h["onset"])
        offset_abs = beat_to_time(h["offset"])
        onset_sec = onset_abs - segment_start_abs + time_offset
        offset_sec = offset_abs - segment_start_abs + time_offset
        if offset_sec <= onset_sec:
            offset_sec = onset_sec + 0.05
        root_pc = h["root_pitch_class"]
        intervals = h.get("root_position_intervals", [])
        pitches = [(1 + 3) * 12 + root_pc]
        cumulative = root_pc
        for interval in intervals:
            cumulative += interval
            pitches.append((1 + 3) * 12 + (cumulative % 12))
        for p in pitches:
            harmony_notes.append(pretty_midi.Note(
                start=max(0.0, onset_sec), end=max(0.0, offset_sec),
                pitch=p, velocity=60
            ))

    # Build MIDI
    midi = pretty_midi.PrettyMIDI(initial_tempo=120)

    # SEGMENT track (markers at segment boundaries)
    seg_inst = pretty_midi.Instrument(0, is_drum=True, name="SEGMENT")
    for t in [0.0 + time_offset, segment_dur + time_offset]:
        seg_inst.notes.append(pretty_midi.Note(
            start=max(0.0, t), end=max(0.0, t) + 0.01,
            pitch=SEGMENT_PITCH, velocity=127
        ))
    midi.instruments.append(seg_inst)

    # MELODY track
    mel_inst = pretty_midi.Instrument(0, is_drum=False, name="MELODY")
    mel_inst.notes = melody_notes
    midi.instruments.append(mel_inst)

    # HARMONY track
    if harmony_notes:
        harm_inst = pretty_midi.Instrument(0, is_drum=False, name="HARMONY")
        harm_inst.notes = harmony_notes
        midi.instruments.append(harm_inst)

    metadata = {
        "htid": htid,
        "default_octave": default_octave,
        "time_offset_ms": time_offset_ms,
        "segment_start_abs": round(segment_start_abs, 3),
        "segment_dur": round(segment_dur, 3),
        "total_notes": total_notes,
        "kept_notes": total_notes - removed_notes,
        "removed_notes": removed_notes,
        "keep_ratio": round((total_notes - removed_notes) / max(total_notes, 1) * 100, 1),
    }

    return midi, metadata


def main():
    os.makedirs(FINAL_MIDI_DIR, exist_ok=True)

    with open(JSON_PATH) as f:
        ht = json.load(f)
    with open(INDEX_PATH) as f:
        index = json.load(f)
    with open(INFERENCE_PATH) as f:
        inference = json.load(f)

    # Only process samples with valid inference results
    valid_htids = [htid for htid in index if htid in inference and "error" not in inference[htid]]
    print(f"Processing {len(valid_htids)} samples with valid inference...")

    all_metadata = {}
    for htid in tqdm(valid_htids, desc="Building final MIDI"):
        entry = index[htid]
        attrs = ht[htid]
        result = inference[htid]

        rmvpe_path = os.path.join(RMVPE_DIR, entry["rmvpe_path"])

        midi, metadata = build_midi_for_sample(
            htid, attrs, result, rmvpe_path, apply_vocal_filter=True
        )

        out_path = os.path.join(FINAL_MIDI_DIR, f"{htid}.mid")
        midi.write(out_path)
        all_metadata[htid] = metadata

    # Save metadata
    meta_path = os.path.join(OUT_DIR, "final_midi_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(all_metadata, f, indent=2, ensure_ascii=False)

    # Statistics
    total = len(all_metadata)
    keep_ratios = [m["keep_ratio"] for m in all_metadata.values()]
    octaves = [m["default_octave"] for m in all_metadata.values()]

    print(f"\nTotal MIDI files: {total}")
    print(f"Keep ratio: mean={np.mean(keep_ratios):.1f}%, median={np.median(keep_ratios):.1f}%")
    from collections import Counter
    oct_cnt = Counter(octaves)
    for o in sorted(oct_cnt.keys()):
        print(f"  octave={o}: {oct_cnt[o]} ({oct_cnt[o]/total*100:.1f}%)")

    # Classification
    # A: keep_ratio >= 70%, octave=4 (no correction needed)
    # B: keep_ratio >= 50%, octave != 4 (octave corrected)
    # C: 30% <= keep_ratio < 50%
    # D: keep_ratio < 30%
    a_count = sum(1 for m in all_metadata.values() if m["keep_ratio"] >= 70 and m["default_octave"] == 4)
    b_count = sum(1 for m in all_metadata.values() if m["keep_ratio"] >= 50 and m["default_octave"] != 4)
    c_count = sum(1 for m in all_metadata.values() if 30 <= m["keep_ratio"] < 50)
    d_count = sum(1 for m in all_metadata.values() if m["keep_ratio"] < 30)

    print(f"\nClassification:")
    print(f"  A (clean, no octave fix): {a_count}")
    print(f"  B (octave corrected):     {b_count}")
    print(f"  C (poor match):           {c_count}")
    print(f"  D (very poor):            {d_count}")

    print(f"\nFinal MIDI saved to {FINAL_MIDI_DIR}")


if __name__ == "__main__":
    main()
