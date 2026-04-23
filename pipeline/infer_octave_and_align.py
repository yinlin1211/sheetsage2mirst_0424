#!/usr/bin/env python3
"""
Infer optimal default_octave and time offset for each sample
using RMVPE F0 as reference.

Strategy:
1. For each sample with RMVPE data:
   a. Generate MIDI frames for default_octave=2..7
   b. Cross-correlate with RMVPE to find best time offset (±5000ms, 10ms step)
   c. Pick the (octave, offset) with highest strict match rate
2. Output: output/octave_inference.json
"""

import json
import os
import multiprocessing as mp
import numpy as np
from collections import Counter
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, "Hooktheory.json")
RMVPE_DIR = os.path.join(BASE_DIR, "rmvpe")
OUT_DIR = os.path.join(BASE_DIR, "output")
INDEX_PATH = os.path.join(OUT_DIR, "id_index.json")

FPS = 100
RMVPE_HOP = 0.01
PITCH_TOL = 2
ALIGN_MAX_MS = 5000  # Need wide range: 42% of samples need >200ms offset
ALIGN_STEP_MS = 10   # 10ms step matches v4, sufficient precision
OCTAVE_RANGE = range(2, 8)


def hz_to_midi_scalar(hz):
    """Convert single Hz value to MIDI pitch."""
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
    """Generate frame-level MIDI pitch array from JSON annotations.

    Time is relative to segment start (beat 0), matching RMVPE's timeline.
    """
    refined = attrs["alignment"]["refined"]
    beat_to_time = beat_to_time_fn(refined["beats"], refined["times"])
    melody = attrs["annotations"]["melody"]
    num_beats = attrs["annotations"]["num_beats"]

    # Use segment-relative time (beat 0 = t=0, matching RMVPE)
    segment_start_time = float(refined["times"][0])
    segment_end_time = beat_to_time(num_beats)
    segment_dur = segment_end_time - segment_start_time
    total_frames = int(segment_dur * fps) + 1
    frames = np.zeros(total_frames)

    for n in melody:
        # onset/offset in absolute time, then shift to segment-relative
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


def rmvpe_to_frames(f0, fps=FPS):
    """Convert RMVPE F0 to frame-level MIDI pitch array."""
    if f0 is None or len(f0) == 0:
        return np.array([])
    dur_sec = len(f0) * RMVPE_HOP
    total_frames = int(dur_sec * fps) + 1
    frames = np.zeros(total_frames)
    voiced_hz = f0[f0 > 0]
    if len(voiced_hz) == 0:
        return frames
    # Vectorized conversion for voiced frames
    for i in range(len(f0)):
        if f0[i] > 0:
            fi = int(i * RMVPE_HOP * fps)
            if 0 <= fi < total_frames:
                frames[fi] = hz_to_midi_scalar(float(f0[i]))
    return frames


def apply_shift(frames, shift, n):
    """Apply a frame shift to a pitch array, padding with zeros."""
    result = np.zeros(n)
    if shift >= 0:
        src_end = min(n - shift, len(frames))
        if src_end > 0 and shift < n:
            result[shift:shift + src_end] = frames[:src_end]
    else:
        s = -shift
        src_end = min(n - s, len(frames))
        if src_end > 0 and s < n:
            result[:src_end] = frames[s:s + src_end]
    return result


def find_alignment_and_match(midi_frames, rmvpe_frames, max_shift, step):
    """
    Find best time alignment, return (shift, strict_match, oct_match).
    Uses octave-tolerant matching for alignment search, strict for ranking.
    """
    n = min(len(midi_frames), len(rmvpe_frames))
    if n == 0:
        return 0, 0.0, 0.0

    rmvpe = rmvpe_frames[:n]
    rmvpe_voiced = rmvpe > 0
    n_voiced = int(np.sum(rmvpe_voiced))
    if n_voiced == 0:
        return 0, 0.0, 0.0

    best_score = -1
    best_shift = 0

    # Phase 1: coarse search with octave-tolerant matching
    for shift in range(-max_shift, max_shift + 1, step):
        off = apply_shift(midi_frames, shift, n)
        both = (off > 0) & rmvpe_voiced
        if np.sum(both) == 0:
            continue

        pitch_diff = np.abs(off[both] - rmvpe[both])
        pitch_diff_mod = np.minimum(pitch_diff % 12, 12 - pitch_diff % 12)
        score = float(np.sum(pitch_diff_mod <= PITCH_TOL)) / n_voiced

        if score > best_score:
            best_score = score
            best_shift = shift

    # Phase 2: compute strict match at best shift
    off = apply_shift(midi_frames, best_shift, n)
    both = (off > 0) & rmvpe_voiced
    if np.sum(both) == 0:
        return best_shift, 0.0, best_score

    pitch_diff = np.abs(off[both] - rmvpe[both])
    strict_match = float(np.sum(pitch_diff <= PITCH_TOL)) / n_voiced
    pitch_diff_mod = np.minimum(pitch_diff % 12, 12 - pitch_diff % 12)
    oct_match = float(np.sum(pitch_diff_mod <= PITCH_TOL)) / n_voiced

    return best_shift, strict_match, oct_match


def process_one(args):
    htid, rmvpe_fname, attrs_json_str = args

    try:
        attrs = json.loads(attrs_json_str)

        rmvpe_path = os.path.join(RMVPE_DIR, rmvpe_fname)
        f0 = np.load(rmvpe_path)
        if len(f0) == 0:
            return htid, {"error": "empty_f0"}

        rmvpe_frames = rmvpe_to_frames(f0)
        if len(rmvpe_frames) == 0:
            return htid, {"error": "empty_rmvpe_frames"}

        max_shift = int(ALIGN_MAX_MS / 1000 * FPS)
        step = max(1, int(ALIGN_STEP_MS / 1000 * FPS))

        best_result = None
        best_strict = -1

        for default_octave in OCTAVE_RANGE:
            midi_frames = json_to_melody_frames(attrs, default_octave)
            if len(midi_frames) == 0:
                continue

            shift, strict_match, oct_match = find_alignment_and_match(
                midi_frames, rmvpe_frames, max_shift, step
            )

            result = {
                "default_octave": default_octave,
                "time_offset_ms": round(shift / FPS * 1000, 1),
                "shift_frames": shift,
                "strict_match": round(strict_match, 4),
                "octave_match": round(oct_match, 4),
            }

            if strict_match > best_strict:
                best_strict = strict_match
                best_result = result

        if best_result is None:
            return htid, {"error": "no_valid_octave"}

        # Compute stats at octave=4 for comparison
        midi_frames_4 = json_to_melody_frames(attrs, 4)
        if len(midi_frames_4) > 0:
            shift_4, strict_4, oct_match_4 = find_alignment_and_match(
                midi_frames_4, rmvpe_frames, max_shift, step
            )
            best_result["strict_match_at_4"] = round(strict_4, 4)
            best_result["oct_match_at_4"] = round(oct_match_4, 4)
            best_result["time_offset_4_ms"] = round(shift_4 / FPS * 1000, 1)

            # Detect octave offset from 4
            n = min(len(midi_frames_4), len(rmvpe_frames))
            off = apply_shift(midi_frames_4, shift_4, n)
            rmvpe = rmvpe_frames[:n]
            both_voiced = (off > 0) & (rmvpe > 0)
            if np.sum(both_voiced) >= 5:
                diffs = off[both_voiced] - rmvpe[both_voiced]
                rounded = np.round(diffs).astype(int)
                cnt = Counter(rounded.tolist())
                most_common_diff, _ = cnt.most_common(1)[0]
                best_result["octave_offset_from_4"] = round(most_common_diff / 12) * 12
            else:
                best_result["octave_offset_from_4"] = 0

        return htid, best_result

    except Exception as e:
        return htid, {"error": str(e)[:200]}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    with open(JSON_PATH) as f:
        ht = json.load(f)
    with open(INDEX_PATH) as f:
        index = json.load(f)

    tasks = []
    for htid, entry in index.items():
        rmvpe_fname = entry["rmvpe_path"]
        if not os.path.exists(os.path.join(RMVPE_DIR, rmvpe_fname)):
            continue
        attrs = ht[htid]
        tasks.append((htid, rmvpe_fname, json.dumps(attrs)))

    print(f"Processing {len(tasks)} samples...")
    print(f"Octave range: {list(OCTAVE_RANGE)}")
    print(f"Alignment: +/-{ALIGN_MAX_MS}ms, step {ALIGN_STEP_MS}ms")

    n_proc = min(32, mp.cpu_count())
    results = {}

    with mp.Pool(processes=n_proc) as pool:
        for htid, result in tqdm(
            pool.imap_unordered(process_one, tasks, chunksize=10),
            total=len(tasks),
            desc="Inferring octave+align",
        ):
            results[htid] = result

    out_path = os.path.join(OUT_DIR, "octave_inference.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Statistics
    valid = {k: v for k, v in results.items() if "error" not in v}
    errors = {k: v for k, v in results.items() if "error" in v}

    print(f"\nResults: {len(valid)} valid, {len(errors)} errors")

    if errors:
        err_types = Counter(str(v["error"])[:60] for v in errors.values())
        print("Top errors:")
        for e, c in err_types.most_common(5):
            print(f"  {e}: {c}")

    if valid:
        octaves = [v["default_octave"] for v in valid.values()]
        strict_matches = [v["strict_match"] for v in valid.values()]
        time_offsets = [v["time_offset_ms"] for v in valid.values()]

        print(f"\nDefault octave distribution:")
        oct_cnt = Counter(octaves)
        for o in sorted(oct_cnt.keys()):
            print(f"  octave={o}: {oct_cnt[o]} ({oct_cnt[o]/len(valid)*100:.1f}%)")

        print(f"\nStrict match rate: mean={np.mean(strict_matches):.3f}, "
              f"median={np.median(strict_matches):.3f}")
        print(f"Time offset: mean={np.mean(time_offsets):.1f}ms, "
              f"std={np.std(time_offsets):.1f}ms")

        # Improvement over octave=4
        oct4 = [v for v in valid.values() if v.get("oct_match_at_4") is not None]
        if oct4:
            strict_at_best = [v["strict_match"] for v in oct4]
            strict_at_4 = [v["strict_match_at_4"] for v in oct4]
            print(f"\nStrict match at octave=4: mean={np.mean(strict_at_4):.3f}")
            print(f"Strict match at best octave: mean={np.mean(strict_at_best):.3f}")
            diff_count = sum(1 for v in oct4 if v["default_octave"] != 4)
            print(f"Samples where best octave != 4: {diff_count}/{len(oct4)}")

    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
