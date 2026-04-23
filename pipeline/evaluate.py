#!/usr/bin/env python3
"""
Evaluate the quality of generated MIDI vs the original trimmed_midi baseline.
Compares: JSON-derived MIDI (with octave correction) vs original trimmed MIDI.
Generates visualization for selected samples.
"""

import json
import os
import re
import numpy as np
import pretty_midi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, "Hooktheory.json")
RMVPE_DIR = os.path.join(BASE_DIR, "rmvpe")
MIDI_DIR = os.path.join(BASE_DIR, "trimmed_midi")  # optional, for comparison only
FINAL_DIR = os.path.join(BASE_DIR, "output", "final_midi")
INFERENCE_PATH = os.path.join(BASE_DIR, "output", "octave_inference.json")
METADATA_PATH = os.path.join(BASE_DIR, "output", "final_midi_metadata.json")
INDEX_PATH = os.path.join(BASE_DIR, "output", "id_index.json")
VIS_DIR = os.path.join(BASE_DIR, "output", "vis")

FPS = 100
RMVPE_HOP = 0.01
PITCH_TOL = 2


def hz_to_midi_scalar(hz):
    if hz <= 0:
        return 0.0
    return 69.0 + 12.0 * np.log2(hz / 440.0)


def midi_to_melody_frames(midi_path, fps=FPS):
    """Convert MELODY track of MIDI to frame-level pitch array."""
    pm = pretty_midi.PrettyMIDI(midi_path)
    melody = None
    for inst in pm.instruments:
        if "MELODY" in inst.name.upper():
            melody = inst
            break
    if melody is None or not melody.notes:
        return np.array([]), 0.0

    end_time = max(n.end for n in melody.notes)
    total = int(end_time * fps) + 1
    frames = np.zeros(total)
    for n in melody.notes:
        i0 = max(0, int(n.start * fps))
        i1 = min(total, int(n.end * fps) + 1)
        if i0 < i1:
            frames[i0:i1] = n.pitch
    return frames, end_time


def rmvpe_to_frames(f0, fps=FPS):
    dur = len(f0) * RMVPE_HOP
    total = int(dur * fps) + 1
    frames = np.zeros(total)
    for i, hz in enumerate(f0):
        if hz > 0:
            fi = int(i * RMVPE_HOP * fps)
            if fi < total:
                frames[fi] = hz_to_midi_scalar(float(hz))
    return frames


def compute_pitch_match(midi_frames, rmvpe_frames, octave_tolerant=False):
    """Compute pitch match rate between MIDI and RMVPE frames."""
    n = min(len(midi_frames), len(rmvpe_frames))
    if n == 0:
        return 0.0
    m = midi_frames[:n]
    r = rmvpe_frames[:n]
    both = (m > 0) & (r > 0)
    if np.sum(both) == 0:
        return 0.0
    diff = np.abs(m[both] - r[both])
    if octave_tolerant:
        diff = np.minimum(diff % 12, 12 - diff % 12)
    return float(np.sum(diff <= PITCH_TOL)) / float(np.sum(r > 0))


def visualize_sample(htid, attrs, rmvpe_path, final_midi_path, orig_midi_path,
                     inference_result, vis_dir):
    """Generate comparison plot for one sample."""
    os.makedirs(vis_dir, exist_ok=True)

    f0 = np.load(rmvpe_path)
    rmvpe_frames = rmvpe_to_frames(f0)

    # Final MIDI frames
    final_frames, _ = midi_to_melody_frames(final_midi_path)

    has_orig = orig_midi_path and os.path.exists(orig_midi_path)
    n_rows = 3 if has_orig else 2

    if has_orig:
        orig_frames, orig_dur = midi_to_melody_frames(orig_midi_path)

    fig, axes = plt.subplots(n_rows, 1, figsize=(16, 3 * n_rows), sharex=True)
    fig.subplots_adjust(hspace=0.4, top=0.90, bottom=0.08, left=0.06, right=0.97)

    def plot_pitch(ax, frames, color, label, alpha=0.8):
        voiced = frames > 0
        t = np.arange(len(frames)) / FPS
        if np.any(voiced):
            ax.scatter(t[voiced], frames[voiced], s=1.5, c=color, alpha=alpha, linewidths=0)
        ax.set_ylabel("MIDI Pitch")
        ax.set_ylim(30, 95)
        ax.set_title(label, fontsize=9, loc="left", pad=3)
        ax.grid(axis="y", linestyle="--", linewidth=0.3, alpha=0.5)

    row = 0
    # Row 1: RMVPE F0
    plot_pitch(axes[row], rmvpe_frames, "#FF9800", "RMVPE F0")
    row += 1

    # Row 2: Original trimmed MIDI (if available)
    if has_orig:
        orig_match = compute_pitch_match(orig_frames, rmvpe_frames, octave_tolerant=True)
        plot_pitch(axes[row], orig_frames, "#2196F3",
                   f"Original trimmed MIDI (oct-match={orig_match:.2f})")
        row += 1

    # Row (last): Our corrected MIDI
    final_match = compute_pitch_match(final_frames, rmvpe_frames, octave_tolerant=False)
    final_oct_match = compute_pitch_match(final_frames, rmvpe_frames, octave_tolerant=True)
    plot_pitch(axes[row], final_frames, "#9C27B0",
               f"Corrected (oct={inference_result.get('default_octave',4)}, "
               f"offset={inference_result.get('time_offset_ms',0):.0f}ms, "
               f"strict={final_match:.2f}, oct-match={final_oct_match:.2f})")

    axes[row].set_xlabel("Time (s)")

    artist = attrs.get("hooktheory", {}).get("artist", "")
    song = attrs.get("hooktheory", {}).get("song", "")
    fig.suptitle(f"{htid} — {artist}/{song}", fontsize=11, fontweight="bold")

    out_path = os.path.join(vis_dir, f"{htid}.png")
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    with open(JSON_PATH) as f:
        ht = json.load(f)
    with open(INDEX_PATH) as f:
        index = json.load(f)
    with open(INFERENCE_PATH) as f:
        inference = json.load(f)

    valid = {k: v for k, v in inference.items() if "error" not in v}
    print(f"Valid samples: {len(valid)}")

    # === Overall statistics ===
    strict_ours = [v["strict_match"] for v in valid.values()]
    strict_4 = [v.get("strict_match_at_4", 0) for v in valid.values()]
    oct_ours = [v["octave_match"] for v in valid.values()]

    print(f"\n{'='*60}")
    print(f"OUR METHOD (JSON + RMVPE octave inference)")
    print(f"{'='*60}")
    print(f"Strict match: mean={np.mean(strict_ours):.3f}, median={np.median(strict_ours):.3f}")
    print(f"Oct-tol match: mean={np.mean(oct_ours):.3f}, median={np.median(oct_ours):.3f}")

    for t in [0.7, 0.6, 0.5, 0.4, 0.3]:
        cnt = sum(1 for s in strict_ours if s >= t)
        print(f"  strict >= {t}: {cnt} ({cnt/len(strict_ours)*100:.1f}%)")

    print(f"\n{'='*60}")
    print(f"BASELINE (default_octave=4, SheetSage original)")
    print(f"{'='*60}")
    print(f"Strict match (oct=4): mean={np.mean(strict_4):.3f}, median={np.median(strict_4):.3f}")

    print(f"\n{'='*60}")
    print(f"IMPROVEMENT")
    print(f"{'='*60}")
    delta = np.mean(strict_ours) - np.mean(strict_4)
    print(f"Strict match improvement: +{delta:.3f} ({delta/np.mean(strict_4)*100:.1f}%)")

    oct_diff_cnt = sum(1 for v in valid.values() if v["default_octave"] != 4)
    print(f"Samples needing octave correction: {oct_diff_cnt}/{len(valid)} ({oct_diff_cnt/len(valid)*100:.1f}%)")

    # === Visualize selected samples ===
    # Pick diverse samples: high/medium/low match, different octaves
    samples = []

    # High match, octave=4
    high4 = [(k, v) for k, v in valid.items() if v["default_octave"] == 4 and v["strict_match"] > 0.8]
    if high4:
        samples.extend(sorted(high4, key=lambda x: -x[1]["strict_match"])[:2])

    # High match, octave!=4 (shows improvement)
    high_fixed = [(k, v) for k, v in valid.items() if v["default_octave"] != 4 and v["strict_match"] > 0.7]
    if high_fixed:
        samples.extend(sorted(high_fixed, key=lambda x: x[1]["default_octave"])[:3])

    # Medium match
    medium = [(k, v) for k, v in valid.items() if 0.4 <= v["strict_match"] < 0.6]
    if medium:
        samples.extend(sorted(medium, key=lambda x: -x[1]["strict_match"])[:2])

    # Low match (problematic)
    low = [(k, v) for k, v in valid.items() if v["strict_match"] < 0.2]
    if low:
        samples.extend(sorted(low, key=lambda x: x[1]["strict_match"])[:2])

    print(f"\nGenerating visualizations for {len(samples)} samples...")

    for htid, result in samples:
        if htid not in index:
            continue
        entry = index[htid]
        rmvpe_path = os.path.join(RMVPE_DIR, entry["rmvpe_path"])
        final_path = os.path.join(FINAL_DIR, f"{htid}.mid")
        orig_path = None
        if "midi_path" in entry:
            orig_path = os.path.join(MIDI_DIR, entry["midi_path"])

        if not os.path.exists(rmvpe_path) or not os.path.exists(final_path):
            continue

        attrs = ht[htid]
        try:
            png = visualize_sample(htid, attrs, rmvpe_path, final_path,
                                   orig_path, result, VIS_DIR)
            print(f"  {htid}: saved {png}")
        except Exception as e:
            print(f"  {htid}: error - {e}")

    # === Save summary ===
    summary = {
        "total_samples": len(valid),
        "octave_4_count": sum(1 for v in valid.values() if v["default_octave"] == 4),
        "octave_corrected_count": sum(1 for v in valid.values() if v["default_octave"] != 4),
        "strict_match_mean": round(float(np.mean(strict_ours)), 4),
        "strict_match_median": round(float(np.median(strict_ours)), 4),
        "strict_match_at_4_mean": round(float(np.mean(strict_4)), 4),
        "improvement": round(float(delta), 4),
        "samples_above_50pct": sum(1 for s in strict_ours if s >= 0.5),
        "samples_above_70pct": sum(1 for s in strict_ours if s >= 0.7),
    }

    summary_path = os.path.join(BASE_DIR, "output", "evaluation_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
