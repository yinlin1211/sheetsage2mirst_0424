#!/usr/bin/env python3
"""
Evaluate quality chunks against MIR-ST500 baseline.
Recomputes recall/precision/coverage per chunk, compares
with MIR-ST500 chunk-level distribution, and visualizes selected chunks.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pretty_midi

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, "Hooktheory.json")
RMVPE_DIR = os.path.join(BASE_DIR, "rmvpe")
INDEX_PATH = os.path.join(BASE_DIR, "output", "id_index.json")
INFERENCE_PATH = os.path.join(BASE_DIR, "output", "octave_inference.json")
CHUNKS_PATH = os.path.join(BASE_DIR, "output", "quality_chunks.json")
CHUNKS_MIDI_DIR = os.path.join(BASE_DIR, "output", "quality_chunks_midi")
VIS_DIR = os.path.join(BASE_DIR, "output", "chunk_vis")

FPS = 100
RMVPE_HOP = 0.01
PITCH_TOL = 2

# MIR-ST500 chunk-level baseline (measured from 500 songs)
MIR_BASELINE = {
    "recall_mean": 0.797,
    "recall_median": 0.821,
    "precision_mean": 0.831,
    "precision_median": 0.839,
    "coverage_mean": 0.881,
    "coverage_median": 0.910,
    "recall_ge07": 0.861,
    "precision_ge07": 0.958,
    "coverage_ge07": 0.939,
    "all_ge07": 0.845,
}


def hz_to_midi_scalar(hz):
    if hz <= 0:
        return 0.0
    return 69.0 + 12.0 * np.log2(hz / 440.0)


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


def midi_to_melody_frames(midi_path, fps=FPS):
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


def notes_to_frames(notes, fps=FPS):
    if not notes:
        return np.array([])
    max_end = max(n[1] for n in notes)
    total = int(max_end * fps) + 1
    frames = np.zeros(total)
    for onset, offset, pitch in notes:
        i0 = max(0, int(onset * fps))
        i1 = min(total, int(offset * fps) + 1)
        if i0 < i1:
            frames[i0:i1] = pitch
    return frames


def compute_metrics_from_notes(chunk_notes, rmvpe_frames, onset_sec, fps=FPS):
    """Recompute recall/precision/coverage from notes + RMVPE frames."""
    midi_frames = notes_to_frames(chunk_notes, fps)
    if len(midi_frames) == 0:
        return 0.0, 0.0, 0.0

    # Offset RMVPE to chunk start
    f0_start = int(onset_sec * fps)
    f0_end = f0_start + len(midi_frames)
    if f0_end > len(rmvpe_frames):
        f0_end = len(rmvpe_frames)
        midi_frames = midi_frames[:f0_end - f0_start]
    rmvpe_chunk = rmvpe_frames[f0_start:f0_end]

    if len(midi_frames) == 0 or len(rmvpe_chunk) == 0:
        return 0.0, 0.0, 0.0

    midi_v = midi_frames > 0
    rmvpe_v = rmvpe_chunk > 0
    both_v = midi_v & rmvpe_v

    n_rv = int(np.sum(rmvpe_v))
    n_mv = int(np.sum(midi_v))

    if n_rv == 0 or n_mv == 0:
        return 0.0, 0.0, 0.0

    coverage = float(np.sum(both_v)) / n_rv
    pitch_diff = np.abs(midi_frames[both_v] - rmvpe_chunk[both_v])
    matched = int(np.sum(pitch_diff <= PITCH_TOL))
    recall = float(matched) / n_rv
    precision = float(matched) / n_mv

    return recall, precision, coverage


def visualize_chunk(chunk, rmvpe_frames, vis_dir):
    os.makedirs(vis_dir, exist_ok=True)
    chunk_id = chunk["chunk_id"]
    onset_sec = chunk["onset_sec"]
    offset_sec = chunk["offset_sec"]

    # RMVPE segment
    f0_start = int(onset_sec * FPS)
    f0_end = int(offset_sec * FPS)
    rmvpe_seg = rmvpe_frames[f0_start:f0_end]

    # MIDI from notes
    midi_frames = notes_to_frames(chunk["notes"], FPS)

    n_rows = 2
    fig, axes = plt.subplots(n_rows, 1, figsize=(14, 4), sharex=True)

    # Row 1: RMVPE
    voiced = rmvpe_seg > 0
    t_r = np.arange(len(rmvpe_seg)) / FPS
    if np.any(voiced):
        axes[0].scatter(t_r[voiced], rmvpe_seg[voiced], s=1, c="#FF9800", alpha=0.6, linewidths=0)
    axes[0].set_ylabel("MIDI Pitch")
    axes[0].set_ylim(30, 95)
    axes[0].set_title("RMVPE F0", fontsize=9, loc="left")
    axes[0].grid(axis="y", linestyle="--", linewidth=0.3, alpha=0.5)

    # Row 2: Our MIDI
    t_m = np.arange(len(midi_frames)) / FPS
    voiced_m = midi_frames > 0
    if np.any(voiced_m):
        axes[1].scatter(t_m[voiced_m], midi_frames[voiced_m], s=1, c="#9C27B0", alpha=0.6, linewidths=0)
    axes[1].set_ylabel("MIDI Pitch")
    axes[1].set_ylim(30, 95)
    axes[1].set_title(
        f"Corrected (R={chunk['recall']:.2f} P={chunk['precision']:.2f} C={chunk['coverage']:.2f})",
        fontsize=9, loc="left"
    )
    axes[1].grid(axis="y", linestyle="--", linewidth=0.3, alpha=0.5)
    axes[1].set_xlabel("Time (s)")

    fig.suptitle(f"{chunk_id} — {chunk['htid']}", fontsize=10, fontweight="bold")
    plt.tight_layout()

    out_path = os.path.join(vis_dir, f"{chunk_id}.png")
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    with open(CHUNKS_PATH) as f:
        data = json.load(f)
    with open(INDEX_PATH) as f:
        index = json.load(f)

    chunks = data["chunks"]
    print(f"Total chunks to evaluate: {len(chunks)}")

    # Recompute metrics for a sample of chunks
    recomputed = []
    sample_size = min(1000, len(chunks))
    sample_indices = np.random.choice(len(chunks), size=sample_size, replace=False)

    for idx in sample_indices:
        c = chunks[idx]
        htid = c["htid"]
        if htid not in index:
            continue
        entry = index[htid]
        rmvpe_path = os.path.join(RMVPE_DIR, entry["rmvpe_path"])
        if not os.path.exists(rmvpe_path):
            continue

        f0 = np.load(rmvpe_path)
        rmvpe_frames = rmvpe_to_frames(f0)

        rec, prec, cov = compute_metrics_from_notes(
            c["notes"], rmvpe_frames, c["onset_sec"]
        )
        recomputed.append({
            "chunk_id": c["chunk_id"],
            "htid": htid,
            "recall_reported": c["recall"],
            "precision_reported": c["precision"],
            "coverage_reported": c["coverage"],
            "recall_recomputed": round(rec, 4),
            "precision_recomputed": round(prec, 4),
            "coverage_recomputed": round(cov, 4),
        })

    # Overall statistics from all chunks (reported values)
    recalls = np.array([c["recall"] for c in chunks])
    precisions = np.array([c["precision"] for c in chunks])
    coverages = np.array([c["coverage"] for c in chunks])
    durations = np.array([c["duration"] for c in chunks])
    n_notes = np.array([c["n_notes"] for c in chunks])

    print(f"\n{'='*60}")
    print(f"OUR DATASET ({len(chunks)} chunks)")
    print(f"{'='*60}")
    print(f"Recall:    mean={recalls.mean():.4f}, median={np.median(recalls):.4f}")
    print(f"Precision: mean={precisions.mean():.4f}, median={np.median(precisions):.4f}")
    print(f"Coverage:  mean={coverages.mean():.4f}, median={np.median(coverages):.4f}")
    print(f"Duration:  mean={durations.mean():.1f}s")
    print(f"N_notes:   mean={n_notes.mean():.1f}")

    print(f"\n{'='*60}")
    print(f"COMPARISON WITH MIR-ST500 (chunk-level)")
    print(f"{'='*60}")

    for metric, ours, baseline_key in [
        ("Recall", recalls, "recall_mean"),
        ("Precision", precisions, "precision_mean"),
        ("Coverage", coverages, "coverage_mean"),
    ]:
        ours_mean = ours.mean()
        theirs_mean = MIR_BASELINE[baseline_key]
        print(f"{metric:12s}: ours={ours_mean:.4f}, MIR-ST500={theirs_mean:.4f}, "
              f"diff={ours_mean - theirs_mean:+.4f}")

    for metric, ours, ge07_key in [
        ("Recall", recalls, "recall_ge07"),
        ("Precision", precisions, "precision_ge07"),
        ("Coverage", coverages, "coverage_ge07"),
    ]:
        ours_pct = np.sum(ours >= 0.7) / len(ours)
        theirs_pct = MIR_BASELINE[ge07_key]
        print(f"{metric:12s} >= 0.7: ours={ours_pct:.3f}, MIR-ST500={theirs_pct:.3f}")

    all_07 = np.sum((recalls >= 0.7) & (precisions >= 0.7) & (coverages >= 0.7))
    print(f"All three >= 0.7: ours={all_07/len(chunks):.3f}, MIR-ST500={MIR_BASELINE['all_ge07']:.3f}")

    # Verify recomputed vs reported
    if recomputed:
        rec_diff = [r["recall_reported"] - r["recall_recomputed"] for r in recomputed]
        prec_diff = [r["precision_reported"] - r["precision_recomputed"] for r in recomputed]
        cov_diff = [r["coverage_reported"] - r["coverage_recomputed"] for r in recomputed]
        print(f"\nVerification (n={len(recomputed)}):")
        print(f"  Recall diff:    mean={np.mean(rec_diff):.4f}, max={np.max(np.abs(rec_diff)):.4f}")
        print(f"  Precision diff: mean={np.mean(prec_diff):.4f}, max={np.max(np.abs(prec_diff)):.4f}")
        print(f"  Coverage diff:  mean={np.mean(cov_diff):.4f}, max={np.max(np.abs(cov_diff)):.4f}")

    # Visualize selected chunks
    print(f"\nGenerating visualizations...")

    # Pick diverse samples
    viz_chunks = []
    # High recall
    high = sorted(chunks, key=lambda c: -c["recall"])[:3]
    viz_chunks.extend(high)
    # Medium
    medium = [c for c in chunks if 0.7 <= c["recall"] <= 0.8]
    if medium:
        viz_chunks.extend(medium[:3])
    # Different recall/precision tradeoffs
    low_prec = sorted(chunks, key=lambda c: c["precision"])[:2]
    viz_chunks.extend(low_prec)

    seen = set()
    for c in viz_chunks:
        cid = c["chunk_id"]
        if cid in seen:
            continue
        seen.add(cid)

        htid = c["htid"]
        if htid not in index:
            continue
        entry = index[htid]
        rmvpe_path = os.path.join(RMVPE_DIR, entry["rmvpe_path"])
        if not os.path.exists(rmvpe_path):
            continue
        f0 = np.load(rmvpe_path)
        rmvpe_frames = rmvpe_to_frames(f0)

        try:
            png = visualize_chunk(c, rmvpe_frames, VIS_DIR)
            print(f"  {cid}: saved {png}")
        except Exception as e:
            print(f"  {cid}: error - {e}")

    # Save summary
    summary = {
        "total_chunks": len(chunks),
        "recall_mean": round(float(recalls.mean()), 4),
        "recall_median": round(float(np.median(recalls)), 4),
        "precision_mean": round(float(precisions.mean()), 4),
        "precision_median": round(float(np.median(precisions)), 4),
        "coverage_mean": round(float(coverages.mean()), 4),
        "coverage_median": round(float(np.median(coverages)), 4),
        "recall_ge07": round(float(np.sum(recalls >= 0.7) / len(recalls)), 4),
        "precision_ge07": round(float(np.sum(precisions >= 0.7) / len(precisions)), 4),
        "coverage_ge07": round(float(np.sum(coverages >= 0.7) / len(coverages)), 4),
        "all_ge07": round(float(all_07 / len(chunks)), 4),
        "duration_mean": round(float(durations.mean()), 2),
        "n_notes_mean": round(float(n_notes.mean()), 1),
        "mir_st500_baseline": MIR_BASELINE,
    }

    summary_path = os.path.join(BASE_DIR, "output", "chunk_evaluation.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
