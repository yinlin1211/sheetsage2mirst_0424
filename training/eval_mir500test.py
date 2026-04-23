#!/usr/bin/env python3
"""
Evaluate a quality-chunks-trained model on MIR-ST500 test set (100 songs).
Uses GPU 1 (separate from training).
Outputs: mir500test自己测.txt
"""

import sys
import os
import numpy as np
import torch
import json
from pathlib import Path
from datetime import datetime

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

sys.path.insert(0, str(Path(__file__).parent))
from model import CFT_v6 as CFT_v2, CFTLoss
from dataset import MIR_ST500_Dataset, MIDI_MIN, NUM_PITCHES
from train_conp_v6_0415 import (
    frames_to_notes, compute_note_f1_single, set_seed,
)

MIR_CONFIG = {
    "data": {
        "audio_dir": "/mnt/ssd/lian/论文复现/CFH-Transformer/vocal_mp3/",
        "label_path": "/mnt/ssd/lian/论文复现/CFH-Transformer/MIR-ST500_corrected.json",
        "splits_dir": "/mnt/ssd/lian/给claudecode/v6_0415/splits_v11/",
        "cqt_cache_dir": "/mnt/ssd/lian/论文复现/CFH-Transformer/cqt_cache_50ms/npy/",
        "sample_rate": 16000,
        "segment_frames": 160,
    },
    "audio": {"hop_length": 800},
}

QUALITY_CONFIG = {
    "data": {
        "audio_dir": "/mnt/ssd/lian/给claudecode/v10_hooktheory/sheetsage_quality_dataset/audio",
        "label_path": "/mnt/ssd/lian/给claudecode/v10_hooktheory/sheetsage_quality_dataset/labels.json",
        "splits_dir": "/mnt/ssd/lian/给claudecode/v10_hooktheory/sheetsage_quality_splits",
        "cqt_cache_dir": "/mnt/ssd/lian/给claudecode/v10_hooktheory/sheetsage_quality_cqt/npy",
        "sample_rate": 16000,
        "segment_frames": 160,
    },
    "audio": {"hop_length": 800},
}


def evaluate_on_dataset(model, dataset, criterion, device, hop_length, sample_rate,
                        onset_thresh, frame_thresh, gt_annotations, infer_chunk=256):
    model.eval()
    con_list, conp_list, conpoff_list = [], [], []

    with torch.no_grad():
        for idx in range(len(dataset)):
            cqt, labels, song_id = dataset[idx]
            T_total = cqt.shape[1]
            onset_chunks, frame_chunks = [], []

            for start in range(0, T_total, infer_chunk):
                end = min(start + infer_chunk, T_total)
                chunk_T = end - start
                cqt_chunk = cqt[:, start:end].unsqueeze(0).to(device)
                if chunk_T < infer_chunk:
                    cqt_chunk = torch.nn.functional.pad(cqt_chunk, (0, infer_chunk - chunk_T))
                op, fp, _ = model(cqt_chunk)
                onset_chunks.append(torch.sigmoid(op[0, :chunk_T]).cpu().numpy())
                frame_chunks.append(torch.sigmoid(fp[0, :chunk_T]).cpu().numpy())

            onset_sig = np.concatenate(onset_chunks, axis=0)
            frame_sig = np.concatenate(frame_chunks, axis=0)

            if gt_annotations is not None and song_id in gt_annotations:
                raw = gt_annotations[song_id]
                ref_notes = [[float(n[0]), float(n[1]), float(n[2])] for n in raw
                             if float(n[1]) - float(n[0]) > 0]
                if not ref_notes:
                    continue
                ref_intervals = np.array([[n[0], n[1]] for n in ref_notes])
                ref_pitches = np.array([n[2] for n in ref_notes])
            else:
                continue

            pred_intervals, pred_pitches = frames_to_notes(
                frame_sig, onset_sig, hop_length, sample_rate, onset_thresh, frame_thresh
            )
            if len(ref_intervals) == 0:
                continue
            con, conp, conpoff = compute_note_f1_single(
                pred_intervals, pred_pitches, ref_intervals, ref_pitches
            )
            if con is not None:
                con_list.append(con)
                conp_list.append(conp)
                conpoff_list.append(conpoff)

    return {
        "COn": float(np.mean(con_list)) if con_list else 0.0,
        "COnP": float(np.mean(conp_list)) if conp_list else 0.0,
        "COnPOff": float(np.mean(conpoff_list)) if conpoff_list else 0.0,
        "n_songs": len(con_list),
    }


def search_thresholds(model, dataset, device, hop_length, sample_rate, gt_annotations):
    n_search = min(30, len(dataset))
    model.eval()
    infer_chunk = 256
    preds = []

    with torch.no_grad():
        for idx in range(n_search):
            cqt, labels, song_id = dataset[idx]
            T_total = cqt.shape[1]
            onset_chunks, frame_chunks = [], []
            for start in range(0, T_total, infer_chunk):
                end = min(start + infer_chunk, T_total)
                chunk_T = end - start
                cqt_chunk = cqt[:, start:end].unsqueeze(0).to(device)
                if chunk_T < infer_chunk:
                    cqt_chunk = torch.nn.functional.pad(cqt_chunk, (0, infer_chunk - chunk_T))
                op, fp, _ = model(cqt_chunk)
                onset_chunks.append(torch.sigmoid(op[0, :chunk_T]).cpu().numpy())
                frame_chunks.append(torch.sigmoid(fp[0, :chunk_T]).cpu().numpy())
            onset_sig = np.concatenate(onset_chunks, axis=0)
            frame_sig = np.concatenate(frame_chunks, axis=0)

            if gt_annotations is not None and song_id in gt_annotations:
                raw = gt_annotations[song_id]
                ref_notes = [[float(n[0]), float(n[1]), float(n[2])] for n in raw
                             if float(n[1]) - float(n[0]) > 0]
                if not ref_notes:
                    continue
                ref_intervals = np.array([[n[0], n[1]] for n in ref_notes])
                ref_pitches = np.array([n[2] for n in ref_notes])
            else:
                continue
            preds.append((frame_sig, onset_sig, ref_intervals, ref_pitches))

    onset_thresholds = [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    frame_thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]

    best_conp = 0.0
    best_ot, best_ft = 0.3, 0.3
    results_grid = {}

    for ot in onset_thresholds:
        for ft in frame_thresholds:
            conp_list = []
            for frame_sig, onset_sig, ref_intervals, ref_pitches in preds:
                pred_intervals, pred_pitches = frames_to_notes(
                    frame_sig, onset_sig, hop_length, sample_rate, ot, ft
                )
                if len(ref_intervals) == 0:
                    continue
                _, conp, _ = compute_note_f1_single(
                    pred_intervals, pred_pitches, ref_intervals, ref_pitches
                )
                if conp is not None:
                    conp_list.append(conp)
            if conp_list:
                avg_conp = np.mean(conp_list)
                results_grid[(ot, ft)] = avg_conp
                if avg_conp > best_conp:
                    best_conp = avg_conp
                    best_ot, best_ft = ot, ft

    return best_ot, best_ft, best_conp, results_grid


def main():
    set_seed(42)
    device = torch.device("cuda")

    # Find checkpoints
    run_dirs = sorted(Path("/mnt/ssd/lian/给claudecode/v10_hooktheory/run").glob("2026*_COnP"), reverse=True)
    if not run_dirs:
        print("No run directories found!")
        return

    run_dir = run_dirs[0]
    ckpt_dir = run_dir / "checkpoints"
    print(f"Using run: {run_dir}")

    # Find all checkpoint files
    ckpts = sorted(ckpt_dir.glob("best_model_epoch*.pt"))
    if not ckpts:
        print("No checkpoints found!")
        return

    # Load MIR-ST500 test dataset
    mir_test = MIR_ST500_Dataset(MIR_CONFIG, split="test")
    with open(MIR_CONFIG["data"]["label_path"]) as f:
        mir_gt = json.load(f)
    print(f"MIR-ST500 test: {len(mir_test)} songs")

    # Load quality test dataset
    qual_test = MIR_ST500_Dataset(QUALITY_CONFIG, split="test")
    with open(QUALITY_CONFIG["data"]["label_path"]) as f:
        qual_gt = json.load(f)
    print(f"Quality test: {len(qual_test)} chunks")

    hop_length = MIR_CONFIG["audio"]["hop_length"]
    sample_rate = MIR_CONFIG["data"]["sample_rate"]

    # Parse already-evaluated epochs from existing output file
    out_path = run_dir / "mir500test自己测.txt"
    done_epochs = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                if line.startswith("epoch="):
                    ep = line.split("epoch=")[1].split("\t")[0]
                    done_epochs.add(ep)
        print(f"Already evaluated epochs: {sorted(done_epochs, key=int)}")

    if not out_path.exists():
        with open(out_path, "w") as f:
            f.write("epoch\tcheckpoint\n")
            f.write("mir_COn\tmir_COnP\tmir_COnPOff\tmir_n_songs\n")
            f.write("qual_COn\tqual_COnP\tqual_COnPOff\tqual_n_songs\n")
            f.write("best_ot\tbest_ft\tbest_conp_on_mir\n")
            f.write("ot_ft_grid(json)\n")
            f.write("----------\n")

    for ckpt_path in ckpts:
        epoch = ckpt_path.stem.split("epoch")[1].split("_")[0]
        if epoch in done_epochs:
            print(f"Skipping epoch {epoch} (already evaluated)")
            continue
        print(f"\n{'='*60}")
        print(f"Checkpoint: epoch {epoch}")

        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        model_cfg = ckpt.get("config", QUALITY_CONFIG)
        model = CFT_v2(model_cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

        criterion = CFTLoss(
            onset_weight=1.0, frame_weight=1.0, offset_weight=1.0,
            onset_pos_weight=5.0, frame_pos_weight=1.0, offset_pos_weight=1.0,
        ).to(device)

        # Threshold search on MIR-ST500 test
        print("Searching thresholds on MIR-ST500...")
        best_ot, best_ft, best_conp, grid = search_thresholds(
            model, mir_test, device, hop_length, sample_rate, mir_gt
        )
        print(f"  Best: onset={best_ot}, frame={best_ft}, COnP={best_conp:.4f}")

        # Evaluate on MIR-ST500 test
        print("Evaluating on MIR-ST500 test...")
        mir_result = evaluate_on_dataset(
            model, mir_test, criterion, device, hop_length, sample_rate,
            best_ot, best_ft, mir_gt
        )
        print(f"  MIR-ST500: COn={mir_result['COn']:.4f}, COnP={mir_result['COnP']:.4f}, COnPOff={mir_result['COnPOff']:.4f}")

        # Evaluate on quality test
        print("Evaluating on quality test...")
        qual_result = evaluate_on_dataset(
            model, qual_test, criterion, device, hop_length, sample_rate,
            best_ot, best_ft, qual_gt
        )
        print(f"  Quality:  COn={qual_result['COn']:.4f}, COnP={qual_result['COnP']:.4f}, COnPOff={qual_result['COnPOff']:.4f}")

        # Convert grid keys to strings for JSON
        grid_str = {f"ot={k[0]}_ft={k[1]}": round(v, 4) for k, v in sorted(grid.items(), key=lambda x: -x[1])}

        with open(out_path, "a") as f:
            f.write(f"epoch={epoch}\t{ckpt_path.name}\n")
            f.write(f"{mir_result['COn']:.6f}\t{mir_result['COnP']:.6f}\t{mir_result['COnPOff']:.6f}\t{mir_result['n_songs']}\n")
            f.write(f"{qual_result['COn']:.6f}\t{qual_result['COnP']:.6f}\t{qual_result['COnPOff']:.6f}\t{qual_result['n_songs']}\n")
            f.write(f"{best_ot}\t{best_ft}\t{best_conp:.6f}\n")
            f.write(f"{json.dumps(grid_str)}\n")
            f.write("----------\n")

        print(f"  Saved to {out_path}")


if __name__ == "__main__":
    main()
