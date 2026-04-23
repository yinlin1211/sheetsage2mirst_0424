#!/usr/bin/env python3
"""
Build ID index: map HookTheory ID to YouTube ID, RMVPE path.
Only requires JSON melody annotations + RMVPE F0 (no trimmed_midi needed).
Output: output/id_index.json
"""

import json
import os
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, "Hooktheory.json")
RMVPE_DIR = os.path.join(BASE_DIR, "rmvpe")
MIDI_DIR = os.path.join(BASE_DIR, "trimmed_midi")
OUT_DIR = os.path.join(BASE_DIR, "output")


def build_rmvpe_index():
    """Build HookTheory ID -> RMVPE file path mapping."""
    rmvpe_map = {}
    with open(JSON_PATH) as f:
        ht = json.load(f)
    all_htids = set(ht.keys())

    for fname in os.listdir(RMVPE_DIR):
        if not fname.endswith("_f0.npy"):
            continue
        stem = fname[:-7]  # remove _f0.npy
        if stem.endswith("_vocals"):
            stem = stem[:-7]

        full_path = os.path.join(RMVPE_DIR, fname)

        # Strategy: try to find any htid as a suffix of the stem
        # htid can contain underscores (e.g. "d_gw-XaroGV"), so rsplit doesn't work
        # Instead, check each htid to see if stem ends with "_{htid}"
        matched = False
        for htid in all_htids:
            if htid and stem.endswith("_" + htid):
                rmvpe_map[htid] = full_path
                matched = True
                break
        if matched:
            continue

        # Fallback: substring search
        for htid in all_htids:
            if htid and htid in stem:
                rmvpe_map[htid] = full_path
                matched = True
                break

    return rmvpe_map


def build_midi_index():
    """Build HookTheory ID -> trimmed MIDI file path mapping."""
    midi_map = {}
    for fname in os.listdir(MIDI_DIR):
        m = re.search(r"\(([^)]+)\)", fname)
        if m:
            htid = m.group(1)
            midi_map[htid] = os.path.join(MIDI_DIR, fname)
    return midi_map


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    with open(JSON_PATH) as f:
        ht = json.load(f)

    print(f"JSON entries: {len(ht)}")

    # Filter to entries with MELODY and REFINED_ALIGNMENT tags
    melody_htids = set()
    for htid, attrs in ht.items():
        tags = attrs.get("tags", [])
        if isinstance(tags[0] if tags else None, list):
            tags = [t for sublist in tags for t in (sublist if isinstance(sublist, list) else [sublist])]
        if "MELODY" in tags and "REFINED_ALIGNMENT" in tags:
            melody_htids.add(htid)

    print(f"Entries with MELODY + REFINED_ALIGNMENT: {len(melody_htids)}")

    rmvpe_map = build_rmvpe_index()
    midi_map = build_midi_index()

    print(f"RMVPE matched: {len(rmvpe_map)}")
    print(f"MIDI matched: {len(midi_map)}")

    # Two-way intersection: JSON melody + RMVPE (no trimmed_midi needed)
    common = melody_htids & set(rmvpe_map.keys())
    print(f"Two-way overlap (JSON + RMVPE): {len(common)}")

    # Build final index
    index = {}
    for htid in sorted(common):
        attrs = ht[htid]
        entry = {
            "htid": htid,
            "youtube_id": attrs.get("youtube", {}).get("id", ""),
            "rmvpe_path": os.path.basename(rmvpe_map[htid]),
            "split": attrs.get("split", ""),
            "num_beats": attrs.get("annotations", {}).get("num_beats", 0),
            "num_melody_notes": len(attrs.get("annotations", {}).get("melody", [])),
            "num_harmony_chords": len(attrs.get("annotations", {}).get("harmony", [])),
            "has_refined_alignment": "REFINED_ALIGNMENT"
            in [
                t
                for sublist in attrs.get("tags", [])
                for t in (sublist if isinstance(sublist, list) else [sublist])
            ],
        }
        if htid in midi_map:
            entry["midi_path"] = os.path.basename(midi_map[htid])
        index[htid] = entry

    out_path = os.path.join(OUT_DIR, "id_index.json")
    with open(out_path, "w") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)

    print(f"\nIndex saved to {out_path}")
    print(f"Total entries: {len(index)}")

    # Stats
    splits = {}
    for entry in index.values():
        s = entry["split"]
        splits[s] = splits.get(s, 0) + 1
    print(f"Splits: {splits}")


if __name__ == "__main__":
    main()
