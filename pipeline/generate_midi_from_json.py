#!/usr/bin/env python3
"""
Generate MIDI from HookTheory JSON annotations with configurable default_octave.
Uses refined alignment for beat→time mapping.
"""

import json
import os
import numpy as np
import pretty_midi

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, "Hooktheory.json")
OUT_DIR = os.path.join(BASE_DIR, "output")

SEGMENT_MIDI_PITCH = 75


def beat_to_time_fn(beats, times):
    """Create a beat→time interpolation function."""
    beats = np.array(beats, dtype=float)
    times = np.array(times, dtype=float)
    def fn(beat):
        return float(np.interp(beat, beats, times))
    return fn


def generate_melody_notes(melody_annot, beat_to_time, default_octave=4):
    """Convert JSON melody annotations to list of (onset_sec, offset_sec, pitch)."""
    notes = []
    for n in melody_annot:
        onset_beat = n["onset"]
        offset_beat = n["offset"]
        octave = n["octave"]
        pitch_class = n["pitch_class"]

        onset_sec = beat_to_time(onset_beat)
        offset_sec = beat_to_time(offset_beat)
        pitch = (1 + default_octave + octave) * 12 + pitch_class

        if offset_sec <= onset_sec:
            offset_sec = onset_sec + 0.05

        notes.append((onset_sec, offset_sec, pitch))
    return notes


def generate_harmony_notes(harmony_annot, beat_to_time, default_octave=3):
    """Convert JSON harmony annotations to list of (onset_sec, offset_sec, [pitches])."""
    chords = []
    for h in harmony_annot:
        onset_beat = h["onset"]
        offset_beat = h["offset"]
        root_pc = h["root_pitch_class"]
        intervals = h.get("root_position_intervals", [])

        onset_sec = beat_to_time(onset_beat)
        offset_sec = beat_to_time(offset_beat)
        if offset_sec <= onset_sec:
            offset_sec = onset_sec + 0.05

        # Build chord pitches
        pitches = [(1 + default_octave) * 12 + root_pc]
        cumulative = root_pc
        for interval in intervals:
            cumulative += interval
            pitches.append((1 + default_octave) * 12 + (cumulative % 12))

        chords.append((onset_sec, offset_sec, pitches))
    return chords


def create_midi(melody_notes, harmony_chords, segment_start, segment_end,
                time_offset=0.0):
    """Create a pretty_midi object from generated notes."""
    midi = pretty_midi.PrettyMIDI(initial_tempo=120)

    # SEGMENT track
    seg_inst = pretty_midi.Instrument(0, is_drum=True, name="SEGMENT")
    for t in [segment_start, segment_end]:
        seg_inst.notes.append(pretty_midi.Note(
            start=t + time_offset,
            end=t + time_offset + 0.01,
            pitch=SEGMENT_MIDI_PITCH,
            velocity=127,
        ))
    midi.instruments.append(seg_inst)

    # MELODY track
    mel_inst = pretty_midi.Instrument(0, is_drum=False, name="MELODY")
    for onset, offset, pitch in melody_notes:
        mel_inst.notes.append(pretty_midi.Note(
            start=max(0.0, onset + time_offset),
            end=max(0.0, offset + time_offset),
            pitch=pitch,
            velocity=100,
        ))
    midi.instruments.append(mel_inst)

    # HARMONY track
    if harmony_chords:
        harm_inst = pretty_midi.Instrument(0, is_drum=False, name="HARMONY")
        for onset, offset, pitches in harmony_chords:
            for p in pitches:
                harm_inst.notes.append(pretty_midi.Note(
                    start=max(0.0, onset + time_offset),
                    end=max(0.0, offset + time_offset),
                    pitch=p,
                    velocity=60,
                ))
        midi.instruments.append(harm_inst)

    return midi


def midi_to_frames(midi_obj, fps=100):
    """Convert MELODY track to frame-level pitch array."""
    melody_inst = None
    for inst in midi_obj.instruments:
        if inst.name == "MELODY":
            melody_inst = inst
            break
    if melody_inst is None or not melody_inst.notes:
        return np.array([])

    end_time = max(n.end for n in melody_inst.notes)
    total_frames = int(end_time * fps) + 1
    frames = np.zeros(total_frames)

    for note in melody_inst.notes:
        i0 = max(0, int(note.start * fps))
        i1 = min(total_frames, int(note.end * fps) + 1)
        frames[i0:i1] = note.pitch

    return frames


def process_one(htid, attrs, default_octave=4, time_offset=0.0):
    """Process a single entry: JSON → MIDI. Returns (midi, melody_notes, metadata)."""
    refined = attrs["alignment"]["refined"]
    beat_to_time = beat_to_time_fn(refined["beats"], refined["times"])

    melody_annot = attrs["annotations"]["melody"]
    harmony_annot = attrs["annotations"].get("harmony", [])
    num_beats = attrs["annotations"]["num_beats"]

    segment_start = beat_to_time(0)
    segment_end = beat_to_time(num_beats)

    melody_notes = generate_melody_notes(melody_annot, beat_to_time, default_octave)
    harmony_chords = generate_harmony_notes(harmony_annot, beat_to_time)

    midi = create_midi(melody_notes, harmony_chords, segment_start, segment_end, time_offset)

    metadata = {
        "htid": htid,
        "default_octave": default_octave,
        "time_offset": time_offset,
        "num_melody_notes": len(melody_notes),
        "segment_start": segment_start,
        "segment_end": segment_end,
    }

    return midi, melody_notes, metadata


if __name__ == "__main__":
    # Quick test: generate one MIDI
    with open(JSON_PATH) as f:
        ht = json.load(f)

    # Pick a sample with RMVPE
    sample_htid = "kygz-KaPmKB"
    attrs = ht[sample_htid]

    midi, notes, meta = process_one(sample_htid, attrs, default_octave=4)

    os.makedirs(OUT_DIR, exist_ok=True)
    test_path = os.path.join(OUT_DIR, "test_gen.mid")
    midi.write(test_path)

    print(f"Generated {meta['num_melody_notes']} notes for {sample_htid}")
    print(f"Segment: {meta['segment_start']:.2f}s - {meta['segment_end']:.2f}s")
    print(f"Saved to {test_path}")

    # Show pitch range
    pitches = [p for _, _, p in notes]
    print(f"Pitch range: {min(pitches)} - {max(pitches)} (MIDI)")
