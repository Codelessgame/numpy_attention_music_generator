#!/usr/bin/env python3
"""
Music Generation Script for NumPy Attention Music Generator.

Loads trained model weights from `music_model_weights.npz`, runs autoregressive
inference with causal self-attention, and generates a playable MIDI file (.mid).
Features mild probabilistic sampling (with narrow candidate pool and sustain inertia)
as well as deterministic Top-K selection.
"""

import os
import sys
import argparse
import struct
import numpy as np

# ---------------------------------------------------------------------------
# Core Model & Inference Architecture (Self-contained)
# ---------------------------------------------------------------------------

def softmax(x):
    """Numerically stable softmax along the last axis."""
    max_x = np.max(x, axis=-1, keepdims=True)
    exps = np.exp(x - max_x)
    sum_exps = np.sum(exps, axis=-1, keepdims=True)
    return exps / np.maximum(sum_exps, 1e-12)


class AttentionInference:
    """Causal Self-Attention layer for inference."""
    def __init__(self, input_dim=128, embedded_dim=64):
        self.scale = 1.0 / np.sqrt(embedded_dim)
        self.W_query = np.zeros((input_dim, embedded_dim))
        self.W_key = np.zeros((input_dim, embedded_dim))
        self.W_value = np.zeros((input_dim, embedded_dim))

    def forward(self, x):
        # x shape: (seq_length, input_dim)
        Q = np.dot(x, self.W_query)
        K = np.dot(x, self.W_key)
        V = np.dot(x, self.W_value)

        scores = np.dot(Q, K.T) * self.scale
        seq_length = scores.shape[0]

        # Causal mask: mask out future tokens
        mask = np.triu(np.full((seq_length, seq_length), -np.inf), k=1)
        scores = scores + mask

        attention_weights = softmax(scores)
        attention_output = np.dot(attention_weights, V)
        return attention_output


class LeakyReluInference:
    """Dense layer with Leaky ReLU activation for inference."""
    def __init__(self, input_dim, output_dim, alpha=0.01):
        self.weights = np.zeros((input_dim, output_dim))
        self.bias = np.zeros((1, output_dim))
        self.alpha = alpha

    def forward(self, x):
        z = np.dot(x, self.weights) + self.bias
        return np.where(z > 0, z, z * self.alpha)


class MusicGeneratorModel:
    """Inference Model matching the trained 4-layer architecture."""
    def __init__(self):
        self.l1 = AttentionInference(input_dim=128, embedded_dim=64)
        self.l2 = LeakyReluInference(input_dim=64, output_dim=128)
        self.l3 = LeakyReluInference(input_dim=128, output_dim=128)
        self.l4 = LeakyReluInference(input_dim=128, output_dim=128)

    def load_weights(self, weights_path="music_model_weights.npz"):
        if not os.path.exists(weights_path):
            raise FileNotFoundError(
                f"Weights file not found: '{weights_path}'. "
                f"Please ensure '{weights_path}' exists or run training first."
            )

        data = np.load(weights_path)
        self.l1.W_query = data['l1_Wq']
        self.l1.W_key   = data['l1_Wk']
        self.l1.W_value = data['l1_Wv']
        self.l2.weights = data['l2_w']
        self.l2.bias    = data['l2_b']
        self.l3.weights = data['l3_w']
        self.l3.bias    = data['l3_b']
        self.l4.weights = data['l4_w']
        self.l4.bias    = data['l4_b']
        print(f"Loaded weights successfully from '{weights_path}'.")

    def forward(self, x):
        out1 = self.l1.forward(x)
        out2 = self.l2.forward(out1)
        out3 = self.l3.forward(out2)
        out4 = self.l4.forward(out3)
        return out4


# ---------------------------------------------------------------------------
# MIDI Encoding (PrettyMIDI + Pure Python SMF Fallback)
# ---------------------------------------------------------------------------

def encode_vlq(value: int) -> bytes:
    """Encodes an integer into MIDI variable-length quantity format."""
    buffer = [value & 0x7F]
    value >>= 7
    while value > 0:
        buffer.insert(0, (value & 0x7F) | 0x80)
        value >>= 7
    return bytes(buffer)


def save_midi_fallback(notes, output_path, bpm=120, ticks_per_beat=480):
    """
    Pure Python Standard MIDI File (Type 0) writer fallback.
    No external dependencies required.
    """
    ticks_per_sec = ticks_per_beat * (bpm / 60.0)
    events = []

    # Tempo Meta Event: 120 BPM -> 500,000 microseconds per quarter note
    tempo_us = int(60_000_000 / bpm)
    tempo_event = bytes([
        0xFF, 0x51, 0x03,
        (tempo_us >> 16) & 0xFF,
        (tempo_us >> 8) & 0xFF,
        tempo_us & 0xFF
    ])
    events.append((0, 0, tempo_event))

    # Add Note On / Note Off events
    for pitch, start_sec, end_sec, velocity in notes:
        pitch = int(np.clip(pitch, 0, 127))
        velocity = int(np.clip(velocity, 1, 127))
        start_tick = int(round(start_sec * ticks_per_sec))
        end_tick = max(start_tick + 1, int(round(end_sec * ticks_per_sec)))

        # Priority 1 for note_off, 2 for note_on so note_off fires first at same tick
        events.append((start_tick, 2, bytes([0x90, pitch, velocity])))
        events.append((end_tick, 1, bytes([0x80, pitch, 0])))

    events.sort(key=lambda item: (item[0], item[1]))

    track_bytes = bytearray()
    last_tick = 0
    for tick, _, event_bytes in events:
        delta = tick - last_tick
        track_bytes.extend(encode_vlq(delta))
        track_bytes.extend(event_bytes)
        last_tick = tick

    # End of Track event
    track_bytes.extend(encode_vlq(0))
    track_bytes.extend(b'\xFF\x2F\x00')

    # Standard MIDI File Header (Format 0, 1 Track)
    header_chunk = b'MThd' + struct.pack('>IHHH', 6, 0, 1, ticks_per_beat)
    track_chunk = b'MTrk' + struct.pack('>I', len(track_bytes)) + track_bytes

    with open(output_path, 'wb') as f:
        f.write(header_chunk + track_chunk)


def piano_roll_to_notes(piano_roll, sampling_rate, velocity=100):
    """
    Converts a binary piano roll [total_steps, 128] into sustained note events.
    Merges consecutive active frames into continuous notes for natural sustain.
    """
    total_steps, num_pitches = piano_roll.shape
    notes = []

    for pitch in range(num_pitches):
        is_active = False
        start_step = 0

        for step in range(total_steps):
            active = (piano_roll[step, pitch] > 0.5)
            if active and not is_active:
                is_active = True
                start_step = step
            elif not active and is_active:
                is_active = False
                start_sec = start_step / sampling_rate
                end_sec = step / sampling_rate
                notes.append((pitch, start_sec, end_sec, velocity))

        if is_active:
            start_sec = start_step / sampling_rate
            end_sec = total_steps / sampling_rate
            notes.append((pitch, start_sec, end_sec, velocity))

    # Sort notes by start time, then pitch
    notes.sort(key=lambda n: (n[1], n[0]))
    return notes


def get_writable_path(path):
    """If a file is locked by a media player, find an available incremented filename."""
    if not os.path.exists(path):
        return path
    try:
        with open(path, 'ab'):
            return path
    except PermissionError:
        base, ext = os.path.splitext(path)
        counter = 1
        while True:
            candidate = f"{base}_{counter}{ext}"
            if not os.path.exists(candidate):
                return candidate
            try:
                with open(candidate, 'ab'):
                    return candidate
            except PermissionError:
                counter += 1


def save_notes_to_midi(notes, output_path, velocity=100):
    """Saves notes to a MIDI file using pretty_midi if available, else fallback."""
    target_path = get_writable_path(output_path)
    if target_path != output_path:
        print(f"Notice: '{output_path}' is currently open in another program. Saving to '{target_path}' instead.")

    saved_with_pretty_midi = False
    try:
        import pretty_midi
        midi = pretty_midi.PrettyMIDI()
        piano = pretty_midi.Instrument(program=0)  # Acoustic Grand Piano
        for pitch, start, end, vel in notes:
            piano.notes.append(pretty_midi.Note(
                velocity=int(vel),
                pitch=int(pitch),
                start=float(start),
                end=float(end)
            ))
        midi.instruments.append(piano)
        midi.write(target_path)
        saved_with_pretty_midi = True
    except Exception:
        # Fallback to pure Python MIDI writer
        save_midi_fallback(notes, target_path, bpm=120)

    backend = "pretty_midi" if saved_with_pretty_midi else "built-in MIDI writer"
    print(f"Exported {len(notes)} notes to '{target_path}' using {backend}.")
    return target_path


# ---------------------------------------------------------------------------
# Seeding Engines
# ---------------------------------------------------------------------------

def create_seed(seed_type, sequence_length=50, sampling_rate=10, seed_midi_path=None):
    """
    Creates an initial priming sequence of shape (sequence_length, 128).
    Supports 'chord', 'silence', or 'midi'.
    """
    seed = np.zeros((sequence_length, 128), dtype=float)

    if seed_type == 'chord':
        # Priming with a harmonic chord progression in middle register
        # First 15 steps: C major triad (C4=60, E4=64, G4=67)
        seed[0:15, [60, 64, 67]] = 1.0
        # Next 15 steps: A minor triad (A3=57, C4=60, E4=64)
        seed[15:30, [57, 60, 64]] = 1.0
        # Steps 30-45: F major chord (F3=53, A3=57, C4=60)
        seed[30:45, [53, 57, 60]] = 1.0
        # Steps 45-50: G dominant (G3=55, B3=59, D4=62)
        seed[45:50, [55, 59, 62]] = 1.0
        print(f"Generated synthetic '{seed_type}' seed (C - Am - F - G progression).")

    elif seed_type == 'silence':
        print("Generated 'silence' seed (all zeros).")

    elif seed_type == 'midi':
        target_path = seed_midi_path
        if not target_path or not os.path.exists(target_path):
            dataset_root = "maestro_midi_data"
            found_midis = []
            for root, _, files in os.walk(dataset_root):
                for file in files:
                    if file.lower().endswith(('.mid', '.midi')):
                        found_midis.append(os.path.join(root, file))
            if found_midis:
                target_path = found_midis[0]
                print(f"No specific --seed_midi provided. Selected dataset sample: {target_path}")
            else:
                print("No MIDI files found in dataset. Falling back to 'chord' seed.")
                return create_seed('chord', sequence_length, sampling_rate)

        try:
            import pretty_midi
            midi_data = pretty_midi.PrettyMIDI(target_path)
            piano_roll = midi_data.get_piano_roll(fs=sampling_rate)
            matrix = (piano_roll.T > 0).astype(float)
            if len(matrix) >= sequence_length:
                seed = matrix[:sequence_length]
            else:
                seed[:len(matrix)] = matrix
            print(f"Successfully primed seed from '{target_path}'.")
        except Exception as e:
            print(f"Warning: Failed to load MIDI seed '{target_path}': {e}. Falling back to chord seed.")
            return create_seed('chord', sequence_length, sampling_rate)

    else:
        raise ValueError(f"Unknown seed type: {seed_type}")

    return seed


# ---------------------------------------------------------------------------
# Music Generation Engine
# ---------------------------------------------------------------------------

def generate_music(
    model,
    seed,
    total_steps=300,
    sequence_length=50,
    mode="sample",
    top_k=3,
    temperature=0.3,
    candidate_pool=5,
    sustain_prob=0.85,
    max_sustain_sec=1.5,
    repetition_penalty=1.5,
    sampling_rate=10
):
    """
    Autoregressive music generation.

    In 'sample' mode (default):
      - Mild random picking: only samples from the top `candidate_pool` strongest notes.
      - Mild temperature scaling (default 0.3) for high adherence to model predictions.
      - Models note sustain inertia (holding ringing piano notes for natural durations).
      - Applies mild repetition penalty to released notes to encourage chord transitions.

    In 'top_k' mode:
      - Deterministically activates the top K predicted notes at every time step.
    """
    generated_sequence = list(seed)
    steps_to_generate = max(0, total_steps - len(seed))
    max_sustain_steps = int(max_sustain_sec * sampling_rate)
    active_streak = np.zeros(128, dtype=int)

    # Initialize active streaks from seed
    if len(seed) > 0:
        for p in range(128):
            streak = 0
            for step in reversed(seed):
                if step[p] > 0.5:
                    streak += 1
                else:
                    break
            active_streak[p] = streak

    print(
        f"Generating {steps_to_generate} new steps "
        f"(mode='{mode}', top_k={top_k}, temp={temperature}, cand_pool={candidate_pool})..."
    )

    for step_idx in range(steps_to_generate):
        window = np.array(generated_sequence[-sequence_length:])
        output = model.forward(window)
        pred = output[-1].copy()

        next_step = np.zeros(128, dtype=float)

        if mode == "sample":
            # 1. Standardize raw activations to z-scores
            std = np.std(pred)
            z = (pred - np.mean(pred)) / (std if std > 1e-6 else 1.0)

            # 2. Sustain inertia: keep currently held notes active with sustain probability
            for p in range(128):
                if active_streak[p] > 0:
                    if active_streak[p] < max_sustain_steps and np.random.rand() < sustain_prob:
                        next_step[p] = 1.0
                    else:
                        # Released: apply repetition penalty so it doesn't immediately re-trigger
                        z[p] -= repetition_penalty

            # 3. Sample new notes up to desired polyphony (top_k) from top candidate pool
            currently_active = int(np.sum(next_step))
            needed = max(0, top_k - currently_active)

            if needed > 0:
                available_pitches = [p for p in range(128) if next_step[p] == 0]
                avail_z = np.array([z[p] for p in available_pitches])

                # Narrow pool: restrict strictly to the top `candidate_pool` available notes
                pool_size = min(candidate_pool, len(available_pitches))
                top_cand_indices = np.argsort(avail_z)[-pool_size:]

                pool_pitches = [available_pitches[i] for i in top_cand_indices]
                pool_z = avail_z[top_cand_indices] / max(temperature, 0.05)
                pool_z -= np.max(pool_z)
                pool_probs = np.exp(pool_z) / np.sum(np.exp(pool_z))

                chosen = np.random.choice(
                    pool_pitches,
                    size=min(needed, len(pool_pitches)),
                    replace=False,
                    p=pool_probs
                )
                for c in chosen:
                    next_step[c] = 1.0

        else:
            # Deterministic Top-K mode
            if top_k > 0:
                top_indices = np.argsort(pred)[-top_k:]
                for idx in top_indices:
                    next_step[idx] = 1.0

        # Update active streaks
        for p in range(128):
            if next_step[p] > 0.5:
                active_streak[p] += 1
            else:
                active_streak[p] = 0

        generated_sequence.append(next_step)

        # Progress reporting
        if (step_idx + 1) % 50 == 0 or (step_idx + 1) == steps_to_generate:
            percent = int((step_idx + 1) / steps_to_generate * 100)
            print(f"  Progress: {step_idx + 1}/{steps_to_generate} steps ({percent}%)")

    return np.array(generated_sequence[:total_steps])


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate music MIDI files using trained NumPy Attention model weights."
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="music_model_weights.npz",
        help="Path to trained model weights (.npz). Default: music_model_weights.npz"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="generated_music.mid",
        help="Path for generated output MIDI file. Default: generated_music.mid"
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=30.0,
        help="Duration of the generated piece in seconds. Default: 30.0"
    )
    parser.add_argument(
        "--sampling_rate",
        type=int,
        default=10,
        help="Sampling rate in frames/second (matching model training fs=10). Default: 10"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["sample", "top_k"],
        default="sample",
        help="Generation mode: 'sample' (mild probabilistic) or 'top_k' (deterministic). Default: sample"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=3,
        help="Target number of concurrent active notes (polyphony). Default: 3"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="Sampling temperature (lower = milder/more focused). Default: 0.3"
    )
    parser.add_argument(
        "--candidate_pool",
        type=int,
        default=5,
        help="Number of top model-predicted notes to sample from (mild candidate pool). Default: 5"
    )
    parser.add_argument(
        "--sustain_prob",
        type=float,
        default=0.85,
        help="Probability of an active note continuing into the next frame (sustain inertia). Default: 0.85"
    )
    parser.add_argument(
        "--max_sustain",
        type=float,
        default=1.5,
        help="Maximum duration in seconds a note can be held before being released. Default: 1.5"
    )
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=1.5,
        help="Penalty applied to recently released notes to avoid drone repetition. Default: 1.5"
    )
    parser.add_argument(
        "--seed_type",
        type=str,
        choices=["chord", "midi", "silence"],
        default="chord",
        help="Type of seed sequence to prime the model. Default: chord"
    )
    parser.add_argument(
        "--seed_midi",
        type=str,
        default=None,
        help="Specific MIDI file path when using --seed_type midi. Optional."
    )
    parser.add_argument(
        "--velocity",
        type=int,
        default=100,
        help="MIDI velocity (volume 1-127) for generated notes. Default: 100"
    )

    args = parser.parse_args()

    print("=" * 60)
    print("      NumPy Attention Music Generator - Generation Script    ")
    print("=" * 60)
    print(f"Weights file   : {args.weights}")
    print(f"Output path    : {args.output}")
    print(f"Duration       : {args.duration}s ({int(args.duration * args.sampling_rate)} time steps)")
    print(f"Sampling rate  : {args.sampling_rate} steps/sec")
    print(f"Mode           : {args.mode}")
    print(f"Top-K / Voices : {args.top_k}")
    if args.mode == "sample":
        print(f"Temperature    : {args.temperature} (mild)")
        print(f"Candidate pool : top {args.candidate_pool} pitches")
        print(f"Sustain prob   : {args.sustain_prob}")
        print(f"Max sustain    : {args.max_sustain}s")
        print(f"Rep. penalty   : {args.repetition_penalty}")
    print(f"Seed type      : {args.seed_type}")
    print("=" * 60)

    # 1. Initialize and load model
    model = MusicGeneratorModel()
    model.load_weights(args.weights)

    # 2. Create seed
    seq_len = 50
    seed = create_seed(
        seed_type=args.seed_type,
        sequence_length=seq_len,
        sampling_rate=args.sampling_rate,
        seed_midi_path=args.seed_midi
    )

    # 3. Generate music
    total_steps = int(args.duration * args.sampling_rate)
    full_piano_roll = generate_music(
        model=model,
        seed=seed,
        total_steps=total_steps,
        sequence_length=seq_len,
        mode=args.mode,
        top_k=args.top_k,
        temperature=args.temperature,
        candidate_pool=args.candidate_pool,
        sustain_prob=args.sustain_prob,
        max_sustain_sec=args.max_sustain,
        repetition_penalty=args.repetition_penalty,
        sampling_rate=args.sampling_rate
    )

    # 4. Convert piano roll to sustained notes
    notes = piano_roll_to_notes(
        piano_roll=full_piano_roll,
        sampling_rate=args.sampling_rate,
        velocity=args.velocity
    )

    # 5. Export to MIDI
    saved_path = save_notes_to_midi(notes, args.output, velocity=args.velocity)
    print(f"\nDone! Successfully generated '{saved_path}' ({len(notes)} notes).")


if __name__ == "__main__":
    main()
