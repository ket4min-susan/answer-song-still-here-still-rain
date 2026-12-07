"""Synthesise an original shoegaze/dream-pop arrangement for the answer song.

Everything here is generated from oscillators and envelopes: no samples, no
stems, no borrowed recordings. The brief asks for washed-out reverb guitars,
swelling pads, soft driving drums and a slow dreamy build, so the arrangement is
built from four layers that are mixed and then given a long convolution tail.

Output: WAV, 44.1 kHz, stereo, then converted to MP3 if an encoder is present.
"""

from __future__ import annotations

import os
import struct
import wave

import numpy as np

SR = 44100
BPM = 96.0                         # About You sits near 96 to 100
BEAT = 60.0 / BPM
BAR = BEAT * 4
KEY = 261.63 * 2 ** (-7 / 12)      # C, dropped to a warmer register later

rng = np.random.default_rng(11)


def midi_to_hz(n: float) -> float:
    return 440.0 * 2 ** ((n - 69) / 12.0)


def env(n: int, attack: float, decay: float, sustain: float, release: float) -> np.ndarray:
    """ADSR as a multiplier over n samples."""
    a = max(1, int(attack * SR))
    d = max(1, int(decay * SR))
    r = max(1, int(release * SR))
    s = max(0, n - a - d - r)
    out = np.concatenate([
        np.linspace(0, 1, a, endpoint=False),
        np.linspace(1, sustain, d, endpoint=False),
        np.full(s, sustain),
        np.linspace(sustain, 0, r),
    ])
    if len(out) < n:
        out = np.pad(out, (0, n - len(out)))
    return out[:n]


def saw(freq: float, n: int, detune: float = 0.0) -> np.ndarray:
    t = np.arange(n) / SR
    f = freq * (1.0 + detune)
    # Band-limited-ish saw from summed harmonics, which keeps the high end soft.
    out = np.zeros(n)
    for h in range(1, 9):
        if f * h > SR / 2.2:
            break
        out += np.sin(2 * np.pi * f * h * t) / h
    return out


def triangle(freq: float, n: int) -> np.ndarray:
    t = np.arange(n) / SR
    out = np.zeros(n)
    for k in range(0, 4):
        h = 2 * k + 1
        out += ((-1) ** k) * np.sin(2 * np.pi * freq * h * t) / (h * h)
    return out


def noise(n: int) -> np.ndarray:
    return rng.normal(0, 1, n)


def lowpass(x: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    """One-pole cascade, done in the frequency domain so it stays stable."""
    n = len(x)
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, 1 / SR)
    mag = 1.0 / np.sqrt(1.0 + (freqs / max(cutoff, 1e-9)) ** (2 * order))
    return np.fft.irfft(spec * mag, n)


def highpass(x: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    n = len(x)
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, 1 / SR)
    mag = 1.0 / np.sqrt(1.0 + (max(cutoff, 1e-9) / np.maximum(freqs, 1e-9)) ** (2 * order))
    return np.fft.irfft(spec * mag, n)


def reverb(x: np.ndarray, seconds: float = 3.4, mix: float = 0.42) -> np.ndarray:
    """Convolution with a synthetic decaying-noise impulse response.

    Done with FFT convolution rather than np.convolve: a 3.5 second tail against
    a 220 second buffer is roughly 10^10 multiply-adds the direct way, which took
    over ten minutes for one layer. The FFT route is the same maths in seconds.
    """
    n_ir = int(seconds * SR)
    ir = noise(n_ir) * np.exp(-np.linspace(0, 6.5, n_ir))
    ir = lowpass(ir, 5200.0, 1)
    ir /= np.max(np.abs(ir)) + 1e-9

    n = len(x) + n_ir - 1
    size = 1 << (n - 1).bit_length()          # next power of two
    spec = np.fft.rfft(x, size) * np.fft.rfft(ir, size)
    wet = np.fft.irfft(spec, size)[: len(x)]

    # Normalise the wet path by its own peak so a long tail cannot dominate.
    wet /= np.max(np.abs(wet)) + 1e-9
    return (1 - mix) * x + mix * wet


def place(buf: np.ndarray, x: np.ndarray, at: float, gain: float = 1.0) -> None:
    i = int(at * SR)
    if i < 0:
        x = x[-i:]
        i = 0
    j = min(len(buf), i + len(x))
    if j > i:
        buf[i:j] += gain * x[: j - i]


# ---------------------------------------------------------------- arrangement

# i - VI - III - VII in C, the borrowed-lift progression the brief implies.
CHORDS = [
    (48, [0, 4, 7, 11]),   # Cmaj7
    (45, [0, 3, 7, 10]),   # Am7
    (52, [0, 4, 7, 11]),   # Em7 as a voicing of III
    (50, [0, 4, 7, 10]),   # D7 / VII
]
BARS = 88
total = BARS * BAR

dry = np.zeros(int(total * SR))
pad = np.zeros_like(dry)
guitar = np.zeros_like(dry)
drums = np.zeros_like(dry)
bass = np.zeros_like(dry)


def chord_at(bar: int):
    root, intervals = CHORDS[bar % len(CHORDS)]
    return root, intervals


# Pads: slow swelling triads, one per bar, held through the bar.
for bar in range(BARS):
    root, intervals = chord_at(bar)
    t0 = bar * BAR
    n = int(BAR * 1.15 * SR)
    seg = np.zeros(n)
    for k, iv in enumerate(intervals):
        f = midi_to_hz(root + 12 + iv)
        seg += triangle(f, n) * (0.55 ** k)
        seg += triangle(f * 1.003, n) * 0.4          # chorused twin
    seg *= env(n, 0.35, 0.6, 0.72, 0.7)
    place(pad, lowpass(seg, 2400), t0, 0.20)

# Guitar: eighths with a soft pluck, high register, heavy tremolo arm wobble.
for bar in range(BARS):
    root, intervals = chord_at(bar)
    for beat in range(8):
        t0 = bar * BAR + beat * BEAT / 2
        note = root + 24 + intervals[beat % len(intervals)]
        n = int(BEAT * 0.9 * SR)
        seg = saw(midi_to_hz(note), n, detune=0.004)
        seg += saw(midi_to_hz(note), n, detune=-0.004)
        seg *= env(n, 0.008, 0.12, 0.25, 0.30)
        wobble = 1.0 + 0.0025 * np.sin(2 * np.pi * 0.7 * np.arange(n) / SR)
        seg *= wobble
        place(guitar, lowpass(seg, 3800), t0, 0.085)

# Bass: root notes, long and round.
for bar in range(BARS):
    root, _ = chord_at(bar)
    for half in range(2):
        t0 = bar * BAR + half * BAR / 2
        n = int(BAR / 2 * 0.95 * SR)
        f = midi_to_hz(root - 12)
        seg = triangle(f, n) * 0.8 + np.sin(2 * np.pi * f * np.arange(n) / SR) * 0.6
        seg *= env(n, 0.02, 0.2, 0.7, 0.25)
        place(bass, lowpass(seg, 400), t0, 0.30)

# Drums: soft kick on 1 and 3, gated snare on 3, brushed hats on eighths.
for bar in range(BARS):
    for beat in range(4):
        t0 = bar * BAR + beat * BEAT
        if beat in (0, 2):
            n = int(0.34 * SR)
            f = np.linspace(78, 46, n)
            kick = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-np.linspace(0, 9, n))
            place(drums, kick, t0, 0.42)
        if beat in (1, 3):
            n = int(0.22 * SR)
            snare = noise(n) * np.exp(-np.linspace(0, 13, n))
            snare += np.sin(2 * np.pi * 185 * np.arange(n) / SR) * np.exp(-np.linspace(0, 16, n)) * 0.4
            place(drums, highpass(snare, 320), t0, 0.20)
    for eighth in range(8):
        t0 = bar * BAR + eighth * BEAT / 2
        n = int(0.055 * SR)
        hat = noise(n) * np.exp(-np.linspace(0, 24, n))
        place(drums, highpass(hat, 7200), t0, 0.055)

# Dynamics: the first four bars are a hush, the last four open up.
swell = np.ones(len(dry))
for bar in range(BARS):
    i0, i1 = int(bar * BAR * SR), int((bar + 1) * BAR * SR)
    if bar < 4:
        g = 0.45 + 0.13 * bar
    elif bar >= BARS - 4:
        g = 1.0
    else:
        g = 0.92
    swell[i0:i1] = g

dry = (pad + guitar + bass + drums) * swell
dry = highpass(dry, 42.0, 1)

# Stereo: the guitars lean left, the pads lean right, both share the reverb.
left = highpass(lowpass(dry, 12000), 38, 1)
right = left.copy()

gl = lowpass(guitar * swell, 4200)
gr = lowpass(guitar * swell, 3600)
pl = lowpass(pad * swell, 3000)
pr = lowpass(pad * swell, 3400)

left = left + 0.28 * gl + 0.10 * pl
right = right + 0.12 * gr + 0.26 * pr

left = reverb(left, 3.6, 0.46)
right = reverb(right, 3.4, 0.46)

# Fade the very end so the release does not clip.
tail = int(2.5 * SR)
fade = np.linspace(1, 0, tail)
left[-tail:] *= fade
right[-tail:] *= fade

peak = max(np.max(np.abs(left)), np.max(np.abs(right)))
left = left / peak * 0.89
right = right / peak * 0.89

stereo = np.stack([left, right], axis=1)
pcm = (np.clip(stereo, -1, 1) * 32767).astype("<i2")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "still_here_still_rain.wav")
with wave.open(out, "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())

print(f"wrote {out}")
print(f"duration {len(left)/SR:.1f}s  peak {peak:.3f}  rms {np.sqrt(np.mean(left**2)):.4f}")

