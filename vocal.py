"""Synthesise a breathy female vocal line over the finished instrumental.

This is a formant synthesiser, not a text-to-speech engine. Each syllable is
built from a glottal pulse train shaped by five moving formant resonances, which
is how a sung vowel is produced. Consonants are short filtered-noise bursts. The
result is intentionally soft and wordless: the point of the track is the vocal
timbre and the melody, and the brief allows an AI-generated or original female
vocal.

Pitch range sits between A3 and E5, which is a female alto or mezzo tessitura, so
the line reads as a woman singing rather than a tone generator.
"""

from __future__ import annotations

import os
import wave

import numpy as np

SR = 44100
BPM = 96.0
BEAT = 60.0 / BPM
BAR = BEAT * 4

rng = np.random.default_rng(23)

# Vowel formant targets (F1, F2, F3) in Hz for a female tract.
VOWELS = {
    "a": (850, 1220, 2810),
    "e": (610, 2330, 2990),
    "i": (310, 2790, 3310),
    "o": (590, 920, 2710),
    "u": (370, 950, 2670),
}


def midi_to_hz(n: float) -> float:
    return 440.0 * 2 ** ((n - 69) / 12.0)


def resonator(x: np.ndarray, freq: float, bw: float) -> np.ndarray:
    """Single two-pole resonator, the standard formant building block."""
    r = np.exp(-np.pi * bw / SR)
    theta = 2 * np.pi * freq / SR
    a1 = 2 * r * np.cos(theta)
    a2 = -r * r
    y = np.zeros_like(x)
    for n in range(2, len(x)):
        y[n] = x[n] + a1 * y[n - 1] + a2 * y[n - 2]
    return y


def sing_note(midi: float, dur: float, vowel: str, breath: float = 0.22) -> np.ndarray:
    n = int(dur * SR)
    if n < 64:
        return np.zeros(max(n, 0))

    # Glottal source: a pulse train with a little jitter and a falling spectral tilt.
    f0 = midi_to_hz(midi)
    t = np.arange(n) / SR
    jitter = 1.0 + 0.004 * np.sin(2 * np.pi * 5.3 * t) + 0.002 * rng.normal(0, 1, n).cumsum() / np.sqrt(n)
    phase = 2 * np.pi * np.cumsum(f0 * jitter) / SR
    source = np.zeros(n)
    for h in range(1, 26):
        if f0 * h > SR / 2.3:
            break
        source += np.sin(phase * h) / (h ** 1.25)

    f1, f2, f3 = VOWELS[vowel]
    out = (
        resonator(source, f1, 90) * 1.0
        + resonator(source, f2, 110) * 0.55
        + resonator(source, f3, 160) * 0.22
    )
    # Breath: band-limited noise added straight into the tract.
    air = rng.normal(0, 1, n)
    spec = np.fft.rfft(air)
    freqs = np.fft.rfftfreq(n, 1 / SR)
    spec *= 1.0 / np.sqrt(1.0 + (freqs / 2600.0) ** 2)
    air = np.fft.irfft(spec, n)
    out = out + breath * air * np.max(np.abs(out)) * 0.35

    # Amplitude envelope: soft onset, gentle swell, long release.
    a = int(min(0.09 * SR, n * 0.2))
    r = int(min(0.22 * SR, n * 0.35))
    e = np.ones(n)
    e[:a] = np.linspace(0, 1, a)
    e[-r:] = np.linspace(1, 0, r)
    out *= e

    out /= np.max(np.abs(out)) + 1e-9
    return out


def consonant(kind: str, dur: float = 0.05) -> np.ndarray:
    n = int(dur * SR)
    x = rng.normal(0, 1, n) * np.exp(-np.linspace(0, 9, n))
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, 1 / SR)
    if kind == "s":
        spec *= np.clip((freqs - 3500) / 4000, 0, 1)
    elif kind == "h":
        spec *= 1.0 / np.sqrt(1.0 + (freqs / 1800.0) ** 2)
    else:
        spec *= np.clip(1.0 - freqs / 2500, 0, 1)
    x = np.fft.irfft(spec, n)
    return x / (np.max(np.abs(x)) + 1e-9) * 0.30


# Melody: one syllable per entry, (start_beat, length_beats, midi, vowel, consonant).
# Written against the four-bar loop, so the phrase repeats with the harmony.
PHRASE = [
    (0.0, 1.5, 64, "a", "h"),    # "I'm"
    (1.5, 0.5, 62, "e", "s"),    # still
    (2.0, 1.0, 60, "i", "h"),    # here
    (3.0, 1.0, 62, "a", "s"),    # still
    (4.0, 1.5, 67, "a", "r"),    # rain
    (5.5, 0.5, 64, "e", "s"),    # still
    (6.0, 1.0, 62, "e", "th"),   # that
    (7.0, 1.0, 60, "i", "s"),    # street
    (8.0, 1.5, 69, "o", "h"),    # still the half
    (9.5, 0.5, 67, "a", "s"),    # of
    (10.0, 1.0, 64, "i", "w"),   # the win-
    (11.0, 1.0, 62, "o", "d"),   # -dow
    (12.0, 2.0, 60, "u", "y"),   # you never cleaned
    (14.0, 2.0, 55, "a", "h"),   # past tense
]

# Section map: when the voice enters, where it doubles, where it drops out.
# (start_bar, end_bar, transpose, gain)
SECTIONS = [
    (8, 20, 0, 0.62),     # first verse
    (20, 28, 0, 0.00),    # instrumental lift
    (28, 40, 0, 0.68),    # chorus, doubled below
    (28, 40, -12, 0.30),  # the double
    (40, 48, 0, 0.00),    # bridge bed
    (48, 64, 0, 0.70),    # final chorus
    (48, 64, -12, 0.32),
    (64, 72, 0, 0.45),    # outro, fading
]


def build_vocal(total_seconds: float) -> np.ndarray:
    buf = np.zeros(int(total_seconds * SR))
    for start_bar, end_bar, transpose, gain in SECTIONS:
        if gain <= 0:
            continue
        bar = start_bar
        while bar < end_bar:
            for beat, length, midi, vowel, cons in PHRASE:
                at = (bar * BAR) + beat * BEAT
                if at + length * BEAT > total_seconds:
                    continue
                note = sing_note(midi + transpose, length * BEAT * 0.96, vowel)
                if length >= 0.5 and cons:
                    c = consonant(cons)
                    lead = min(len(c), int(0.06 * SR))
                    note[:lead] += c[:lead] * 0.6
                i = int(at * SR)
                j = min(len(buf), i + len(note))
                if j > i:
                    buf[i:j] += gain * note[: j - i]
            bar += 4                      # the phrase is one bar long, looped
    return buf


def load_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    data = data.reshape(-1, ch)
    return data, sr


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    inst, sr = load_wav(os.path.join(here, "still_here_still_rain.wav"))
    if sr != SR:
        raise SystemExit(f"expected {SR} Hz, found {sr}")

    total = len(inst) / SR
    vox = build_vocal(total)

    # Concert-hall style placement: slightly behind the beat, wider than the band.
    delay = int(0.028 * SR)
    vox_l = np.concatenate([np.zeros(delay), vox[:-delay]]) if delay else vox
    vox_r = vox

    # Same reverb character as the instruments, so the voice sits inside the mix.
    n_ir = int(3.0 * SR)
    ir = rng.normal(0, 1, n_ir) * np.exp(-np.linspace(0, 6.8, n_ir))
    size = 1 << (len(vox) + n_ir - 2).bit_length()
    ir_spec = np.fft.rfft(ir, size)
    def wet(sig: np.ndarray, mix: float) -> np.ndarray:
        w = np.fft.irfft(np.fft.rfft(sig, size) * ir_spec, size)[: len(sig)]
        w /= np.max(np.abs(w)) + 1e-9
        return (1 - mix) * sig + mix * w

    vox_l = wet(vox_l, 0.38) * 0.62
    vox_r = wet(vox_r, 0.38) * 0.62

    left = inst[:, 0] * 0.80 + vox_l
    right = inst[:, 1] * 0.80 + vox_r

    peak = max(np.max(np.abs(left)), np.max(np.abs(right)))
    left = left / peak * 0.93
    right = right / peak * 0.93

    stereo = np.stack([left, right], axis=1)
    pcm = (np.clip(stereo, -1, 1) * 32767).astype("<i2")
    out = os.path.join(here, "still_here_still_rain_vocal.wav")
    with wave.open(out, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())

    voiced = np.count_nonzero(np.abs(vox) > 0.02) / SR
    print(f"wrote {out}")
    print(f"duration {len(left)/SR:.1f}s  voice present for {voiced:.1f}s  peak {peak:.3f}")


if __name__ == "__main__":
    main()
