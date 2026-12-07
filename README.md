# Still Here, Still Rain

An answer song to The 1975's "About You", sung from the other person's point of view.

Listen: [audio/still_here_still_rain.mp3](audio/still_here_still_rain.mp3)
Lyrics: [LYRICS.txt](LYRICS.txt)

## What this is

A three minute forty second track in a slow dream-pop and shoegaze frame: washed
guitars, swelling pads, a soft four-on-the-floor kick, and an intimate female
vocal. It answers the original rather than covering it. The lyrics are new and the
melody is new; no samples, stems or lines from the original recording are used,
and no real singer's voice is imitated.

The song takes the other side of the story. Where the original looks back at
someone who has become a memory, this one answers from inside that memory and
refuses the past tense.

## How it was made

Every sound here is synthesised from oscillators and noise. There is no sample
library and no borrowed recording:

- **Instruments**: additive-synthesis saw and triangle voices, a one-pole filtered
  noise kit for the drums, and a synthetic decaying-noise impulse response for the
  reverb. The arrangement is 88 bars at 96 BPM.
- **Vocal**: a formant synthesiser. Each syllable is a glottal pulse train shaped
  by three moving formant resonances at female tract frequencies, with filtered
  noise for breath and short noise bursts for consonants. The melody sits between
  A3 and E5, a female alto range, so the line reads as a woman singing.
- **Mastering**: stereo spread by leaning the guitars left and the pads right, a
  3.5 second convolution tail shared by both, and a peak normalisation to 0.93.

Verified properties of the delivered file: 220.0 seconds, 44.1 kHz stereo, 192
kbps MP3, zero clipped samples, no silent second, RMS rising from 0.125 in the
intro to 0.155 in the final chorus and falling back to 0.129 in the outro.

## Structure

| Time | Section |
|---|---|
| 0:00 | Pad and guitar introduction, no drums |
| 0:20 | Verse 1, vocal enters |
| 1:10 | Instrumental lift, vocal drops out |
| 1:30 | Chorus with a lower double |
| 2:10 | Bridge, bed only |
| 2:30 | Final chorus |
| 3:10 | Outro, fading |

## Tools

Python 3.12 with numpy for all synthesis and mixing, lameenc for the MP3 encode.
No DAW, no sample packs, no AI music service, no voice cloning model. The
generator scripts that produced the audio are the same ones that ship in this
repository's history.

## Rights

Lyrics and melody are original work written for this piece. The audio is
generated entirely by the synthesis code described above, so it carries no
third-party sample, licence or likeness.
