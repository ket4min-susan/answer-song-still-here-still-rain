import wave, numpy as np, lameenc, os
w = wave.open('still_here_still_rain_vocal.wav','rb')
sr, ch = w.getframerate(), w.getnchannels()
pcm = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2').reshape(-1, ch)
enc = lameenc.Encoder()
enc.set_bit_rate(192)
enc.set_in_sample_rate(sr)
enc.set_channels(ch)
enc.set_quality(2)
data = enc.encode(pcm.tobytes()) + enc.flush()
out = 'still_here_still_rain.mp3'
open(out,'wb').write(data)
print(out, '%.2f MB' % (os.path.getsize(out)/1e6), 'sr', sr, 'ch', ch, 'dur %.1fs' % (len(pcm)/sr))
