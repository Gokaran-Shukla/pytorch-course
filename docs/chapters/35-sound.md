# Chapter 35 — Sound: from waves to words

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Explain sampling and aliasing, and choose window and hop of a spectrogram.
    2. Use `torch.stft` and `torch.istft` correctly.
    3. Build mel filters from scratch.
    4. Train a sound classifier on spectrograms and on raw waves, and compare them honestly.
    5. Train a network to write down a sequence without knowing the timing, with the CTC loss.

**Prerequisites:** [Chapter 6](06-numerics-linalg.md) (FFT), [Chapter 13](13-cnns.md), [Chapter 14](14-rnns.md).

Everything here works with plain PyTorch. `torchaudio` offers the same building blocks ready-made.

---

## 35.1 Sound as numbers

A microphone measures the air pressure, typically 16,000 times a second for speech and 44,100 times for music. One second of speech is therefore a vector with 16,000 entries.

**The sampling theorem.** With a sampling rate $f_s$ only frequencies up to $f_s/2$ can be represented. A higher one doesn't disappear. It appears as a *wrong* lower tone, at $|f-f_s|$. This is **aliasing**. So before you reduce the sampling rate you must filter out what would no longer fit. `x[::2]` is a bug, `torchaudio.functional.resample` is right.

**The spectrogram.** One Fourier transform of the whole recording tells which tones occur, but not when. So cut out short pieces with a smooth window and transform each one: the *short-time Fourier transform*. The window length $N$ decides about the resolution: $f_s/N$ in frequency, $N/f_s$ in time. You can't have both fine at the same time. For speech 25 ms windows every 10 ms are usual.

```python
import torch
SR = 8000
t = torch.arange(SR, dtype=torch.float64) / SR                                                  # one second
low, high = torch.sin(2 * torch.pi * 3000 * t), torch.sin(2 * torch.pi * 5000 * t)
print("5000 Hz, sampled 8000 times a second, is the same as 3000 Hz:", torch.allclose(low, -high, atol=1e-9))

x = torch.sin(2 * torch.pi * 440 * t) + 0.5 * torch.sin(2 * torch.pi * (500 * t + 600 * t ** 2)) + 0.05 * torch.randn(SR)
x = x.float()
n_fft, hop, win = 400, 160, torch.hann_window(400)
S = torch.stft(x, n_fft, hop, window=win, return_complex=True)              # (frequencies, frames)
print("spectrogram:", tuple(S.shape), f" one row = {SR / n_fft:.0f} Hz, one column = {1000 * hop / SR:.0f} ms")
power = S.abs() ** 2
for frame in (10, 25, 40):
    peaks = power[:, frame].clone(); peaks[20:25] = 0                       # hide the steady tone at 440 Hz
    print(f"  t = {frame * hop / SR:.2f} s: second tone at {peaks.argmax() * SR / n_fft:.0f} Hz, expected {500 + 1200 * frame * hop / SR:.0f} Hz")
y = torch.istft(S, n_fft, hop, window=win, length=SR)
print(f"back to sound: largest error {(x - y).abs().max():.1e}")
```

**What you should see.** A tone of 5000 Hz, sampled 8000 times per second, can't be distinguished from one of 3000 Hz. In the spectrogram the second tone climbs exactly along the expected line. And with a Hann window the way back is exact up to rounding, because the overlapping windows can be divided out.

**Three traps**

- `return_complex=True`: the result is complex. For a picture take `abs()`, usually squared.
- `center=True` (the default) pads the signal at both ends. Then frame $k$ is centred at $k\cdot\text{hop}$, and there is one frame more than you might expect.
- Without a window (`window=None`) every tone smears over all the frequencies, because the piece is cut off abruptly.

---

## 35.2 The mel scale

We hear differences between low tones much better than between high ones: 100 and 200 Hz are an octave apart, 3100 and 3200 Hz nearly the same. The **mel scale** imitates this: $m=2595\log_{10}(1+f/700)$. One adds up the energy under triangles that are equally spaced in mel, and takes the logarithm, because we also hear loudness logarithmically. The result, 40 to 128 numbers for each time step, is the *log-mel spectrogram*, the standard input for almost all sound models.

```python
import torch

def mel(f): return 2595 * torch.log10(1 + torch.as_tensor(f, dtype=torch.float) / 700)
def hz(m): return 700 * (10 ** (m / 2595) - 1)

def mel_filters(n_mels, n_fft, sr):
    """Triangles, equally spaced on the mel scale: (n_mels, n_fft // 2 + 1)."""
    edges = hz(torch.linspace(0, mel(sr / 2), n_mels + 2))
    f = torch.linspace(0, sr / 2, n_fft // 2 + 1)
    up = (f - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - f) / (edges[2:] - edges[1:-1])[:, None]
    return torch.minimum(up, down).clamp(min=0)

M = mel_filters(24, 400, 8000)
c = hz(torch.linspace(0, mel(4000), 26))[1:-1]
print("filters:", tuple(M.shape), " centres in Hz:", [round(v) for v in c[[0, 1, 2, 11, 21, 22, 23]].tolist()])
print("1000 Hz =", round(mel(1000).item()), "mel;  from 100 to 200 Hz:", round((mel(200) - mel(100)).item()), "mel, from 3100 to 3200 Hz:", round((mel(3200) - mel(3100)).item()), "mel")
print("each inner frequency lies under two triangles that add up to", M[:, 10:180].sum(0).min().item().__round__(3), "to", M[:, 10:180].sum(0).max().item().__round__(3))
```

**What you should see.** The filters are narrow at the bottom and wide at the top. 100 Hz more is worth 133 mel at the lower end and only 29 mel at 3100 Hz. Between two centres the triangles add up to 1, so no energy is lost or counted twice.

The older **MFCC** features apply a cosine transform to the log-mel values and keep the first 13. They were made for Gaussian models, which need uncorrelated inputs. A convolution prefers the full picture.

---

## 35.3 Recognising sounds

Is a spectrogram a picture? Nearly. A shift in time means the same sound a little later. But a shift in *frequency* changes the sound, and loudness isn't brightness. Two things help:

- **Normalise** each recording, so that loudness doesn't matter (if it carries no information).
- **SpecAugment** (Park et al., 2019): blank out a random band of frequencies and a random stretch of time during training. It's dropout for spectrograms, and it helped speech recognition more than many a new architecture.

```python
import torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(0)
SR, N = 8000, 4000                                                          # half a second
NAMES = ["steady tone", "rising", "falling", "two pulses"]

def mel_filters(n_mels, n_fft, sr):
    mel, hz = (lambda f: 2595 * torch.log10(1 + f / 700)), (lambda m: 700 * (10 ** (m / 2595) - 1))
    e = hz(torch.linspace(0, mel(torch.tensor(sr / 2)), n_mels + 2)); f = torch.linspace(0, sr / 2, n_fft // 2 + 1)
    return torch.minimum((f - e[:-2, None]) / (e[1:-1] - e[:-2])[:, None], (e[2:, None] - f) / (e[2:] - e[1:-1])[:, None]).clamp(min=0)

def sounds(n, noise):
    k = torch.randint(0, 4, (n,)); t = torch.arange(N) / SR
    f0 = 500 + 1500 * torch.rand(n, 1); slope = 2000 * torch.tensor([0., 1, -1, 0])[k][:, None]
    f0 = torch.where(k[:, None] == 2, f0 + 1000, f0)
    x = torch.sin(2 * torch.pi * (f0 * t + slope * t ** 2 / 2) + 6.28 * torch.rand(n, 1))
    start = 0.02 + 0.08 * torch.rand(n, 1)
    gate = ((t > start) & (t < start + 0.35)).float()
    pulses = (((t > start) & (t < start + 0.12)) | ((t > start + 0.23) & (t < start + 0.35))).float()
    x = x * torch.where(k[:, None] == 3, pulses, gate) * (0.4 + 0.6 * torch.rand(n, 1))
    return x + noise * torch.randn(n, N), k

FILT, WIN = mel_filters(40, 256, SR), torch.hann_window(256)
def logmel(x):
    S = torch.stft(x, 256, 80, window=WIN, return_complex=True).abs() ** 2
    z = (FILT @ S).clamp(min=1e-6).log()
    return ((z - z.mean((1, 2), keepdim=True)) / z.std((1, 2), keepdim=True))[:, None]   # loudness doesn't matter

def spec_augment(z, f=6, t=8):
    """Blank one random band of frequencies and one stretch of time for the whole batch."""
    z = z.clone(); a, b = torch.randint(0, z.shape[2] - f, (1,)), torch.randint(0, z.shape[3] - t, (1,))
    z[:, :, a:a + f] = 0; z[..., b:b + t] = 0
    return z

def conv(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
spec_net = nn.Sequential(conv(1, 16), conv(16, 32), conv(32, 32), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 4))
wave_net = nn.Sequential(nn.Conv1d(1, 32, 64, 8), nn.ReLU(), nn.Conv1d(32, 32, 9, 4), nn.ReLU(), nn.Conv1d(32, 32, 9, 4), nn.ReLU(),
                         nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(32, 4))
X, K = sounds(2000, 0.3); XT, KT = sounds(800, 0.3); XN, KN = sounds(800, 0.8)
def train(net, view, augment=lambda z: z, epochs=15):
    opt = torch.optim.AdamW(net.parameters(), 3e-3); Z = view(X)
    for ep in range(epochs):
        net.train()
        for b in torch.randperm(len(Z)).split(64):
            loss = F.cross_entropy(net(augment(Z[b])), K[b]); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return [(net(view(x)).argmax(1) == k).float().mean().item() for x, k in ((XT, KT), (XN, KN))]
raw = lambda x: (x / x.std(1, keepdim=True))[:, None]
print("raw wave, 1D convolutions:     accuracy %.3f, with much more noise %.3f" % tuple(train(wave_net, raw)))
print("log-mel picture, 2D:           accuracy %.3f, with much more noise %.3f" % tuple(train(spec_net, logmel, spec_augment)))
```

**What you should see.** Both ways work well on sounds like those of the training. The network on the raw wave is even a little better here: with simple tones, enough examples and strong filters it learns its own Fourier transform. With much more noise than in the training the order is reversed: the spectrogram holds out clearly better, although it suffers, too. The fixed, sensible front end is a kind of built-in knowledge. Large models on raw waves (wav2vec 2.0) make up for it with thousands of hours of audio.

---

## 35.4 Writing down a sequence: CTC

In speech recognition we know the words of a sentence but not when each sound begins. **Connectionist temporal classification** (Graves et al., 2006) solves this by adding up all possibilities.

The network gives, for each time step, probabilities for all symbols and an additional **blank**. A path such as `aa–b` becomes a text by two rules: *first merge repeated symbols, then remove the blanks*. So `aa–b`, `a–bb` and `–ab–` all mean "ab". The blank between two equal letters is necessary: `l–l` gives "ll", while `ll` gives "l".

The probability of the text is the sum over all paths that lead to it:

$$
p(\mathbf y\mid\mathbf x)=\sum_{\pi\in\mathcal B^{-1}(\mathbf y)}\prod_tp_t(\pi_t\mid\mathbf x).
$$

There are exponentially many, but the forward recursion of hidden Markov models adds them up in $O(T\,|\mathbf y|)$. `F.ctc_loss` does it, with gradients.

```python
import itertools, torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(0)
# 1) what CTC adds up: all the ways to stretch "ab" over 4 frames
logp = torch.randn(4, 3).log_softmax(1)                                     # symbols: 0 = blank, 1 = a, 2 = b
def collapse(path):
    return [s for s, _ in itertools.groupby(path) if s != 0]                # merge repeats, then drop blanks
total = sum(torch.exp(sum(logp[t, s] for t, s in enumerate(p))) for p in itertools.product(range(3), repeat=4) if collapse(p) == [1, 2])
ctc = F.ctc_loss(logp[:, None], torch.tensor([[1, 2]]), torch.tensor([4]), torch.tensor([2]), reduction="sum")
print(f"sum over all paths: {-total.log():.4f}, ctc_loss: {ctc:.4f}")

# 2) read a sequence of tones without knowing where each one begins
SR, TONES = 8000, 600 + 300 * torch.arange(6)
def melody():
    n = int(torch.randint(2, 6, (1,))); seq = torch.randint(0, 6, (n,)); parts = []
    for s in seq:
        d = int(torch.randint(500, 1100, (1,)))
        parts += [torch.sin(2 * torch.pi * TONES[s] * torch.arange(d) / SR), torch.zeros(int(torch.randint(150, 400, (1,))))]
    x = torch.cat(parts); return x + 0.3 * torch.randn(len(x)), seq + 1     # 0 is the blank
WIN = torch.hann_window(256)
def batch(n):
    xs, ys = zip(*[melody() for _ in range(n)])
    lens = torch.tensor([len(x) // 80 + 1 for x in xs])
    x = nn.utils.rnn.pad_sequence(xs, batch_first=True)
    S = (torch.stft(x, 256, 80, window=WIN, return_complex=True).abs() ** 2 + 1e-3).log()
    return (S - S.mean()) / S.std(), lens, ys

class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(129, 64, 5, padding=2), nn.ReLU(), nn.Conv1d(64, 64, 5, padding=2), nn.ReLU(), nn.Conv1d(64, 7, 1))
    def forward(self, S): return self.net(S).permute(2, 0, 1).log_softmax(2)   # (time, batch, symbol): what ctc_loss expects

net = Reader(); opt = torch.optim.AdamW(net.parameters(), 4e-3)
for step in range(801):
    S, lens, ys = batch(32)
    loss = F.ctc_loss(net(S), torch.cat(ys), lens, torch.tensor([len(y) for y in ys]), blank=0, zero_infinity=True)
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    if step % 200 == 0: print(f"step {step:3d}: loss {loss.item():.3f}")

def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]
with torch.no_grad():
    S, lens, ys = batch(300); best = net(S).argmax(2).T
out = [collapse(p[:l].tolist()) for p, l in zip(best, lens)]
err = sum(edit_distance(o, y.tolist()) for o, y in zip(out, ys)) / sum(map(len, ys))
print("played:", ys[0].tolist(), " read:", out[0], " raw frames:", "".join(map(str, best[0][:lens[0]].tolist())))
print(f"symbol error rate {err:.1%}")
```

**What you should see.** For four frames the sum over all paths by brute force equals `ctc_loss`. Then the network learns to write down melodies of two to five tones. Nobody told it where a tone begins. In the raw frames you see the typical picture: repeated symbols, then blanks between them.

**Practical points**

- The shape is `(time, batch, symbols)` and the input must be `log_softmax`. Both are easy to get wrong without an error message.
- The number of frames must be at least the length of the text plus the number of doubled letters. Otherwise no path exists and the loss is infinite: `zero_infinity=True` skips such cases.
- In the first phase the network says "blank" everywhere, and the loss stands still for a while. That's normal.
- *Greedy* decoding takes the best symbol at each step. *Beam search* adds up several paths for the same text and can include a language model.

**What came after.** CTC assumes that the outputs at different times are independent, given the input. Transducers (RNN-T) and encoder–decoder models with attention, such as Whisper, drop this assumption. CTC has remained popular because it's fast and simple.

**The measure** is the *word error rate*: the edit distance between output and truth divided by the number of true words. It can exceed 100 %.

---

## 35.5 Making sound

- **Vocoders.** A mel spectrogram has lost the phase. A network (HiFi-GAN) invents a wave that fits. The classical method of Griffin and Lim finds a phase by iterating between STFT and inverse, and sounds metallic.
- **Speech from text**: text → mel spectrogram → vocoder, or directly to a sequence of codes.
- **Neural codecs** (SoundStream, EnCodec) press sound into some hundred discrete codes per second, with the vector quantisation of [Chapter 18](18-autoencoders-vaes.md). After that, music is a language, and the transformer of [Chapter 16](16-language-models.md) can write it.

A word on responsibility: a few seconds are enough today to imitate a voice. Build such systems only with the consent of the speaker, and mark the results.

---

## 35.6 Exercises with full solutions

**Exercise 35.1 ★ (Choose the window).** You want to separate two tones 15 Hz apart at a sampling rate of 16,000 Hz. How long must the window be at least? What does it cost?

??? success "Solution"

    The resolution is about $f_s/N$, and with a Hann window about twice that, because its main peak is twice as wide. So $N\ge2\cdot16000/15\approx2133$ samples, or 133 ms. Two events less than about 100 ms apart merge. For speech, in which sounds change every 50 ms, that would be too long.

**Exercise 35.2 ★★ (Fast filtering).** Convolve a second of sound with an impulse response of 8000 samples (the echo of a room), directly and with the FFT, and compare results and times.

??? success "Solution"

    ```python
    import time, torch
    torch.manual_seed(0)
    x = torch.randn(16000, dtype=torch.float64)
    h = torch.randn(8000, dtype=torch.float64) * torch.exp(-torch.arange(8000) / 1500)
    def direct(x, h):
        return torch.nn.functional.conv1d(x[None, None], h.flip(0)[None, None], padding=len(h) - 1)[0, 0]
    def fast(x, h):
        n = len(x) + len(h) - 1
        return torch.fft.irfft(torch.fft.rfft(x, n) * torch.fft.rfft(h, n), n)
    t = time.perf_counter(); a = direct(x, h); t1 = time.perf_counter() - t
    t = time.perf_counter(); b = fast(x, h); t2 = time.perf_counter() - t
    print("same result:", torch.allclose(a, b), " FFT faster:", t2 < t1)
    ```

    `conv1d` computes a *correlation*, hence the `flip`. For the FFT both signals must be padded to the full length $n$. Otherwise the end of the echo wraps around to the beginning. The direct way costs $16000\cdot8000=1.3\cdot10^8$ products, the FFT about $10^6$ operations. Adding room echoes in this way is a standard augmentation for speech.

**Exercise 35.3 ★★ (Count the paths).** How many paths of length $T$ give the text "a" under the CTC rules, with the symbols {blank, a}?

??? success "Solution"

    The a's must form one connected block, with blanks before and after. A block is fixed by its start and its end: $\frac{T(T+1)}2$ possibilities. For $T=4$ these are 10 of the $2^4=16$ paths. (Empty: 1; two separate blocks, "aa": 5. Total 16.)

**Exercise 35.4 ★★★ (Causal processing).** A hearing aid may use only the past, with a delay of at most 8 ms. Which parts of this chapter must be changed?

??? success "Solution"

    (1) The STFT: with `center=True` each frame looks half a window into the future. Use `center=False` with short windows (8 ms gives 125 Hz resolution), or a learned filter bank. (2) The convolutions: pad only on the left, `F.pad(x, (k - 1, 0))`. (3) Normalisation: the mean over the whole recording isn't known yet. Use a running mean, or statistics per channel that were fixed in training. (4) `BatchNorm` in evaluation mode is fine, `InstanceNorm` over time isn't. Test it: change the input after time $t$ and check that the output before $t$ stays exactly the same.

---

## 35.7 Projects

!!! example "Project 35.1 — Listening to machines"
    Simulate the sound of a bearing with and without damage (short clicks at a fixed rate in broadband noise). Train an autoencoder on healthy sounds only, and use its error to find the damage. How weak may the clicks be?

!!! example "Project 35.2 — Signals from the lab"
    Many measurements are "sounds": NMR, gravitational waves, neutron noise. Take the public data of a gravitational-wave detector, compute whitened spectrograms, and train a network to recognise simulated mergers. Compare with matched filtering, the best method for known signals.

---

## 35.8 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Speech recognition for languages with few recordings | Self-supervised pre-training across languages, shared phoneme inventories | Interspeech, ICASSP, ACL |
| Models that hear and speak without the detour through text | Codec tokens in language models, streaming in both directions | ICLR, Interspeech |
| Recognising artificial voices | Watermarks in the codec, detectors that survive compression | ICASSP, USENIX Security |

---

## 35.9 Summary

* Sampling limits the frequencies. Filter before you reduce the rate.
* STFT: long windows for pitch, short ones for time. Log-mel is the standard input.
* A fixed front end helps with little data and strange noise. Large models learn their own.
* CTC adds up all alignments: merge repeats, then drop the blanks.
* Word error rate is an edit distance.

**Further reading:** A. Graves et al., "Connectionist Temporal Classification", ICML 2006. D. Park et al., "SpecAugment", Interspeech 2019. A. Baevski et al., "wav2vec 2.0", NeurIPS 2020. A. Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision" (Whisper), ICML 2023.
