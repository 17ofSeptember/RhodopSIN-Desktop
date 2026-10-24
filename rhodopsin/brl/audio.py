"""Audio import, preparation and feature extraction.

All audio is decoded with PyAV (WAV, FLAC, MP3, M4A/AAC, OGG/Vorbis/Opus), mixed to mono and
resampled to 16 kHz.  Features are computed on a 10 ms hop (100 frames/s):

* waveform peak and RMS level
* short-time energy        RMS in 25 ms Hann windows
* temporal envelope        |Hilbert(x)| low-passed at 30 Hz (4th-order Butterworth, zero-phase)
* onset / offset           first/last frame within ``activity_db`` of the peak short-time energy
* fundamental frequency    normalised autocorrelation, 40 ms window, 60-400 Hz, voicing >= 0.45
* spectrum                 long-term average magnitude spectrum (Welch, 1024-point)
* spectral centroid        per frame and energy-weighted mean
* multi-band envelopes     4th-order Butterworth band-pass per band, |Hilbert|, 30 Hz low-pass
* spectrogram              STFT magnitude (25 ms Hann, 10 ms hop) in dB
* spectral flux, onset strength
* modulation spectrum      amplitude spectrum of the mean-removed temporal envelope

Everything is deterministic for a given input and parameter set.
"""

from __future__ import annotations

import io
from dataclasses import asdict, dataclass, field
from pathlib import Path

import av
import numpy as np
from scipy import signal as sps

SR = 16000
HOP_S = 0.010
WIN_S = 0.025
AUDIO_EXT = (".wav", ".flac", ".mp3", ".m4a", ".ogg")


# --------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------

def load_audio(src: str | Path | bytes, sr: int = SR) -> np.ndarray:
    """Decode any supported file (path or bytes) to mono float32 at ``sr``."""
    f = io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else str(src)
    out = []
    with av.open(f) as c:
        if not c.streams.audio:
            raise ValueError("No audio stream found")
        res = av.AudioResampler(format="flt", layout="mono", rate=sr)
        for frame in c.decode(audio=0):
            for r in res.resample(frame):
                out.append(r.to_ndarray().reshape(-1))
        for r in res.resample(None):
            out.append(r.to_ndarray().reshape(-1))
    if not out:
        raise ValueError("Audio stream contains no samples")
    return np.concatenate(out).astype(np.float32)


# --------------------------------------------------------------------------
# Preparation
# --------------------------------------------------------------------------

@dataclass
class PreprocessSettings:
    trim_silence: bool = True
    silence_db: float = -40.0       # frames below peak + silence_db count as silence
    pad_s: float = 0.05             # padding kept around the detected activity
    normalize: str = "peak"         # peak | rms | none
    target_peak: float = 0.9
    target_rms_db: float = -20.0
    noise_reduction: bool = False
    nr_strength: float = 1.0        # spectral-gating over-subtraction factor


def _frame_rms(x: np.ndarray, sr: int, win_s: float = WIN_S, hop_s: float = HOP_S) -> tuple[np.ndarray, np.ndarray]:
    win, hop = int(round(win_s * sr)), int(round(hop_s * sr))
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    w = np.hanning(win).astype(np.float32)
    fr = x[idx] * w
    rms = np.sqrt(np.mean(fr ** 2, axis=1) / np.mean(w ** 2))
    times = (np.arange(n) * hop + win / 2) / sr
    return rms, times


def detect_activity(x: np.ndarray, sr: int, threshold_db: float = -40.0) -> tuple[float, float]:
    """Onset and offset (s) of the region within ``threshold_db`` of the peak short-time RMS."""
    rms, t = _frame_rms(x, sr)
    db = 20 * np.log10(rms + 1e-12)
    act = np.nonzero(db >= db.max() + threshold_db)[0]
    if act.size == 0:
        return 0.0, len(x) / sr
    return float(max(0.0, t[act[0]] - WIN_S / 2)), float(min(len(x) / sr, t[act[-1]] + WIN_S / 2))


def spectral_gate(x: np.ndarray, sr: int, strength: float = 1.0) -> np.ndarray:
    """Stationary-noise reduction: subtract the median magnitude of the quietest 10% of STFT frames."""
    nper = 512
    f, t, Z = sps.stft(x, sr, nperseg=nper, noverlap=nper * 3 // 4)
    mag = np.abs(Z)
    energy = mag.sum(axis=0)
    quiet = energy <= np.percentile(energy, 10)
    noise = np.median(mag[:, quiet], axis=1, keepdims=True) if quiet.any() else np.zeros((mag.shape[0], 1))
    gain = np.clip(1.0 - strength * noise / np.maximum(mag, 1e-12), 0.05, 1.0)
    _, y = sps.istft(Z * gain, sr, nperseg=nper, noverlap=nper * 3 // 4)
    return y[: len(x)].astype(np.float32)


def preprocess(x: np.ndarray, sr: int, st: PreprocessSettings) -> tuple[np.ndarray, dict]:
    info: dict = {"input_duration_s": len(x) / sr}
    y = x.astype(np.float32)
    if st.noise_reduction:
        y = spectral_gate(y, sr, st.nr_strength)
        info["noise_reduction"] = f"spectral gate x{st.nr_strength:g}"
    if st.trim_silence:
        on, off = detect_activity(y, sr, st.silence_db)
        a = int(max(0, (on - st.pad_s) * sr))
        b = int(min(len(y), (off + st.pad_s) * sr))
        y = y[a:b]
        info.update(trim_start_s=a / sr, trim_end_s=b / sr)
    gain = 1.0
    if st.normalize == "peak" and np.max(np.abs(y)) > 0:
        gain = st.target_peak / float(np.max(np.abs(y)))
    elif st.normalize == "rms":
        rms = float(np.sqrt(np.mean(y ** 2)))
        if rms > 0:
            gain = 10 ** (st.target_rms_db / 20) / rms
    y = (y * gain).astype(np.float32)
    info.update(normalize=st.normalize, gain=gain, output_duration_s=len(y) / sr)
    return y, info


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------

def default_band_edges(n_bands: int = 4, low: float = 100.0, high: float = 7000.0) -> list[float]:
    return [float(v) for v in np.geomspace(low, high, n_bands + 1)]


def _lowpass(x: np.ndarray, fs: float, fc: float) -> np.ndarray:
    if fc >= fs / 2 or len(x) < 16:
        return x
    sos = sps.butter(4, fc / (fs / 2), btype="low", output="sos")
    return sps.sosfiltfilt(sos, x)


def _envelope_100hz(x: np.ndarray, sr: int, n_frames: int) -> np.ndarray:
    env = np.abs(sps.hilbert(x.astype(np.float64)))
    env = _lowpass(env, sr, 30.0)
    hop = int(round(HOP_S * sr))
    idx = np.clip((np.arange(n_frames) * hop + int(WIN_S * sr / 2)), 0, len(env) - 1)
    return np.maximum(env[idx], 0.0)


def _f0_track(x: np.ndarray, sr: int, n_frames: int, rms_db: np.ndarray, fmin=60.0, fmax=400.0) -> np.ndarray:
    win = int(0.040 * sr)
    hop = int(round(HOP_S * sr))
    lo, hi = int(sr / fmax), int(sr / fmin)
    f0 = np.full(n_frames, np.nan)
    xp = np.pad(x, (0, win))
    gate = rms_db.max() - 35.0
    for i in range(n_frames):
        if rms_db[i] < gate:
            continue
        seg = xp[i * hop: i * hop + win].astype(np.float64)
        seg = seg - seg.mean()
        if not np.any(seg):
            continue
        ac = np.correlate(seg, seg, mode="full")[win - 1:]
        if ac[0] <= 0 or hi >= len(ac):
            continue
        ac = ac / ac[0]
        k = lo + int(np.argmax(ac[lo:hi]))
        if ac[k] >= 0.45:
            # parabolic interpolation of the autocorrelation peak
            a, b, c = ac[k - 1], ac[k], ac[k + 1] if k + 1 < len(ac) else ac[k]
            den = a - 2 * b + c
            p = 0.5 * (a - c) / den if den != 0 else 0.0
            f0[i] = sr / (k + float(np.clip(p, -0.5, 0.5)))
    return f0


@dataclass
class AudioFeatures:
    sr: int
    duration: float
    hop_s: float
    times: np.ndarray
    waveform_peak: float
    rms_db_overall: float
    energy: np.ndarray            # short-time RMS (linear)
    energy_db: np.ndarray
    envelope: np.ndarray          # Hilbert envelope at 100 Hz
    onset_s: float
    offset_s: float
    f0: np.ndarray                # Hz, NaN when unvoiced
    voiced_fraction: float
    f0_median: float
    spectrum_freqs: np.ndarray
    spectrum: np.ndarray          # long-term average magnitude
    centroid: np.ndarray          # Hz per frame (NaN in silence)
    centroid_mean: float
    band_edges: list
    band_env: np.ndarray          # (n_bands, frames)
    spec_freqs: np.ndarray
    spectrogram_db: np.ndarray    # (n_freq, frames)
    flux: np.ndarray
    onset_strength: np.ndarray
    mod_freqs: np.ndarray
    mod_spectrum: np.ndarray
    params: dict = field(default_factory=dict)

    def series(self, name: str) -> np.ndarray:
        """Named per-frame feature series (100 Hz)."""
        if name == "envelope":
            return self.envelope
        if name == "energy":
            return self.energy
        if name == "energy_db":
            return self.energy_db
        if name == "centroid":
            return self.centroid
        if name == "f0":
            return self.f0
        if name == "flux":
            return self.flux
        if name == "onset":
            return self.onset_strength
        if name.startswith("band_"):
            return self.band_env[int(name.split("_")[1])]
        raise KeyError(f"Unknown feature '{name}'")

    def feature_names(self) -> list[str]:
        return ["envelope", "energy", "energy_db", "centroid", "f0", "flux", "onset"] + \
               [f"band_{i}" for i in range(self.band_env.shape[0])]

    def to_npz_bytes(self) -> bytes:
        buf = io.BytesIO()
        d = {k: v for k, v in asdict(self).items() if k != "params"}
        d["band_edges"] = np.array(self.band_edges)
        d["params_json"] = np.array(__import__("json").dumps(self.params))
        np.savez_compressed(buf, **{k: np.asarray(v) for k, v in d.items()})
        return buf.getvalue()

    @classmethod
    def from_npz_bytes(cls, b: bytes) -> "AudioFeatures":
        import json
        z = np.load(io.BytesIO(b), allow_pickle=False)
        kw = {}
        for f in cls.__dataclass_fields__:
            if f == "params":
                kw[f] = json.loads(str(z["params_json"]))
            elif f == "band_edges":
                kw[f] = [float(v) for v in z["band_edges"]]
            elif f in ("sr",):
                kw[f] = int(z[f])
            elif f in ("duration", "hop_s", "waveform_peak", "rms_db_overall", "onset_s", "offset_s",
                       "voiced_fraction", "f0_median", "centroid_mean"):
                kw[f] = float(z[f])
            else:
                kw[f] = z[f]
        return cls(**kw)

    def summary(self) -> dict:
        return {
            "duration_s": round(self.duration, 4), "onset_s": round(self.onset_s, 4), "offset_s": round(self.offset_s, 4),
            "waveform_peak": round(self.waveform_peak, 4), "rms_db": round(self.rms_db_overall, 2),
            "f0_median_hz": None if not np.isfinite(self.f0_median) else round(self.f0_median, 2),
            "voiced_fraction": round(self.voiced_fraction, 3),
            "centroid_mean_hz": None if not np.isfinite(self.centroid_mean) else round(self.centroid_mean, 1),
            "band_edges_hz": [round(b, 1) for b in self.band_edges],
        }


def extract_features(x: np.ndarray, sr: int = SR, band_edges: list | None = None,
                     activity_db: float = -40.0) -> AudioFeatures:
    x = np.asarray(x, dtype=np.float32)
    if len(x) < int(0.05 * sr):
        x = np.pad(x, (0, int(0.05 * sr) - len(x)))
    band_edges = list(band_edges) if band_edges else default_band_edges()
    rms, times = _frame_rms(x, sr)
    n = len(rms)
    energy_db = 20 * np.log10(rms + 1e-9)
    envelope = _envelope_100hz(x, sr, n)
    on, off = detect_activity(x, sr, activity_db)
    f0 = _f0_track(x, sr, n, energy_db)
    voiced = np.isfinite(f0)
    # STFT
    win, hop = int(WIN_S * sr), int(round(HOP_S * sr))
    nfft = 512
    xp = np.pad(x, (0, win))
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    frames = xp[idx] * np.hanning(win)
    S = np.abs(np.fft.rfft(frames, nfft, axis=1)).T          # (freq, frames)
    sf = np.fft.rfftfreq(nfft, 1 / sr)
    power = S ** 2
    tot = power.sum(axis=0)
    centroid = np.where(tot > 0, (sf[:, None] * power).sum(axis=0) / np.maximum(tot, 1e-20), np.nan)
    centroid[energy_db < energy_db.max() - 40] = np.nan
    w_e = rms ** 2
    cm = np.isfinite(centroid)
    centroid_mean = float(np.sum(centroid[cm] * w_e[cm]) / np.sum(w_e[cm])) if cm.any() else float("nan")
    flux = np.concatenate([[0.0], np.sqrt(np.sum(np.diff(S, axis=1).clip(min=0) ** 2, axis=0))])
    onset_strength = _lowpass(flux, 1 / HOP_S, 10.0).clip(min=0)
    # bands
    nyq = sr / 2
    bands = []
    for lo, hi in zip(band_edges[:-1], band_edges[1:]):
        lo_n, hi_n = max(lo / nyq, 1e-4), min(hi / nyq, 0.999)
        sos = sps.butter(4, [lo_n, hi_n], btype="band", output="sos")
        bands.append(_envelope_100hz(sps.sosfiltfilt(sos, x.astype(np.float64)), sr, n))
    band_env = np.array(bands)
    # long-term spectrum and modulation spectrum
    fw, pw = sps.welch(x, sr, nperseg=min(1024, len(x)))
    env_c = envelope - envelope.mean()
    mspec = np.abs(np.fft.rfft(env_c * np.hanning(len(env_c)))) * 2 / max(np.hanning(len(env_c)).sum(), 1e-9)
    mfreq = np.fft.rfftfreq(len(env_c), HOP_S)
    return AudioFeatures(
        sr=sr, duration=len(x) / sr, hop_s=HOP_S, times=times,
        waveform_peak=float(np.max(np.abs(x))), rms_db_overall=float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)),
        energy=rms, energy_db=energy_db, envelope=envelope, onset_s=on, offset_s=off, f0=f0,
        voiced_fraction=float(voiced.mean()), f0_median=float(np.nanmedian(f0)) if voiced.any() else float("nan"),
        spectrum_freqs=fw, spectrum=np.sqrt(pw), centroid=centroid, centroid_mean=centroid_mean,
        band_edges=band_edges, band_env=band_env, spec_freqs=sf, spectrogram_db=20 * np.log10(S + 1e-9),
        flux=flux, onset_strength=onset_strength, mod_freqs=mfreq, mod_spectrum=mspec,
        params={"sr": sr, "hop_s": HOP_S, "win_s": WIN_S, "activity_db": activity_db, "band_edges": band_edges},
    )


# --------------------------------------------------------------------------
# Synthetic speech-like words (for automated testing only)
# --------------------------------------------------------------------------

def synth_word(seed: int, sr: int = SR, syllables: int | None = None, f0: float | None = None,
               duration: float | None = None) -> np.ndarray:
    """A deterministic speech-like utterance: voiced syllables (harmonic source through two formant
    resonators, varying per syllable) separated by short noise bursts.  Not intelligible speech;
    it has speech-like envelope, F0 and spectral structure so the pipeline can be tested."""
    rng = np.random.default_rng(seed)
    syl = syllables or int(rng.integers(1, 4))
    f0 = f0 or float(rng.uniform(100, 220))
    dur = duration or float(0.25 + 0.2 * syl)
    n = int(dur * sr)
    t = np.arange(n) / sr
    out = np.zeros(n)
    bounds = np.linspace(0.05 * dur, 0.95 * dur, syl + 1)
    for k in range(syl):
        a, b = bounds[k], bounds[k + 1]
        m = (t >= a) & (t < b)
        tt = t[m] - a
        L = b - a
        env = np.sin(np.pi * np.clip(tt / L, 0, 1)) ** 1.5
        f0k = f0 * (1 + 0.15 * np.sin(2 * np.pi * tt / L + k))
        phase = 2 * np.pi * np.cumsum(f0k) / sr
        src = sum(np.sin(h * phase) / h for h in range(1, 30))
        y = src.copy()
        for fc in (rng.uniform(300, 900), rng.uniform(900, 2500)):
            bw = 120.0
            r = np.exp(-np.pi * bw / sr)
            th = 2 * np.pi * fc / sr
            y = sps.lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], y)
        out[m] += env * y / (np.max(np.abs(y)) + 1e-9)
        # consonant burst at syllable onset
        bl = int(0.03 * sr)
        i0 = int(a * sr)
        burst = rng.standard_normal(bl) * np.hanning(bl) * 0.3
        hp = sps.butter(2, 2500 / (sr / 2), btype="high", output="sos")
        out[i0:i0 + bl] += sps.sosfilt(hp, burst)[: len(out[i0:i0 + bl])]
    out = out / (np.max(np.abs(out)) + 1e-9) * 0.8
    lead = np.zeros(int(0.15 * sr))
    return np.concatenate([lead, out, lead]).astype(np.float32)


def write_wav(path: str | Path, x: np.ndarray, sr: int = SR) -> Path:
    import wave
    path = Path(path)
    data = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())
    return path
