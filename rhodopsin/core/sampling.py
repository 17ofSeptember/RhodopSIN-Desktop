"""Temporal sampling validation.

A video is a sequence of samples taken at the output frame rate fs.  A
temporal modulation at frequency f is representable without aliasing only if
f < fs/2 (the Nyquist frequency).  This module predicts aliasing, flags
configurations whose sampled waveform will differ visibly from the intended
continuous waveform, and recommends compatible output settings.

Important: the video frame rate and the physical display refresh rate are
different things.  Encoding a 240 FPS file does not make a 60 Hz display show
240 distinct images per second; the display will drop or merge frames.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from fractions import Fraction

import numpy as np

from .config import ExperimentProfile, Oscillator, target_to_component
from .signals import _harmonic_series, phase_and_frequency

STANDARD_RATES = (24, 25, 30, 48, 50, 60, 72, 90, 100, 120, 144, 165, 180, 240)


def alias_frequency(f: float, fs: float) -> float:
    """Apparent (folded) frequency of a sinusoid at f sampled at fs."""
    r = abs(f) % fs
    return float(min(r, fs - r))


@dataclass
class SamplingMessage:
    severity: str        # info | warning | error
    oscillator: str
    text: str


@dataclass
class OscillatorSampling:
    oscillator: str
    f_min: float
    f_max: float
    nyquist: float
    samples_per_cycle: float
    alias_of_max: float
    representable: bool
    harmonics_retained: int | None
    harmonic_aliases: list = field(default_factory=list)   # [(n, f_harmonic, alias)]


@dataclass
class SamplingReport:
    fps: float
    nyquist: float
    display_hz: float
    effective_presentation_hz: float
    duration: float
    frequency_resolution: float
    oscillators: list = field(default_factory=list)
    messages: list = field(default_factory=list)
    recommendations: list = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return any(m.severity == "error" for m in self.messages)

    def to_dict(self) -> dict:
        return asdict(self)


def analyze(profile: ExperimentProfile, fps: Fraction | float, duration: float,
            source_is_vfr: bool = False, source_fps: float | None = None) -> SamplingReport:
    fs = float(fps)
    nyq = fs / 2.0
    disp = float(profile.timeline.display_refresh_hz or 0) or fs
    eff = min(fs, disp)
    rep = SamplingReport(fps=fs, nyquist=nyq, display_hz=disp, effective_presentation_hz=eff,
                         duration=duration, frequency_resolution=1.0 / duration if duration > 0 else float("inf"))
    msgs = rep.messages
    t = np.linspace(0.0, max(duration, 1e-3), 8001)
    f_maxes: list[float] = []

    for osc in profile.enabled_oscillators():
        try:
            _, finst = phase_and_frequency(osc, t)
        except ValueError as exc:
            msgs.append(SamplingMessage("error", osc.id, str(exc)))
            continue
        af = np.abs(finst)
        fmin, fmax = float(af.min()), float(af.max())
        f_maxes.append(fmax)
        spc = fs / fmax if fmax > 0 else float("inf")
        rep_ok = fmax < nyq
        retained = None
        h_alias: list = []
        if osc.waveform not in ("sine", "data"):
            series = _harmonic_series(osc)
            if osc.bandlimited:
                retained = sum(1 for n, a, _ in series if n * fmax < 0.95 * nyq and abs(a) > 1e-9)
            else:
                for n, a, _ in series[:12]:
                    fh = n * fmax
                    if fh >= nyq and abs(a) > 1e-3:
                        h_alias.append((float(n), fh, alias_frequency(fh, fs)))
        rep.oscillators.append(OscillatorSampling(osc.id, fmin, fmax, nyq, spc, alias_frequency(fmax, fs),
                                                  rep_ok, retained, h_alias))

        if fmax >= nyq:
            if abs(fmax - nyq) < 1e-9:
                msgs.append(SamplingMessage("warning", osc.id,
                    f"{fmax:g} Hz equals the Nyquist frequency at {fs:g} FPS; the sampled amplitude depends "
                    f"entirely on phase (a sine at 0 deg phase samples to all zeros)."))
            elif osc.frequency_mode == "fixed":
                msgs.append(SamplingMessage("error", osc.id,
                    f"{fmax:g} Hz cannot be represented at {fs:g} FPS (Nyquist {nyq:g} Hz). "
                    f"It will alias to {alias_frequency(fmax, fs):g} Hz."))
            else:
                above = t[af >= nyq]
                msgs.append(SamplingMessage("error", osc.id,
                    f"Frequency profile exceeds Nyquist ({nyq:g} Hz) between t={above.min():.3f}s and "
                    f"t={above.max():.3f}s (peak {fmax:g} Hz); that part of the sweep will alias."))
        elif spc < 4.0:
            env = abs(fs - 2 * fmax)
            ratio = fs / fmax
            if abs(ratio - round(ratio)) < 1e-6:
                txt = (f"{fmax:g} Hz is sampled at only {ratio:.0f} frames per cycle; the sampled waveform is a "
                       f"fixed {ratio:.0f}-step pattern rather than a smooth sinusoid.")
            else:
                txt = (f"{fmax:g} Hz has only {spc:.2f} samples per cycle at {fs:g} FPS. Individual frames will "
                       f"show an apparent amplitude envelope beating at ~{env:g} Hz even though the spectrum "
                       f"peak is correct.")
            msgs.append(SamplingMessage("warning", osc.id, txt))
        if h_alias:
            msgs.append(SamplingMessage("warning", osc.id,
                f"Waveform '{osc.waveform}' is not band-limited: harmonics above Nyquist will alias to "
                + ", ".join(f"{a:.3g} Hz (h{int(n)})" for n, _, a in h_alias[:5]) + "."))
        if retained is not None and retained < 3:
            msgs.append(SamplingMessage("warning", osc.id,
                f"Band-limiting keeps only {retained} harmonic(s) of the '{osc.waveform}' wave below Nyquist; "
                f"the exported waveform will be close to a sinusoid."))
        if fmax > eff / 2.0 and fmax < nyq:
            msgs.append(SamplingMessage("warning", osc.id,
                f"{fmax:g} Hz is representable in the {fs:g} FPS file, but a {disp:g} Hz display can present "
                f"at most {eff / 2:g} Hz without aliasing. Raising the video frame rate does not raise the "
                f"display refresh rate."))
        if duration > 0 and fmin > 0 and fmin * duration < 2:
            msgs.append(SamplingMessage("warning", osc.id,
                f"Fewer than 2 cycles of {fmin:g} Hz fit in {duration:.2f} s; frequency cannot be measured "
                f"reliably (resolution 1/T = {1 / duration:.3g} Hz)."))
        if osc.clock_rate != 1.0:
            msgs.append(SamplingMessage("info", osc.id,
                f"Independent clock rate {osc.clock_rate:g}: effective frequency differs from the nominal value."))

    # oscillators sharing a probe that are too close to resolve
    enabled = profile.enabled_oscillators()
    for i in range(len(enabled)):
        for j in range(i + 1, len(enabled)):
            a, b = enabled[i], enabled[j]
            if (a.frequency_mode == b.frequency_mode == "fixed" and a.region == b.region
                    and target_to_component(a.target) == target_to_component(b.target) and duration > 0):
                df = abs(a.frequency * a.clock_rate - b.frequency * b.clock_rate)
                if 0 < df < 2.0 / duration:
                    msgs.append(SamplingMessage("warning", f"{a.id}/{b.id}",
                        f"Frequencies differ by {df:g} Hz, below 2/T = {2 / duration:.3g} Hz; they cannot be "
                        f"separated spectrally over this duration."))

    if disp and fs > disp + 1e-6:
        msgs.append(SamplingMessage("warning", "*",
            f"Output {fs:g} FPS exceeds the stated display refresh ({disp:g} Hz): the display will drop frames."))
    elif disp and abs((disp / fs) - round(disp / fs)) > 1e-6:
        msgs.append(SamplingMessage("warning", "*",
            f"{disp:g} Hz display / {fs:g} FPS is not an integer ratio; frames will be held for unequal "
            f"durations (judder), which distorts the presented temporal waveform."))
    if source_is_vfr:
        msgs.append(SamplingMessage("info", "*",
            "Source is variable-frame-rate; it is resampled to a constant output rate using the selected "
            "frame-selection policy. Modulation uses exact output timestamps."))
    if source_fps and abs(source_fps - fs) > 1e-6:
        kind = "duplicated" if fs > source_fps else "dropped"
        msgs.append(SamplingMessage("info", "*",
            f"Source {source_fps:.6g} FPS -> output {fs:g} FPS: source frames will be {kind} "
            f"(policy '{profile.timeline.frame_selection}'). Modulation is still evaluated per output frame."))

    # quantisation of the sampled signal at the output bit depth
    depth = int(getattr(profile.encoding, "bit_depth", 8) or 8)
    dithered = getattr(profile.encoding, "dither", "none") == "tpdf"
    n_frames = int(round(duration * fs)) if duration > 0 else 0
    if n_frames >= 8 and not dithered:
        tt = np.arange(n_frames) / fs
        for osc in profile.enabled_oscillators():
            if osc.combine != "add":
                continue
            q = predicted_quantisation_gain(osc, tt, fs, depth, duration)
            if q is None:
                continue
            gain, lsb = q
            if abs(gain - 1.0) > 0.02:
                msgs.append(SamplingMessage("warning", osc.id,
                    f"Amplitude is only {lsb:.2f} code values at {depth}-bit. Source pixels lie exactly on the "
                    f"code-value grid, so rounding is identical in every pixel and does not average out: the "
                    f"exported fundamental is predicted to be {gain - 1:+.1%} off. Use 16-bit processing or "
                    f"TPDF dither."))
    rep.recommendations = recommend_rates(max(f_maxes) if f_maxes else 0.0, disp)
    return rep


def predicted_quantisation_gain(osc: Oscillator, t: np.ndarray, fs: float, depth: int,
                                duration: float) -> tuple[float, float] | None:
    """Fundamental gain of round(M(t)) relative to M(t) for an on-grid (integer-valued) source pixel."""
    from .signals import evaluate
    scale = 65535.0 if depth > 8 else 255.0
    sig = evaluate(osc, t, fs, duration)
    v = sig.value
    if not np.any(v):
        return None
    vq = np.rint(v * scale) / scale
    den = float(v @ v)
    return float(vq @ v) / den, abs(osc.amplitude) * scale


def recommend_rates(f_max: float, display_hz: float | None = None) -> list[dict]:
    """Output frame rates giving >= 4 samples per cycle, preferring display-compatible rates."""
    if f_max <= 0:
        return []
    out = []
    for r in STANDARD_RATES:
        spc = r / f_max
        if spc < 2.0:
            continue
        compat = bool(display_hz) and abs(display_hz / r - round(display_hz / r)) < 1e-6 and r <= display_hz
        out.append({
            "fps": r,
            "samples_per_cycle": round(spc, 3),
            "integer_samples_per_cycle": abs(spc - round(spc)) < 1e-6,
            "quality": "good" if spc >= 4 else "marginal",
            "display_compatible": compat,
        })
    out.sort(key=lambda d: (d["quality"] != "good", not d["display_compatible"],
                            not d["integer_samples_per_cycle"], d["fps"]))
    return out[:6]
