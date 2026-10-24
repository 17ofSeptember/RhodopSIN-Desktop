"""Synthetic reference videos with known temporal and spatial characteristics.

Kinds
-----
flat           constant mid-grey (ideal background, no content variation)
bars           static colour bars + grey ramp (tests colour transforms and gamut)
motion         moving colour gradient + moving discs (scene motion that a
               naive constant-background recovery would confuse with modulation)
scene_cuts     alternating scenes every ``cut_every`` seconds (scene-change detection)
known_flicker  mid-grey with an embedded sinusoidal luma modulation of known
               frequency/amplitude/phase (ground truth for recovery tests)
noise          static random texture + slowly drifting brightness

All files are encoded losslessly (FFV1 RGB in MKV by default) so the pixel
values are exactly known.  Optional audio: a 1 kHz tone with short beeps at
every whole second, for synchronisation tests.
"""

from __future__ import annotations

import subprocess
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np

from .config import EncodingSettings, parse_fps
from .media import VideoEncoder, build_ffmpeg_command, ffmpeg_bin

KINDS = ("flat", "bars", "motion", "scene_cuts", "known_flicker", "noise")


def _write_beep_wav(path: Path, duration: float, rate: int = 48000) -> None:
    n = int(duration * rate)
    t = np.arange(n) / rate
    tone = 0.2 * np.sin(2 * np.pi * 1000 * t)
    gate = ((t % 1.0) < 0.05).astype(float)
    data = (tone * gate * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())


def frame_for(kind: str, i: int, t: float, h: int, w: int, rng: np.random.Generator | None = None,
              flicker_hz: float = 10.0, flicker_amp: float = 0.02, flicker_phase_deg: float = 0.0,
              cut_every: float = 2.0, base_texture: np.ndarray | None = None) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    xn, yn = x / w, y / h
    if kind == "flat":
        return np.full((h, w, 3), 0.5, np.float32)
    if kind == "known_flicker":
        v = 0.5 + flicker_amp * np.sin(2 * np.pi * flicker_hz * t + np.deg2rad(flicker_phase_deg))
        return np.full((h, w, 3), v, np.float32)
    if kind == "bars":
        cols = np.array([[0.75, 0.75, 0.75], [0.75, 0.75, 0.1], [0.1, 0.75, 0.75], [0.1, 0.75, 0.1],
                         [0.75, 0.1, 0.75], [0.75, 0.1, 0.1], [0.1, 0.1, 0.75]], np.float32)
        idx = np.minimum((xn * 7).astype(int), 6)
        img = cols[idx]
        ramp = yn > 0.75
        img[ramp] = np.repeat(xn[ramp][:, None], 3, axis=1) * 0.9 + 0.05
        return img
    if kind == "motion":
        ph = 0.15 * t
        r = 0.5 + 0.3 * np.sin(2 * np.pi * (xn + ph))
        g = 0.5 + 0.3 * np.sin(2 * np.pi * (yn - 0.7 * ph) + 1.0)
        b = 0.5 + 0.25 * np.cos(2 * np.pi * (xn + yn + 0.5 * ph))
        img = np.stack([r, g, b], -1).astype(np.float32)
        for k, (sp, rad, col) in enumerate([(0.11, 0.08, (0.9, 0.2, 0.2)), (0.07, 0.12, (0.2, 0.3, 0.9))]):
            cx = 0.5 + 0.35 * np.sin(2 * np.pi * sp * t + k)
            cy = 0.5 + 0.30 * np.cos(2 * np.pi * sp * 1.3 * t + k)
            m = ((xn - cx) * w) ** 2 + ((yn - cy) * h) ** 2 <= (rad * min(h, w)) ** 2
            img[m] = col
        return img
    if kind == "scene_cuts":
        scene = int(t // cut_every) % 3
        if scene == 0:
            return np.stack([0.2 + 0.6 * xn, 0.3 + 0 * xn, 0.6 - 0.3 * yn], -1).astype(np.float32)
        if scene == 1:
            return np.stack([0.7 - 0.3 * yn, 0.6 + 0.2 * np.sin(6 * xn), 0.25 + 0 * xn], -1).astype(np.float32)
        return np.full((h, w, 3), 0.15, np.float32) + 0.1 * np.stack([xn, yn, xn * yn], -1).astype(np.float32)
    if kind == "noise":
        tex = base_texture if base_texture is not None else rng.random((h, w, 3), dtype=np.float32)
        return np.clip(0.25 + 0.5 * tex + 0.05 * np.sin(2 * np.pi * 0.2 * t), 0, 1).astype(np.float32)
    raise ValueError(f"Unknown synthetic kind '{kind}' (choose from {KINDS})")


def generate(kind: str, path: str | Path, width: int = 320, height: int = 180, fps="30", duration: float = 4.0,
             audio: bool = False, encoding: EncodingSettings | None = None, seed: int = 1234, **kw) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fr = parse_fps(fps)
    enc = encoding or EncodingSettings(container=path.suffix.lstrip(".") or "mkv", codec="ffv1", pix_fmt="gbrp",
                                       lossless=True, audio="aac" if audio else "none")
    n = int(round(duration * float(fr)))
    wav = None
    if audio:
        wav = path.with_suffix(".wav")
        _write_beep_wav(wav, n / float(fr))
        enc.audio = "aac" if enc.container != "mkv" else "copy"
    cmd = build_ffmpeg_command(enc, width, height, fr, str(path), str(wav) if wav else None, 0.0, None,
                               "pcm_s16le", False, {"comment": f"RhodopSIN synthetic {kind}"})
    e = VideoEncoder(cmd, width, height, enc.bit_depth)
    rng = np.random.default_rng(seed)
    tex = rng.random((height, width, 3), dtype=np.float32) if kind == "noise" else None
    try:
        for i in range(n):
            t = i / float(fr)
            e.write_quantized(e.quantize(frame_for(kind, i, t, height, width, rng, base_texture=tex, **kw)))
        e.close()
    except BaseException:
        e.abort()
        raise
    finally:
        if wav is not None and wav.exists():
            try:
                wav.unlink()
            except OSError:
                pass
    return path


def make_vfr(src: str | Path, dst: str | Path, drop_every: int = 3) -> Path:
    """Create a variable-frame-rate copy by dropping every Nth frame while keeping timestamps."""
    dst = Path(dst)
    cmd = [ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
           "-vf", f"select='not(eq(mod(n\\,{drop_every})\\,{drop_every - 1}))'", "-fps_mode", "vfr",
           "-c:v", "ffv1", "-pix_fmt", "bgr0", str(dst)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr)
    return dst
