"""Video import, metadata extraction, decoding and encoding.

Decoding uses PyAV so that every frame arrives with its exact presentation
timestamp.  YUV->RGB conversion is performed with an *explicit* colour matrix
and range taken from the stream metadata (falling back to the conventional
BT.709-for-HD / BT.601-for-SD rule), with accurate rounding.  Encoding pipes
raw RGB into an FFmpeg subprocess that converts with the BT.709 matrix and
tags the stream accordingly, so the encode/decode round trip is consistent.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import subprocess
import threading
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import av
import numpy as np
from av.video.reformatter import Interpolation

from .config import EncodingSettings

log = logging.getLogger(__name__)

RGB_PIX_FMTS = {"gbrp", "gbrp10le", "gbrp12le", "gbrp16le", "rgb24", "rgb48le", "bgr0", "bgr24", "rgba", "bgra"}


class MediaError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# FFmpeg discovery
# --------------------------------------------------------------------------

def ffmpeg_bin(name: str = "ffmpeg") -> str:
    """Executable to use: RHODOPSIN_<NAME> env var, then the persistent setting, then PATH.

    ffprobe defaults to the ffprobe next to the configured ffmpeg, so both come from the same build.
    """
    env = os.environ.get(f"RHODOPSIN_{name.upper()}")
    if env and Path(env).exists():
        return env
    from .. import settings
    s = settings.load()
    p = s.get(f"{name}_path") or ""
    if p and Path(p).exists():
        return p
    if name == "ffprobe" and s.get("ffmpeg_path"):
        sib = Path(s["ffmpeg_path"]).with_name("ffprobe" + Path(s["ffmpeg_path"]).suffix)
        if sib.exists():
            return str(sib)
    found = shutil.which(name)
    if not found:
        raise MediaError(f"'{name}' was not found. Configure the FFmpeg executable (Tools > Hardware & FFmpeg) "
                         f"or set RHODOPSIN_{name.upper()}.")
    return found


_VERSION_CACHE: dict[str, str] = {}
_ENCODERS_CACHE: dict[str, set] = {}


def clear_caches() -> None:
    """Forget every per-executable probe (call after changing the FFmpeg executable)."""
    _VERSION_CACHE.clear()
    _ENCODERS_CACHE.clear()
    _ENCODER_USABLE.clear()
    try:
        from . import hardware
        hardware.clear_cache()
    except ImportError:  # pragma: no cover
        pass


def ffmpeg_version() -> str:
    try:
        exe = ffmpeg_bin()
        if exe not in _VERSION_CACHE:
            out = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=20).stdout
            _VERSION_CACHE[exe] = out.splitlines()[0] if out else "unknown"
        return _VERSION_CACHE[exe]
    except Exception as exc:  # pragma: no cover - environment specific
        return f"unavailable ({exc})"


def available_encoders() -> set[str]:
    """Encoders compiled into the configured FFmpeg (listed != usable; see hardware.probe_encoder)."""
    try:
        exe = ffmpeg_bin()
        if exe in _ENCODERS_CACHE:
            return _ENCODERS_CACHE[exe]
        out = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return set()
    enc = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 6 and parts[0][0] in "VAS":
            enc.add(parts[1])
    _ENCODERS_CACHE[exe] = enc
    return enc


# --------------------------------------------------------------------------
# Metadata
# --------------------------------------------------------------------------

@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: Fraction
    avg_fps: Fraction
    duration: float
    frame_count: int
    codec: str
    pix_fmt: str
    bit_depth: int
    color_space: str
    color_range: str
    color_transfer: str
    color_primaries: str
    is_vfr: bool
    timestamp_jitter: float
    start_time: float
    has_audio: bool
    audio_codec: str = ""
    audio_sample_rate: int = 0
    audio_channels: int = 0
    audio_start_time: float = 0.0
    audio_duration: float = 0.0
    container: str = ""
    bitrate: int = 0
    timestamps: list = field(default_factory=list, repr=False)

    def to_dict(self, include_timestamps: bool = False) -> dict:
        d = asdict(self)
        d["fps"] = f"{self.fps.numerator}/{self.fps.denominator}"
        d["fps_float"] = float(self.fps)
        d["avg_fps"] = f"{self.avg_fps.numerator}/{self.avg_fps.denominator}"
        if not include_timestamps:
            d.pop("timestamps")
        return d


def _ffprobe(path: str) -> dict:
    cmd = [ffmpeg_bin("ffprobe"), "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        raise MediaError(f"ffprobe failed for {path}: {res.stderr.strip()}")
    return json.loads(res.stdout)


def _frac(s: str | None) -> Fraction:
    try:
        if s and "/" in s:
            n, d = s.split("/")
            if int(d) != 0:
                return Fraction(int(n), int(d))
        elif s:
            return Fraction(s)
    except Exception:
        pass
    return Fraction(0)


def frame_timestamps(path: str) -> list[float]:
    """Presentation timestamps (seconds) of every video frame, from packet PTS.

    Demuxing is fast (no decoding).  Falls back to decoding when packets carry
    no PTS (e.g. raw elementary streams).
    """
    ts: list[float] = []
    with av.open(path) as c:
        vs = c.streams.video[0]
        tb = vs.time_base
        missing = False
        for pkt in c.demux(vs):
            if pkt.size == 0:
                continue
            # Edit lists (e.g. iPhone/QuickTime MOV) mark pre-roll and trailing packets as discarded:
            # they are decoded for reference but never presented, so they are not frames of the video.
            if getattr(pkt, "is_discard", False):
                continue
            if pkt.pts is None:
                missing = True
                break
            ts.append(float(pkt.pts * tb))
    if missing:
        ts = []
        with av.open(path) as c:
            vs = c.streams.video[0]
            for fr in c.decode(vs):
                t = fr.time if fr.time is not None else (len(ts) / float(vs.average_rate or 30))
                ts.append(float(t))
    ts.sort()
    return ts


def probe(path: str | Path) -> VideoInfo:
    path = str(path)
    if not Path(path).exists():
        raise MediaError(f"File not found: {path}")
    meta = _ffprobe(path)
    vstreams = [s for s in meta.get("streams", []) if s.get("codec_type") == "video"
                and not s.get("disposition", {}).get("attached_pic")]
    if not vstreams:
        raise MediaError(f"No video stream in {path}")
    v = vstreams[0]
    astreams = [s for s in meta.get("streams", []) if s.get("codec_type") == "audio"]
    ts = frame_timestamps(path)
    if not ts:
        raise MediaError(f"No decodable video frames in {path}")
    t0 = ts[0]
    rel = np.array(ts) - t0
    diffs = np.diff(rel) if len(rel) > 1 else np.array([0.0])
    r_fps = _frac(v.get("r_frame_rate"))
    a_fps = _frac(v.get("avg_frame_rate"))
    med = float(np.median(diffs)) if len(diffs) else 0.0
    # Mean interval over the whole file is robust to container timestamp rounding
    # (e.g. Matroska's 1 ms resolution turns 60 FPS into 16/17/17 ms intervals).
    mean_dt = float(rel[-1] / (len(rel) - 1)) if len(rel) > 1 else 0.0
    jitter = float(np.max(np.abs(diffs - mean_dt))) if len(diffs) else 0.0
    # rounding of up to 1 ms (plus one timebase tick) is not variable frame rate
    is_vfr = bool(len(diffs) > 2 and jitter > max(0.25 * mean_dt, 0.0015))
    from .config import parse_fps
    nominal = r_fps if r_fps > 0 else a_fps
    if mean_dt > 0:
        mean_rate = 1.0 / mean_dt
        if nominal > 0 and (abs(float(nominal) - mean_rate) / mean_rate < 0.01
                            or (is_vfr and float(nominal) >= 0.99 * mean_rate)):
            fps = nominal
        elif a_fps > 0 and abs(float(a_fps) - mean_rate) / mean_rate < 0.01:
            fps = a_fps
        else:
            fps = parse_fps(f"{mean_rate:.6f}")
    else:
        fps = nominal if nominal > 0 else Fraction(30)
    pix_fmt = v.get("pix_fmt", "")
    depth = int(v.get("bits_per_raw_sample") or 0) or (10 if "10" in pix_fmt else 12 if "12" in pix_fmt else 16 if "16" in pix_fmt else 8)
    frame_dur = 1.0 / float(fps) if fps > 0 else 0.0
    if is_vfr or fps <= 0:
        duration = float(rel[-1] + (mean_dt if mean_dt > 0 else frame_dur))
    else:
        # CFR: nominal duration (immune to container timestamp rounding)
        duration = float(len(rel) / float(fps))
    fmt = meta.get("format", {})
    info = VideoInfo(
        path=path,
        width=int(v["width"]),
        height=int(v["height"]),
        fps=fps,
        avg_fps=a_fps if a_fps > 0 else fps,
        duration=duration,
        frame_count=len(ts),
        codec=v.get("codec_name", ""),
        pix_fmt=pix_fmt,
        bit_depth=depth,
        color_space=v.get("color_space", "unknown"),
        color_range=v.get("color_range", "unknown"),
        color_transfer=v.get("color_transfer", "unknown"),
        color_primaries=v.get("color_primaries", "unknown"),
        is_vfr=is_vfr,
        timestamp_jitter=jitter,
        start_time=t0,
        has_audio=bool(astreams),
        container=fmt.get("format_name", ""),
        bitrate=int(fmt.get("bit_rate") or 0),
        timestamps=[float(x) for x in rel],
    )
    if astreams:
        a = astreams[0]
        info.audio_codec = a.get("codec_name", "")
        info.audio_sample_rate = int(a.get("sample_rate") or 0)
        info.audio_channels = int(a.get("channels") or 0)
        info.audio_start_time = float(a.get("start_time") or 0.0)
        info.audio_duration = float(a.get("duration") or fmt.get("duration") or 0.0)
    return info


# --------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------

_CS_MAP = {1: "itu709", 5: "itu601", 6: "smpte170m", 7: "smpte240m", 9: "bt2020", 10: "bt2020", 4: "fcc"}


def _src_colorspace(frame: av.VideoFrame) -> str | None:
    if frame.format.name in RGB_PIX_FMTS or frame.format.name.startswith(("gbr", "rgb", "bgr", "gray")):
        return None
    cs = int(frame.colorspace) if frame.colorspace is not None else 2
    if cs in _CS_MAP:
        return _CS_MAP[cs]
    return "itu709" if frame.height >= 720 else "itu601"


def _src_range(frame: av.VideoFrame) -> str | None:
    if frame.format.name.startswith("yuvj"):
        return "JPEG"
    cr = int(frame.color_range) if frame.color_range is not None else 0
    return "JPEG" if cr == 2 else "MPEG"


def frame_to_rgb(frame: av.VideoFrame, width: int | None = None, height: int | None = None,
                 bit_depth: int = 8) -> np.ndarray:
    """Convert a decoded frame to float32 RGB (0..1) with an explicit matrix and range."""
    fmt = "rgb48le" if bit_depth > 8 else "rgb24"
    kwargs = dict(width=width, height=height, format=fmt,
                  interpolation=Interpolation.BICUBIC | Interpolation.ACCURATE_RND | Interpolation.FULL_CHR_H_INT)
    cs = _src_colorspace(frame)
    if cs is not None:
        kwargs.update(src_colorspace=cs, dst_colorspace=cs, src_color_range=_src_range(frame), dst_color_range="JPEG")
    arr = frame.reformat(**kwargs).to_ndarray()
    scale = 65535.0 if bit_depth > 8 else 255.0
    return arr.astype(np.float32) / np.float32(scale)


class VideoDecoder:
    """Sequential decoder yielding (pts_seconds_relative, float32 RGB frame)."""

    def __init__(self, path: str, width: int | None = None, height: int | None = None,
                 bit_depth: int = 8, start_time: float = 0.0, threads: int = 0):
        self.path = path
        self.width, self.height, self.bit_depth = width, height, bit_depth
        self._container = av.open(path)
        self._stream = self._container.streams.video[0]
        self._stream.thread_type = "AUTO"
        self._t0: float | None = None
        self._first_pts = start_time

    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]:
        tb = self._stream.time_base
        for frame in self._container.decode(self._stream):
            if frame.pts is None:
                continue
            t = float(frame.pts * tb)
            if self._t0 is None:
                self._t0 = t
            yield t - self._t0, frame_to_rgb(frame, self.width, self.height, self.bit_depth)

    def close(self) -> None:
        try:
            self._container.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class RandomAccessReader:
    """Seekable frame access for GUI previews (keeps a small LRU cache)."""

    def __init__(self, path: str, max_width: int = 0, cache: int = 48):
        self.info = probe(path)
        self.path = path
        self.ts = np.array(self.info.timestamps)
        w, h = self.info.width, self.info.height
        if max_width and w > max_width:
            h = int(round(h * max_width / w / 2)) * 2
            w = max_width
        self.w, self.h = w, h
        self._container = av.open(path)
        self._stream = self._container.streams.video[0]
        self._cache: dict[int, np.ndarray] = {}
        self._order: list[int] = []
        self._cap = cache
        self._next_index: int | None = None
        self._iter = None

    def index_at(self, t: float) -> int:
        i = int(np.searchsorted(self.ts, t + 1e-9, side="right") - 1)
        return int(np.clip(i, 0, len(self.ts) - 1))

    def _put(self, i: int, f: np.ndarray) -> None:
        self._cache[i] = f
        self._order.append(i)
        while len(self._order) > self._cap:
            self._cache.pop(self._order.pop(0), None)

    def frame(self, index: int) -> np.ndarray:
        index = int(np.clip(index, 0, len(self.ts) - 1))
        if index in self._cache:
            return self._cache[index]
        if self._next_index is None or index < self._next_index or index > self._next_index + 30:
            target_pts = int((self.ts[index] + self.info.start_time) / float(self._stream.time_base))
            self._container.seek(target_pts, stream=self._stream, backward=True, any_frame=False)
            self._iter = self._container.decode(self._stream)
            self._next_index = None
        tb = self._stream.time_base
        for fr in self._iter:
            if fr.pts is None:
                continue
            t = float(fr.pts * tb) - self.info.start_time
            i = int(np.argmin(np.abs(self.ts - t)))
            self._next_index = i + 1
            if i >= index - 2:
                img = frame_to_rgb(fr, self.w, self.h)
                self._put(i, img)
                if i >= index:
                    return self._cache.get(index, img)
        # end of stream: return last available
        return self._cache.get(index) if index in self._cache else frame_to_rgb_last(self)

    def close(self) -> None:
        try:
            self._container.close()
        except Exception:
            pass


def frame_to_rgb_last(reader: RandomAccessReader) -> np.ndarray:
    if reader._cache:
        return reader._cache[reader._order[-1]]
    return np.zeros((reader.h, reader.w, 3), np.float32)


# --------------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------------

CODEC_CONTAINERS = {
    "libx264": {"mp4", "mov", "mkv"},
    "libx264rgb": {"mkv", "mov"},
    "libx265": {"mp4", "mov", "mkv"},
    "h264_nvenc": {"mp4", "mov", "mkv"},
    "hevc_nvenc": {"mp4", "mov", "mkv"},
    "ffv1": {"mkv"},
    "prores_ks": {"mov", "mkv"},
}

ENCODING_PRESETS: dict[str, dict] = {
    "Analytical lossless - FFV1 RGB (MKV)": dict(container="mkv", codec="ffv1", pix_fmt="gbrp", lossless=True, bit_depth=8),
    "Analytical lossless 16-bit - FFV1 RGB (MKV)": dict(container="mkv", codec="ffv1", pix_fmt="gbrp16le", lossless=True, bit_depth=16),
    "Lossless H.264 RGB (MKV)": dict(container="mkv", codec="libx264rgb", pix_fmt="rgb24", lossless=True, bit_depth=8),
    "Near-lossless H.264 4:4:4 (MP4)": dict(container="mp4", codec="libx264", pix_fmt="yuv444p", lossless=False, crf=4, bit_depth=8),
    "Delivery H.264 4:2:0 CRF 18 (MP4)": dict(container="mp4", codec="libx264", pix_fmt="yuv420p", lossless=False, crf=18, bit_depth=8),
    "Delivery HEVC 10-bit CRF 18 (MP4)": dict(container="mp4", codec="libx265", pix_fmt="yuv420p10le", lossless=False, crf=18, bit_depth=16),
    "ProRes 4444 (MOV)": dict(container="mov", codec="prores_ks", pix_fmt="yuv444p10le", lossless=False, bit_depth=16),
    "GPU NVENC H.264 (MP4)": dict(container="mp4", codec="h264_nvenc", pix_fmt="yuv420p", lossless=False, crf=18, bit_depth=8),
    "GPU NVENC H.264 4:4:4 lossless (MKV)": dict(container="mkv", codec="h264_nvenc", pix_fmt="yuv444p", lossless=True, bit_depth=8),
    "GPU NVENC HEVC 10-bit (MP4)": dict(container="mp4", codec="hevc_nvenc", pix_fmt="p010le", lossless=False, crf=18, bit_depth=16),
}


_ENCODER_USABLE: dict = {}


def encoder_usable(codec: str) -> str:
    """Return '' if a test encode succeeds, else FFmpeg's error text (cached per process).

    Hardware encoders (NVENC) can be compiled into FFmpeg yet unusable because of the GPU
    driver version; this catches that before any processing starts.
    """
    key = (ffmpeg_bin(), codec)
    if key in _ENCODER_USABLE:
        return _ENCODER_USABLE[key]
    cmd = [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "lavfi",
           "-i", "color=c=gray:s=256x144:r=30:d=0.1", "-frames:v", "2", "-c:v", codec, "-f", "null", "-"]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        msg = "" if res.returncode == 0 else (res.stderr.strip().splitlines() or ["unknown error"])[0]
    except Exception as exc:  # pragma: no cover - environment specific
        msg = str(exc)
    _ENCODER_USABLE[key] = msg
    return msg


def validate_encoding(enc: EncodingSettings) -> list[str]:
    problems = []
    allowed = CODEC_CONTAINERS.get(enc.codec)
    if allowed is None:
        problems.append(f"Codec '{enc.codec}' is not in the supported list {sorted(CODEC_CONTAINERS)}")
    elif enc.container not in allowed:
        problems.append(f"Codec '{enc.codec}' cannot be stored in .{enc.container} (allowed: {sorted(allowed)})")
    if enc.codec not in available_encoders():
        problems.append(f"Encoder '{enc.codec}' is not available in this FFmpeg build")
    elif "nvenc" in enc.codec:
        from .hardware import probe_encoder
        ok, err = probe_encoder(enc.codec, enc.pix_fmt, enc.lossless)
        if not ok:
            problems.append(f"Hardware encoder '{enc.codec}' ({enc.pix_fmt}, {'lossless' if enc.lossless else 'lossy'}) "
                            f"failed its initialisation test with {ffmpeg_bin()}: {err}. Use the CPU backend, or "
                            f"configure an FFmpeg build compatible with the installed GPU driver.")
    if enc.bit_depth not in (8, 16):
        problems.append("Internal bit depth must be 8 or 16")
    return problems


def _audio_args(enc: EncodingSettings, src_audio_codec: str, trimmed: bool) -> list[str]:
    mode = enc.audio
    if mode == "auto":
        copy_ok = not trimmed and (
            enc.container == "mkv"
            or (enc.container in ("mp4", "mov") and src_audio_codec in ("aac", "mp3", "ac3", "alac", "eac3"))
        )
        mode = "copy" if copy_ok else "aac"
    if mode == "copy":
        return ["-c:a", "copy"]
    return ["-c:a", "aac", "-b:a", enc.audio_bitrate or "192k"]


def build_ffmpeg_command(enc: EncodingSettings, width: int, height: int, fps: Fraction, out_path: str,
                         audio_source: str | None = None, audio_start: float = 0.0,
                         audio_duration: float | None = None, audio_codec: str = "",
                         trimmed: bool = False, metadata: dict | None = None) -> list[str]:
    pipe_fmt = "rgb48le" if enc.bit_depth > 8 else "rgb24"
    cmd = [ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
           "-f", "rawvideo", "-pix_fmt", pipe_fmt, "-s", f"{width}x{height}",
           "-framerate", f"{fps.numerator}/{fps.denominator}", "-i", "pipe:0"]
    use_audio = audio_source is not None and enc.audio != "none"
    if use_audio:
        if audio_start > 0:
            cmd += ["-ss", f"{audio_start:.6f}"]
        if audio_duration is not None:
            cmd += ["-t", f"{audio_duration:.6f}"]
        cmd += ["-i", audio_source]
    cmd += ["-map", "0:v:0"]
    if use_audio:
        cmd += ["-map", "1:a:0?"]
    is_rgb_out = enc.pix_fmt in RGB_PIX_FMTS
    if not is_rgb_out:
        # Explicit BT.709 matrix, limited range, and MPEG-2/H.264 "left" chroma
        # siting so that the decoder's chroma upsampling is not offset by half a
        # sample (which otherwise biases colour gradients after 4:2:x subsampling).
        siting = ":out_h_chr_pos=0:out_v_chr_pos=128" if enc.pix_fmt.startswith(("yuv420", "yuv422", "p010", "nv12")) else ""
        cmd += ["-vf", "scale=out_color_matrix=bt709:out_range=tv" + siting
                + ":flags=accurate_rnd+bitexact+full_chroma_int+full_chroma_inp"]
        if siting:
            cmd += ["-chroma_sample_location", "left"]
    cmd += ["-c:v", enc.codec, "-pix_fmt", enc.pix_fmt]
    c = enc.codec
    if c in ("libx264", "libx264rgb"):
        cmd += ["-preset", enc.preset or "medium"]
        if enc.lossless:
            cmd += ["-qp", "0"]
        elif enc.bitrate:
            cmd += ["-b:v", enc.bitrate]
        else:
            cmd += ["-crf", f"{enc.crf:g}"]
    elif c == "libx265":
        cmd += ["-preset", enc.preset or "medium", "-tag:v", "hvc1"]
        if enc.lossless:
            cmd += ["-x265-params", "lossless=1:log-level=error"]
        elif enc.bitrate:
            cmd += ["-b:v", enc.bitrate, "-x265-params", "log-level=error"]
        else:
            cmd += ["-crf", f"{enc.crf:g}", "-x265-params", "log-level=error"]
    elif c in ("h264_nvenc", "hevc_nvenc"):
        cmd += ["-preset", "p7"]
        if c == "hevc_nvenc" and enc.container in ("mp4", "mov"):
            cmd += ["-tag:v", "hvc1"]
        if enc.lossless:
            cmd += ["-tune", "lossless"]
        elif enc.bitrate:
            cmd += ["-b:v", enc.bitrate]
        else:
            cmd += ["-rc", "vbr", "-cq", f"{max(enc.crf, 1):g}", "-b:v", "0"]
    elif c == "ffv1":
        cmd += ["-level", "3", "-g", "1", "-slicecrc", "1"]
    elif c == "prores_ks":
        cmd += ["-profile:v", "4" if "444" in enc.pix_fmt else "3", "-vendor", "apl0"]
    if is_rgb_out:
        cmd += ["-color_range", "pc"]
    else:
        cmd += ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
    if use_audio:
        cmd += _audio_args(enc, audio_codec, trimmed)
    if enc.container in ("mp4", "mov"):
        cmd += ["-movflags", "+faststart"]
    for k, v in (metadata or {}).items():
        cmd += ["-metadata", f"{k}={v}"]
    cmd += list(enc.extra_args or [])
    cmd += [out_path]
    return cmd


class VideoEncoder:
    """Streams float32 RGB frames into an FFmpeg subprocess (writes on a background thread)."""

    def __init__(self, cmd: list[str], width: int, height: int, bit_depth: int, log_path: str | None = None):
        self.cmd = cmd
        self.width, self.height, self.bit_depth = width, height, bit_depth
        self._log_path = log_path
        self._log = open(log_path, "wb") if log_path else subprocess.DEVNULL
        creation = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
        log.debug("FFmpeg: %s", " ".join(cmd))
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                     stderr=self._log, creationflags=creation)
        self._q: queue.Queue = queue.Queue(maxsize=8)
        self._err: Exception | None = None
        self.frames_written = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def quantize(self, frame: np.ndarray) -> np.ndarray:
        if self.bit_depth > 8:
            return np.clip(np.rint(frame * 65535.0), 0, 65535).astype("<u2")
        return np.clip(np.rint(frame * 255.0), 0, 255).astype(np.uint8)

    def _run(self) -> None:
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                self.proc.stdin.write(item)
                self.frames_written += 1
        except Exception as exc:
            self._err = exc

    def write_quantized(self, q: np.ndarray) -> None:
        if self._err:
            raise MediaError(f"FFmpeg pipe failed: {self._err}. {self.stderr_text()}")
        if q.shape[:2] != (self.height, self.width):
            raise MediaError(f"Frame size {q.shape[:2]} != encoder size {(self.height, self.width)}")
        data = np.ascontiguousarray(q).tobytes()
        # never block forever: if FFmpeg dies, the writer thread stops draining the queue
        while True:
            if self._err:
                raise MediaError(f"FFmpeg pipe failed: {self._err}. {self.stderr_text()}")
            try:
                self._q.put(data, timeout=0.5)
                return
            except queue.Full:
                if self.proc.poll() is not None:
                    raise MediaError(f"FFmpeg exited with code {self.proc.returncode} during encoding: "
                                     f"{self.stderr_text()}") from None

    def close(self, timeout: float = 600) -> None:
        self._q.put(None)
        self._thread.join()
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        rc = self.proc.wait(timeout=timeout)
        if self._log is not subprocess.DEVNULL:
            self._log.close()
        if self._err or rc != 0:
            raise MediaError(f"FFmpeg exited with code {rc}: {self.stderr_text()}")

    def abort(self) -> None:
        try:
            self.proc.kill()
        except Exception:
            pass
        try:
            self._q.put_nowait(None)
        except Exception:
            pass
        if self._log is not subprocess.DEVNULL:
            try:
                self._log.close()
            except Exception:
                pass

    def stderr_text(self) -> str:
        if self._log_path and Path(self._log_path).exists():
            try:
                return Path(self._log_path).read_text(errors="replace")[-2000:]
            except Exception:
                return ""
        return ""


# --------------------------------------------------------------------------
# Output timing verification
# --------------------------------------------------------------------------

def timing_report(path: str, fps: Fraction, expected_frames: int) -> dict:
    """Compare exported frame timestamps against the ideal CFR timeline."""
    ts = np.array(frame_timestamps(path))
    ts = ts - ts[0] if len(ts) else ts
    n = len(ts)
    ideal = np.arange(n) * (fps.denominator / fps.numerator)
    dev = ts - ideal if n else np.array([0.0])
    period = float(fps.denominator / fps.numerator)
    diffs = np.diff(ts) if n > 1 else np.array([period])
    dropped = int(np.sum(np.round(diffs / period) - 1).clip(0)) if n > 1 else 0
    duplicated = int(np.sum(diffs < 0.5 * period)) if n > 1 else 0
    return {
        "frames_found": n,
        "frames_expected": expected_frames,
        "frame_count_match": n == expected_frames,
        "max_timestamp_deviation_s": float(np.max(np.abs(dev))) if n else None,
        "mean_timestamp_deviation_s": float(np.mean(np.abs(dev))) if n else None,
        "timestamp_jitter_s": float(np.max(np.abs(diffs - period))) if n > 1 else 0.0,
        "dropped_frames": dropped,
        "duplicated_frames": duplicated,
        "nominal_period_s": period,
    }
