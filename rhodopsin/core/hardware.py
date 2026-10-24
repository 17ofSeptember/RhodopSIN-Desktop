"""GPU detection, hardware-encoder capability probing and export-backend resolution.

Scope
-----
This module concerns hardware *video encoding* (NVIDIA NVENC through FFmpeg) only.  NVENC does not
accelerate RhodopSIN's pixel processing: modulation, preservation, safety analysis, decoding into
NumPy and verification all remain CPU (NumPy/SciPy) operations.

Capability probing
------------------
An encoder listed by ``ffmpeg -encoders`` is not proof that it works: the FFmpeg build may require a
newer NVENC API than the installed driver provides, and the GPU may lack the codec (AV1 on Pascal) or
the pixel format.  Every capability reported here comes from a real 2-frame test encode with the exact
encoder, pixel format and lossless/lossy mode, run against the configured FFmpeg executable and cached
per executable.

Backend resolution (``resolve_backend``)
----------------------------------------
``EncodingSettings.backend``:

* ``cpu``         the configured codec is used unchanged.
* ``nvenc_h264`` / ``nvenc_hevc``  explicit hardware encoding.  The pixel format is kept if the GPU
                  supports it, otherwise mapped (RGB -> YCbCr 4:4:4, 10-bit -> nearest supported) and the
                  change is recorded.  Lossless requests use NVENC lossless.  If the encoder is unusable
                  the export fails with an explanation (no silent substitution).
* ``auto``        hardware encoding only when it can deliver the same quality class as the configured CPU
                  export:  lossless RGB (FFV1, x264 RGB) always stays on the CPU because NVENC would need
                  an RGB -> YCbCr conversion (not bit-exact);  lossless YCbCr -> NVENC lossless in the same
                  pixel format;  lossy x264/x265 -> NVENC H.264/HEVC in the same pixel format with CQ =
                  CRF.  Any unsupported case or failed probe falls back to the CPU with the reason recorded.

Every decision is returned as a dict and written to the experiment report.
"""

from __future__ import annotations

import copy
import subprocess
from dataclasses import asdict, dataclass, field

from .config import EncodingSettings
from .media import RGB_PIX_FMTS, available_encoders, ffmpeg_bin, ffmpeg_version

BACKENDS = {
    "auto": "Auto (verified hardware when equivalent, else CPU)",
    "nvenc_h264": "NVIDIA NVENC H.264",
    "nvenc_hevc": "NVIDIA NVENC HEVC",
    "cpu": "CPU encoding",
}
NVENC_CODECS = {"nvenc_h264": "h264_nvenc", "nvenc_hevc": "hevc_nvenc"}
PROBE_PIX_FMTS = ("yuv420p", "yuv444p", "p010le", "yuv444p16le")

_PROBE_CACHE: dict = {}
_GPU_CACHE: dict = {}


def clear_cache() -> None:
    _PROBE_CACHE.clear()
    _GPU_CACHE.clear()


def detect_gpus() -> list[dict]:
    """NVIDIA GPUs via nvidia-smi (empty list if unavailable)."""
    if "gpus" in _GPU_CACHE:
        return _GPU_CACHE["gpus"]
    gpus = []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=15)
        for line in out.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                gpus.append({"name": parts[0], "driver": parts[1], "memory": parts[2], "compute_capability": parts[3]})
        hdr = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=15).stdout
        for g in gpus:
            if "CUDA Version:" in hdr:
                g["cuda_driver_api"] = hdr.split("CUDA Version:")[1].split()[0]
    except (OSError, subprocess.SubprocessError):
        pass
    _GPU_CACHE["gpus"] = gpus
    return gpus


def probe_encoder(codec: str, pix_fmt: str, lossless: bool) -> tuple[bool, str]:
    """Real 2-frame test encode.  Returns (ok, first error line)."""
    exe = ffmpeg_bin()
    key = (exe, codec, pix_fmt, lossless)
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key]
    if codec not in available_encoders():
        res = (False, f"{codec} is not compiled into this FFmpeg build")
    else:
        cmd = [exe, "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "lavfi",
               "-i", "testsrc2=size=256x144:rate=30", "-frames:v", "2", "-vf", f"format={pix_fmt}",
               "-c:v", codec, "-pix_fmt", pix_fmt]
        if lossless:
            cmd += ["-tune", "lossless"]
        cmd += ["-f", "null", "-"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            err = next((l for l in r.stderr.splitlines() if l.strip()), "")
            res = (r.returncode == 0, "" if r.returncode == 0 else err)
        except (OSError, subprocess.SubprocessError) as exc:
            res = (False, str(exc))
    _PROBE_CACHE[key] = res
    return res


@dataclass
class HardwareStatus:
    ffmpeg_path: str
    ffmpeg_version: str
    gpus: list
    nvenc_listed: list
    capabilities: dict = field(default_factory=dict)   # codec -> {"pix_fmt|mode": ok}
    errors: dict = field(default_factory=dict)          # codec -> first error from the basic probe
    usable: dict = field(default_factory=dict)          # codec -> bool (basic yuv420p lossy probe)

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        gpu = self.gpus[0]["name"] if self.gpus else "no NVIDIA GPU detected"
        ok = [c for c, v in self.usable.items() if v]
        return f"{gpu} · NVENC usable: {', '.join(ok) if ok else 'none'}"


def hardware_status(full: bool = True) -> HardwareStatus:
    """Detect GPU and probe NVENC encoders of the configured FFmpeg (cached per executable)."""
    try:
        exe = ffmpeg_bin()
        ver = ffmpeg_version()
        listed = sorted(e for e in available_encoders() if e.endswith("_nvenc"))
    except Exception as exc:
        return HardwareStatus("", f"unavailable ({exc})", detect_gpus(), [])
    st = HardwareStatus(exe, ver, detect_gpus(), listed)
    for codec in ("h264_nvenc", "hevc_nvenc", "av1_nvenc"):
        if codec not in listed:
            continue
        ok, err = probe_encoder(codec, "yuv420p", False)
        st.usable[codec] = ok
        if not ok:
            st.errors[codec] = err
        if ok and full and codec != "av1_nvenc":
            st.capabilities[codec] = {f"{pf}|{'lossless' if ll else 'lossy'}": probe_encoder(codec, pf, ll)[0]
                                      for pf in PROBE_PIX_FMTS for ll in (False, True)}
    return st


# --------------------------------------------------------------------------
# Backend resolution
# --------------------------------------------------------------------------

def _nvenc_pix_fmt(codec: str, requested: str, bit_depth: int) -> tuple[str, str | None]:
    """Map a requested output pixel format to one the NVENC encoder supports."""
    hi = bit_depth > 8
    if requested in RGB_PIX_FMTS or requested.startswith(("gbr", "rgb", "bgr")):
        pf = "yuv444p16le" if (hi and codec == "hevc_nvenc") else "yuv444p"
        return pf, (f"RGB pixel format '{requested}' is not available on NVENC; encoded as {pf} "
                    f"(BT.709 RGB->YCbCr conversion, not bit-exact)")
    table = {"yuv420p": "yuv420p", "yuv444p": "yuv444p", "yuv420p10le": "p010le", "yuv444p10le": "yuv444p16le",
             "yuv422p": "yuv444p", "p010le": "p010le", "yuv444p16le": "yuv444p16le"}
    pf = table.get(requested, "yuv444p")
    if codec == "h264_nvenc" and pf in ("p010le", "yuv444p16le"):
        pf2 = "yuv444p" if pf == "yuv444p16le" else "yuv420p"
        return pf2, f"H.264 NVENC is 8-bit only; '{requested}' encoded as {pf2}"
    note = None if pf == requested else f"pixel format '{requested}' encoded as NVENC-compatible '{pf}'"
    return pf, note


def _apply_nvenc(enc: EncodingSettings, codec: str) -> tuple[EncodingSettings, list]:
    e = copy.deepcopy(enc)
    notes = []
    pf, note = _nvenc_pix_fmt(codec, enc.pix_fmt, enc.bit_depth)
    if note:
        notes.append(note)
    e.codec, e.pix_fmt = codec, pf
    if e.container not in ("mp4", "mov", "mkv"):
        e.container = "mkv"
    if not e.lossless and not e.bitrate:
        notes.append(f"quality: NVENC constant-quality CQ {max(e.crf, 1):g} (CPU CRF {e.crf:g}; scales are not "
                     f"identical)")
    if e.lossless:
        notes.append("NVENC lossless mode (-tune lossless): lossless in YCbCr")
    return e, notes


def resolve_backend(enc: EncodingSettings) -> tuple[EncodingSettings, dict]:
    """Return (effective encoding settings, decision record)."""
    requested = getattr(enc, "backend", "cpu") or "cpu"
    rec = {"requested_backend": requested, "configured_codec": enc.codec, "configured_pix_fmt": enc.pix_fmt,
           "configured_lossless": enc.lossless}
    if requested == "cpu" or enc.codec.endswith("_nvenc"):
        if enc.codec.endswith("_nvenc"):
            rec["note"] = "codec field explicitly selects an NVENC encoder"
        rec.update(used_backend="nvenc" if enc.codec.endswith("_nvenc") else "cpu", effective_codec=enc.codec,
                   effective_pix_fmt=enc.pix_fmt, adjustments=[])
        return enc, rec

    if requested in NVENC_CODECS:
        codec = NVENC_CODECS[requested]
        e, notes = _apply_nvenc(enc, codec)
        ok, err = probe_encoder(codec, e.pix_fmt, e.lossless)
        if not ok:
            from .media import MediaError
            raise MediaError(f"{BACKENDS[requested]} was selected but the encoder failed its initialisation test "
                             f"with this FFmpeg ({ffmpeg_bin()}): {err}. Select Auto (falls back to CPU) or CPU "
                             f"encoding, or configure a compatible FFmpeg executable.")
        rec.update(used_backend="nvenc", effective_codec=codec, effective_pix_fmt=e.pix_fmt, adjustments=notes)
        return e, rec

    # auto
    def cpu(reason: str):
        rec.update(used_backend="cpu", effective_codec=enc.codec, effective_pix_fmt=enc.pix_fmt, adjustments=[],
                   auto_reason=reason)
        return enc, rec

    rgb = enc.pix_fmt in RGB_PIX_FMTS or enc.pix_fmt.startswith(("gbr", "rgb", "bgr"))
    if enc.codec in ("ffv1", "libx264rgb") or (enc.lossless and rgb):
        return cpu("lossless RGB analytical export kept on the CPU (NVENC would require a non-bit-exact "
                   "RGB->YCbCr conversion)")
    if enc.codec == "prores_ks":
        return cpu("ProRes has no NVENC equivalent")
    codec = {"libx264": "h264_nvenc", "libx265": "hevc_nvenc"}.get(enc.codec)
    if codec is None:
        return cpu(f"no NVENC equivalent for {enc.codec}")
    e, notes = _apply_nvenc(enc, codec)
    if e.pix_fmt != {"yuv420p10le": "p010le", "yuv444p10le": "yuv444p16le"}.get(enc.pix_fmt, enc.pix_fmt):
        return cpu(f"NVENC cannot keep pixel format '{enc.pix_fmt}' with {codec}")
    ok, err = probe_encoder(codec, e.pix_fmt, e.lossless)
    if not ok:
        return cpu(f"{codec} failed its initialisation test: {err}")
    rec.update(used_backend="nvenc", effective_codec=codec, effective_pix_fmt=e.pix_fmt, adjustments=notes,
               auto_reason=f"{codec} verified for {e.pix_fmt} {'lossless' if e.lossless else 'lossy'}; equivalent "
                           f"quality class to {enc.codec}")
    return e, rec


CPU_BOUND_OPERATIONS = [
    "decoding source frames into NumPy (PyAV/libav, CPU)",
    "oscillator evaluation and per-pixel modulation (NumPy, row-stripe threads)",
    "visual-preservation limits, perceptual dE constraint, gamut protection (NumPy/SciPy)",
    "flash-safety analysis (NumPy)",
    "RGB->YCbCr conversion and chroma subsampling before NVENC (FFmpeg swscale, CPU)",
    "post-export decoding and verification: probe read-outs, spectra, SSIM/PSNR/dE (NumPy/SciPy)",
    "Blind Recognition Lab feature extraction and background synthesis (NumPy/SciPy)",
]
