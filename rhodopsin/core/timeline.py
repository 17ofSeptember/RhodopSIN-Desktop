"""Output timeline planning and source-frame sampling.

The output is always constant-frame-rate.  Output frame n is presented at
t_n = n / fps on the output timeline and shows source time s_n = start + t_n.
The source frame used for s_n is chosen by the frame-selection policy:

* hold    - the most recent source frame with pts <= s_n (what a player shows)
* nearest - the source frame whose pts is closest to s_n
* blend   - linear interpolation between the bracketing source frames
            (alters image content; recorded as such)

The same plan is used for the reference during verification, so the
reference and processed frames always correspond to identical timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterator

import av
import numpy as np

from .config import EncodingSettings, TimelineSettings, parse_fps
from .media import VideoInfo, frame_to_rgb


@dataclass
class OutputPlan:
    fps: Fraction
    n_frames: int
    times: np.ndarray            # output presentation timestamps (s)
    source_times: np.ndarray     # source-relative times shown (s)
    index_a: np.ndarray
    index_b: np.ndarray
    weight_b: np.ndarray         # blend weight of frame b
    width: int
    height: int
    start: float
    end: float
    policy: str
    duplicated_source_frames: int
    dropped_source_frames: int

    @property
    def duration(self) -> float:
        return self.n_frames / float(self.fps)

    def to_dict(self) -> dict:
        return {
            "fps": f"{self.fps.numerator}/{self.fps.denominator}",
            "fps_float": float(self.fps),
            "n_frames": self.n_frames,
            "duration_s": self.duration,
            "width": self.width,
            "height": self.height,
            "source_start_s": self.start,
            "source_end_s": self.end,
            "frame_selection": self.policy,
            "duplicated_source_frames": self.duplicated_source_frames,
            "dropped_source_frames": self.dropped_source_frames,
        }


def _even(x: int) -> int:
    return max(2, int(round(x / 2)) * 2)


def plan_output(info: VideoInfo, tl: TimelineSettings, enc: EncodingSettings) -> OutputPlan:
    fps = parse_fps(tl.output_fps, info.fps)
    if fps <= 0:
        raise ValueError("Output frame rate must be positive")
    start = max(0.0, float(tl.start or 0.0))
    end = float(tl.end) if tl.end is not None else info.duration
    end = min(end, info.duration)
    if end <= start:
        raise ValueError(f"Empty timeline range: start={start}, end={end}")
    period = fps.denominator / fps.numerator
    n = int(np.floor((end - start) / period + 1e-6))
    n = max(n, 1)
    times = np.arange(n, dtype=np.float64) * period
    st = start + times
    ts = np.asarray(info.timestamps, dtype=np.float64)
    min_dt = float(np.min(np.diff(ts))) if len(ts) > 1 else period
    eps = 0.1 * min(min_dt, period)
    a = np.clip(np.searchsorted(ts, st + eps, side="right") - 1, 0, len(ts) - 1)
    b = np.clip(a + 1, 0, len(ts) - 1)
    w = np.zeros(n)
    if tl.frame_selection == "nearest":
        choose_b = (b != a) & (np.abs(ts[b] - st) < np.abs(ts[a] - st))
        a = np.where(choose_b, b, a)
        b = a.copy()
    elif tl.frame_selection == "blend":
        span = ts[b] - ts[a]
        w = np.where(span > 0, np.clip((st - ts[a]) / np.where(span > 0, span, 1), 0, 1), 0.0)
        w[w < 1e-6] = 0.0
    else:
        b = a.copy()
    used = np.unique(a)
    in_range = (ts >= start - eps) & (ts < end - eps)
    dropped = int(np.sum(in_range) - np.sum(np.isin(np.nonzero(in_range)[0], used)))
    counts = np.bincount(a, minlength=len(ts))
    duplicated = int(np.sum(np.maximum(counts - 1, 0)))
    width = _even(enc.width) if enc.width else _even(info.width)
    height = _even(enc.height) if enc.height else _even(info.height)
    return OutputPlan(fps, n, times, st, a.astype(np.int64), b.astype(np.int64), w, width, height,
                      start, end, tl.frame_selection, duplicated, max(dropped, 0))


def nearest_index(ts: np.ndarray, t: float) -> int:
    """Index of the timestamp closest to t (ts sorted ascending)."""
    k = int(np.searchsorted(ts, t))
    if k <= 0:
        return 0
    if k >= len(ts):
        return len(ts) - 1
    return k if abs(ts[k] - t) < abs(ts[k - 1] - t) else k - 1


class SourceSampler:
    """Yields (n, float32 RGB frame) for every output frame of a plan, decoding sequentially."""

    def __init__(self, info: VideoInfo, plan: OutputPlan, bit_depth: int = 8):
        self.info, self.plan, self.bit_depth = info, plan, bit_depth
        self.ts = np.asarray(info.timestamps)

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        plan = self.plan
        cache: dict[int, np.ndarray] = {}
        with av.open(self.info.path) as c:
            vs = c.streams.video[0]
            vs.thread_type = "AUTO"
            tb = vs.time_base
            first = int(plan.index_a[0])
            if first > 0:
                target = self.ts[first] + self.info.start_time
                c.seek(int(target / float(tb)), stream=vs, backward=True, any_frame=False)
            dec = c.decode(vs)
            last_idx = -1

            def decode_until(idx: int) -> None:
                nonlocal last_idx
                while last_idx < idx:
                    try:
                        fr = next(dec)
                    except StopIteration:
                        return
                    if fr.pts is None:
                        continue
                    t = float(fr.pts * tb) - self.info.start_time
                    k = nearest_index(self.ts, t)
                    if k <= last_idx:
                        continue
                    last_idx = k
                    if k >= first - 1:
                        cache[k] = frame_to_rgb(fr, plan.width, plan.height, self.bit_depth)

            for n in range(plan.n_frames):
                ia, ib, wb = int(plan.index_a[n]), int(plan.index_b[n]), float(plan.weight_b[n])
                need = ib if wb > 0 else ia
                decode_until(need)
                fa = cache.get(ia)
                if fa is None:
                    # fall back to the closest decoded frame (should not happen for valid files)
                    keys = sorted(cache)
                    fa = cache[max([k for k in keys if k <= ia], default=keys[0])] if keys else \
                        np.zeros((plan.height, plan.width, 3), np.float32)
                if wb > 0 and ib in cache:
                    frame = (1.0 - wb) * fa + wb * cache[ib]
                    q = 65535.0 if self.bit_depth > 8 else 255.0
                    frame = (np.rint(frame * q) / q).astype(np.float32)
                else:
                    frame = fa
                # drop frames that can no longer be needed
                for k in [k for k in cache if k < ia]:
                    del cache[k]
                yield n, frame
