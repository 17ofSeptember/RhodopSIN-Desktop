import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rhodopsin.core import synthetic  # noqa: E402
from rhodopsin.core.config import ExperimentProfile, Oscillator, Region  # noqa: E402

W, H, FPS, DUR = 160, 90, "30", 4.0


@pytest.fixture(scope="session")
def videos(tmp_path_factory):
    d = tmp_path_factory.mktemp("synthetic")
    v = {
        "flat": synthetic.generate("flat", d / "flat.mkv", W, H, FPS, DUR),
        "motion": synthetic.generate("motion", d / "motion.mkv", W, H, FPS, DUR, audio=True),
        "bars": synthetic.generate("bars", d / "bars.mkv", W, H, FPS, DUR),
        "cuts": synthetic.generate("scene_cuts", d / "cuts.mkv", W, H, FPS, DUR, cut_every=1.0),
        "flat60": synthetic.generate("flat", d / "flat60.mkv", W, H, "60", 3.0),
    }
    return v


def make_profile(src, tmp_path, oscillators, **kw) -> ExperimentProfile:
    p = ExperimentProfile(name=kw.pop("name", "test"), source_path=str(src), output_dir=str(tmp_path / "exp"))
    p.oscillators = oscillators
    p.regions = kw.pop("regions", [Region()])
    p.safety.min_fade_s = kw.pop("min_fade_s", 0.0)
    p.safety.gradual_transitions = kw.pop("gradual", False)
    # tests isolate the stage under test: preservation off unless requested
    pres = kw.pop("preservation", False)
    if not pres:
        pp = p.preservation
        pp.adaptive_limit = pp.highlight_shadow_protection = pp.perceptual_constraint = False
        pp.scene_change_detection = pp.texture_masking = False
    for k, v in kw.items():
        obj, attr = k.split("__") if "__" in k else (None, k)
        setattr(getattr(p, obj) if obj else p, attr, v)
    return p


def osc(id="o1", **kw) -> Oscillator:
    return Oscillator(id=id, **kw)
