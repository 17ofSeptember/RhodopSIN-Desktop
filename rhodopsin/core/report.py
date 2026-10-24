"""Experiment reports: frame-level CSV, summary CSV, JSON and self-contained HTML."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path

import numpy as np

from . import spectral as sp
from .config import target_to_component
from ..branding import BRAND_CSS, html_brand
from .svgplot import line_plot

NA = "NA"


def _f(v, fmt="{:.9g}"):
    if v is None:
        return NA
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(fv):
        return NA
    return fmt.format(fv)


# --------------------------------------------------------------------------
# Frame-level CSV
# --------------------------------------------------------------------------

FRAME_COLUMN_DOC = {
    "frame_index": "Output frame number (0-based).",
    "timestamp": "Output presentation timestamp in seconds (n / fps).",
    "source_time": "Source-relative time shown in this frame.",
    "target_frequency": "Instantaneous frequency (Hz) of the primary oscillator.",
    "target_amplitude": "Amplitude x envelope of the primary oscillator.",
    "target_phase": "Oscillator phase (deg, 0-360) of the primary oscillator.",
    "intended_modulation": "Mathematical M(t) of the primary oscillator (independent of video).",
    "applied_modulation": "Primary probe: read-out of the quantised frame sent to the encoder minus the source read-out.",
    "recovered_modulation": "Primary probe: read-out of the decoded export minus the reference read-out. NA = frame not matched.",
    "residual_error": "recovered_modulation - intended probe signal (raw, includes any DC offset). NA when recovery unavailable.",
    "<osc>.*": "Per-oscillator mathematical signal fields.",
    "<probe>.intended|applied|recovered|residual": "Per-probe (component @ region) signals in component units.",
    "retention": "applied_rms / requested_rms of the delta after preservation (1 = no reduction; NA = no modulation requested).",
    "psnr_db, ssim, ...": "Visual metrics for frames on the metrics stride; NA when not measured.",
}


def write_frames_csv(path: Path, plan, signals: dict, oscillators, probes, intended, applied, recovered,
                     present, stats_rows, visual_rows) -> None:
    osc_ids = list(signals)
    probe_ids = [p.id for p in probes]
    primary_osc = next((o for o in oscillators if o.combine == "add"), None)
    primary_probe = None
    if primary_osc is not None:
        pid = f"{target_to_component(primary_osc.target)}@{primary_osc.region}"
        primary_probe = probe_ids.index(pid) if pid in probe_ids else None
    vis = {r.frame_index: r for r in visual_rows}
    hdr = ["frame_index", "timestamp", "source_time", "target_frequency", "target_amplitude", "target_phase",
           "intended_modulation", "applied_modulation", "recovered_modulation", "residual_error"]
    for k in osc_ids:
        hdr += [f"{k}.target_frequency", f"{k}.target_amplitude", f"{k}.target_phase", f"{k}.intended_modulation"]
    for p in probe_ids:
        hdr += [f"{p}.intended", f"{p}.applied", f"{p}.recovered", f"{p}.residual"]
    hdr += ["retention", "scene_cut", "amp_limited_fraction", "perceptual_limited_fraction", "gamut_limited_fraction",
            "frame_safety_scale", "psnr_db", "ssim", "mean_abs_dev", "max_abs_dev", "mean_delta_e_ok", "mean_delta_e2000"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(hdr)
        for i in range(plan.n_frames):
            row = [i, f"{plan.times[i]:.9f}", f"{plan.source_times[i]:.9f}"]
            if primary_osc is not None:
                s = signals[primary_osc.id]
                row += [_f(s.inst_freq[i]), _f(s.amplitude * s.gain[i]), _f((s.phase_cycles[i] % 1) * 360, "{:.6f}"),
                        _f(s.value[i])]
                if primary_probe is not None:
                    j = primary_probe
                    rec = recovered[i, j] if present[i] else np.nan
                    row += [_f(applied[i, j]), _f(rec), _f(rec - intended[i, j])]
                else:
                    row += [NA, NA, NA]
            else:
                row += [NA] * 7
            for k in osc_ids:
                s = signals[k]
                row += [_f(s.inst_freq[i]), _f(s.amplitude * s.gain[i]), _f((s.phase_cycles[i] % 1) * 360, "{:.6f}"),
                        _f(s.value[i])]
            for j in range(len(probe_ids)):
                rec = recovered[i, j] if present[i] else np.nan
                row += [_f(intended[i, j]), _f(applied[i, j]), _f(rec), _f(rec - intended[i, j])]
            st = stats_rows[i] if i < len(stats_rows) else None
            if st is not None:
                row += [_f(st.retention) if st.requested_rms > 0 else NA, int(st.scene_cut), _f(st.amp_limited_fraction),
                        _f(st.perceptual_limited_fraction), _f(st.gamut_limited_fraction),
                        _f(min(st.brightness_scale, st.contrast_scale, st.saturation_scale))]
            else:
                row += [NA] * 6
            v = vis.get(i)
            if v is not None:
                row += [_f(v.psnr_db), _f(v.ssim), _f(v.mean_abs_dev), _f(v.max_abs_dev), _f(v.mean_delta_e_ok),
                        _f(v.mean_delta_e2000)]
            else:
                row += [NA] * 6
            w.writerow(row)
    Path(str(path).replace(".csv", "_columns.json")).write_text(json.dumps(FRAME_COLUMN_DOC, indent=2))


def write_summary_csv(path: Path, summary: dict) -> None:
    ver = summary.get("verification", {})
    cols = ["experiment_id", "oscillator", "probe", "status", "requested_frequency_hz", "recovered_frequency_hz",
            "frequency_uncertainty_hz", "frequency_deviation_hz", "expected_amplitude", "recovered_amplitude",
            "amplitude_error", "phase_deviation_deg", "phase_track_std_deg", "gain_applied_vs_intended",
            "gain_recovered_vs_applied", "thd_recovered", "thd_intended", "signal_to_background_db",
            "signal_to_noise_floor_db", "spectral_leakage", "z", "integrity_aggregate"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols + [f"score.{k}" for k in ver.get("integrity_weights", {})])
        for o in ver.get("oscillators", []):
            row = [summary.get("experiment_id"), o.get("oscillator")] + [
                _f(o.get(c)) if isinstance(o.get(c), (int, float)) or o.get(c) is None else o.get(c) for c in cols[2:]]
            row += [_f((o.get("integrity") or {}).get(k)) for k in ver.get("integrity_weights", {})]
            w.writerow(row)


# --------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------

CSS = """
:root{--bg:#0f1216;--panel:#161b22;--line:#2a313b;--text:#d6dde6;--muted:#8b96a5;--accent:#4fc3f7;
--ok:#66bb6a;--warn:#ffb74d;--bad:#ef5350;--info:#90a4ae}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 "Segoe UI",system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:22px;margin:0 0 4px;letter-spacing:.5px}h2{font-size:16px;margin:28px 0 10px;color:var(--accent);
border-bottom:1px solid var(--line);padding-bottom:4px;text-transform:uppercase;letter-spacing:1px}
h3{font-size:14px;margin:18px 0 6px}.muted{color:var(--muted)}
table{border-collapse:collapse;width:100%;margin:6px 0 12px;font-size:12.5px}
th,td{border:1px solid var(--line);padding:4px 7px;text-align:left;vertical-align:top}
th{background:#1c232c;color:var(--muted);font-weight:600}
td.num{text-align:right;font-variant-numeric:tabular-nums;font-family:Consolas,monospace}
.badge{display:inline-block;padding:2px 9px;border-radius:3px;font-weight:700;font-size:12px;letter-spacing:.5px}
.VERIFIED{background:#1b3a1f;color:var(--ok)}.DEGRADED,.ALIASED{background:#3a2e14;color:var(--warn)}
.FAILED,.NOT_DETECTED{background:#3a1717;color:var(--bad)}.INCONCLUSIVE,.NOT_EXPECTED,.CONTROL{background:#22282f;color:var(--info)}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:12px 14px;margin:10px 0}
ul{margin:4px 0 8px 18px;padding:0}li{margin:2px 0}
.sev-error,.sev-hazard{color:var(--bad)}.sev-warning{color:var(--warn)}.sev-info{color:var(--info)}
svg.plot{width:100%;height:auto;background:var(--panel);border:1px solid var(--line);border-radius:4px;margin:6px 0}
svg .pbg{fill:#11161c}svg .grid{stroke:#262d36;stroke-width:1}svg .tick,svg .leg,svg .axl,svg .vlab{fill:#8b96a5;font:10.5px sans-serif}
svg .ptitle{fill:#d6dde6;font:600 12px sans-serif}svg .vline{stroke:#ef5350;stroke-dasharray:3,3}
code{font-family:Consolas,monospace;font-size:12px;color:#c5e1a5}
@media print{body{background:#fff;color:#000}.panel,svg.plot{background:#fff}}
"""


def _badge(status: str) -> str:
    cls = status.split(" ")[0].replace("-", "_")
    if status.startswith("NOT DETECTED"):
        cls = "NOT_DETECTED"
    if status.startswith("NOT EXPECTED"):
        cls = "NOT_EXPECTED"
    return f'<span class="badge {html.escape(cls)}">{html.escape(status)}</span>'


def _kv_table(d: dict, keys: list[str] | None = None) -> str:
    rows = []
    for k in keys or list(d):
        if k not in d:
            continue
        v = d[k]
        if isinstance(v, float):
            v = f"{v:.6g}"
        elif isinstance(v, (dict, list)):
            v = html.escape(json.dumps(v))[:400]
        rows.append(f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v)) if not isinstance(v, str) else v}</td></tr>")
    return "<table>" + "".join(rows) + "</table>"


def _num(v, fmt="{:.5g}"):
    if v is None:
        return '<td class="num">NA</td>'
    if isinstance(v, (int, float)):
        return f'<td class="num">{fmt.format(v)}</td>'
    return f"<td>{html.escape(str(v))}</td>"


def write_html_report(path: Path, s: dict, npz_path: Path | None = None) -> None:
    ver = s.get("verification", {})
    cfg = s.get("configuration", {})
    parts = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>RhodopSIN Report {html.escape(str(s.get('experiment_id')))}</title><style>{CSS}{BRAND_CSS}</style></head><body><main>"]
    parts.append(html_brand("Verification report",
                            f"<div class='muted'>{html.escape(str(s.get('name')))} &middot; "
                            f"<code>{html.escape(str(s.get('experiment_id')))}</code> &middot; completed "
                            f"{html.escape(str(s.get('completed')))} &middot; {s.get('processing_seconds')} s</div>"))
    agg = ver.get("integrity_aggregate_mean")
    agg_txt = "NA" if agg is None else f"{agg:.1f} / 100"
    parts.append(f"<div class='panel'><b>Overall verification status:</b> {_badge(ver.get('overall_status', '?'))}"
                 f"<div class='muted' style='margin-top:6px'>Mean integrity aggregate: {agg_txt}"
                 f" &middot; Frame-timing score {ver.get('frame_timing_score') or 0:.1f}</div></div>")

    if ver.get("notes"):
        parts.append("<div class='muted'>" + " ".join(html.escape(n) for n in ver["notes"]) + "</div>")
    # anomalies
    an = ver.get("anomalies", []) + [e for e in s.get("events", []) if "WARNING" in e or "SAFETY" in e]
    if an:
        parts.append("<h2>Detected limitations and anomalies</h2><ul>" + "".join(f"<li>{html.escape(a)}</li>" for a in an) + "</ul>")

    # oscillators
    parts.append("<h2>Intended versus recovered (per oscillator)</h2><table><tr><th>Osc</th><th>Probe</th><th>Status</th>"
                 "<th>Requested f</th><th>Recovered f</th><th>&Delta;f</th><th>Exp. amp</th><th>Rec. amp</th><th>Amp err</th>"
                 "<th>&Delta;&phi; (deg)</th><th>&sigma;&phi;</th><th>Applied gain</th><th>Codec gain</th><th>THD rec/int</th>"
                 "<th>SBR dB</th><th>z</th><th>Integrity</th></tr>")
    for o in ver.get("oscillators", []):
        thd = (f"{o['thd_recovered']:.3f}/{o['thd_intended']:.3f}" if o.get("thd_recovered") is not None
               and o.get("thd_intended") is not None else "NA")
        parts.append("<tr>" + f"<td>{html.escape(str(o.get('oscillator')))}</td><td>{html.escape(str(o.get('probe')))}</td>"
                     f"<td>{_badge(o.get('status', '?'))}</td>" + _num(o.get("requested_frequency_hz")) +
                     f"<td class='num'>{html.escape(str(o.get('recovered_frequency_text') or 'NA'))}</td>" +
                     _num(o.get("frequency_deviation_hz")) + _num(o.get("expected_amplitude")) +
                     _num(o.get("recovered_amplitude")) + _num(o.get("amplitude_error"), "{:+.2%}") +
                     _num(o.get("phase_deviation_deg"), "{:+.2f}") + _num(o.get("phase_track_std_deg"), "{:.2f}") +
                     _num(o.get("gain_applied_vs_intended"), "{:.4f}") + _num(o.get("gain_recovered_vs_applied"), "{:.4f}") +
                     f"<td class='num'>{thd}</td>" + _num(o.get("signal_to_background_db"), "{:.1f}") +
                     _num(o.get("z"), "{:.1f}") + _num(o.get("integrity_aggregate"), "{:.1f}") + "</tr>")
    parts.append("</table>")
    for o in ver.get("oscillators", []):
        if o.get("causes"):
            parts.append(f"<div class='muted'>{html.escape(str(o['oscillator']))}: " + "; ".join(html.escape(c) for c in o["causes"]) + "</div>")

    # integrity breakdown
    weights = ver.get("integrity_weights", {})
    parts.append("<h2>Signal integrity (individual measurements)</h2><table><tr><th>Oscillator</th>" +
                 "".join(f"<th>{html.escape(k.replace('_', ' '))}<br><span class='muted'>w={w}</span></th>" for k, w in weights.items()) +
                 "<th>Aggregate</th></tr>")
    for o in ver.get("oscillators", []):
        sc = o.get("integrity") or {}
        parts.append(f"<tr><td>{html.escape(str(o.get('oscillator')))}</td>" + "".join(_num(sc.get(k), "{:.1f}") for k in weights) +
                     _num(o.get("integrity_aggregate"), "{:.1f}") + "</tr>")
    parts.append("</table><details><summary class='muted'>Score formulas</summary><table>" +
                 "".join(f"<tr><th>{html.escape(k)}</th><td><code>{html.escape(v)}</code></td></tr>"
                         for k, v in ver.get("integrity_formulas", {}).items()) + "</table></details>")

    # plots
    if npz_path is not None and Path(npz_path).exists():
        try:
            parts.append(_plots(npz_path, ver, s))
        except Exception as exc:  # pragma: no cover - report must still be written
            parts.append(f"<p class='sev-error'>Plot generation failed: {html.escape(str(exc))}</p>")

    # probes
    parts.append("<h2>Probe measurements</h2><table><tr><th>Probe</th><th>Intended RMS</th><th>Applied RMS</th><th>Recovered RMS</th>"
                 "<th>Corr(int,rec)</th><th>Residual RMS (norm)</th><th>Compression dev.</th><th>Preservation dev.</th><th>SNR dB</th>"
                 "<th>Unexpected peaks</th></tr>")
    for p in ver.get("probes", []):
        parts.append(f"<tr><td>{html.escape(p['description'])}</td>" + _num(p.get("intended_rms")) + _num(p.get("applied_rms")) +
                     _num(p.get("recovered_rms")) + _num(p.get("correlation_intended_recovered"), "{:.4f}") +
                     _num(p.get("residual_rms_normalised"), "{:.4f}") + _num(p.get("compression_deviation_normalised"), "{:.4f}") +
                     _num(p.get("preservation_deviation_normalised"), "{:.4f}") + _num(p.get("snr_db"), "{:.1f}") +
                     f"<td>{len(p.get('unexpected_components', []))}</td></tr>")
    parts.append("</table>")

    # visual preservation
    vm = s.get("visual_metrics", {})
    parts.append("<h2>Visual preservation</h2><div class='panel'>" + _kv_table(vm) + "</div>")
    parts.append("<h3>Preservation engine</h3>" + _kv_table(s.get("preservation", {})))

    # sampling + safety
    smp = s.get("sampling", {})
    parts.append(f"<h2>Temporal sampling</h2><div class='muted'>Output {smp.get('fps')} FPS &middot; Nyquist {smp.get('nyquist')} Hz "
                 f"&middot; display {smp.get('display_hz')} Hz &middot; resolution 1/T = {smp.get('frequency_resolution', 0):.4g} Hz</div><ul>" +
                 "".join(f"<li class='sev-{m['severity']}'>[{m['severity']}] {html.escape(m['oscillator'])}: {html.escape(m['text'])}</li>"
                         for m in smp.get("messages", [])) + "</ul>")
    if smp.get("recommendations"):
        parts.append("<table><tr><th>Recommended FPS</th><th>Samples/cycle</th><th>Quality</th><th>Display compatible</th></tr>" +
                     "".join(f"<tr><td>{r['fps']}</td><td>{r['samples_per_cycle']}</td><td>{r['quality']}</td><td>{r['display_compatible']}</td></tr>"
                             for r in smp["recommendations"]) + "</table>")
    saf = s.get("safety", {})
    parts.append("<h2>Safety</h2><div class='panel'><b>Notice.</b> " + html.escape(saf.get("notice", "")) + "</div><ul>" +
                 "".join(f"<li class='sev-{i['severity']}'>[{i['severity']}] {html.escape(i['oscillator'])}: {html.escape(i['text'])}</li>"
                         for i in saf.get("configuration", {}).get("issues", [])) + "</ul>" +
                 "<h3>Flash analysis of processed output</h3>" + _kv_table(saf.get("flash_analysis", {})))

    ext = s.get("external_measurement")
    if ext:
        parts.append("<h2>External optical measurement (layer 3)</h2>")
        if ext.get("error"):
            parts.append(f"<p class='sev-error'>{html.escape(str(ext['error']))}</p>")
        else:
            parts.append(_kv_table(ext, ["measurement_file", "measurement_rate_hz", "measurement_duration_s", "probe",
                                         "estimated_lag_s", "correlation_measured_vs_recovered",
                                         "linear_gain_measured_per_recovered_unit", "display_model"]))
            rows = "".join(f"<tr><td>{fc['target_hz']:g}</td>" + _num(fc.get("measured_peak_hz")) + _num(fc.get("recovered_peak_hz"))
                           + _num(fc.get("intended_peak_hz")) + _num(fc.get("measured_deviation_hz")) + "</tr>"
                           for fc in ext.get("frequency_comparison", []))
            parts.append("<table><tr><th>Target Hz</th><th>Measured peak</th><th>Recovered peak</th><th>Intended peak</th>"
                         f"<th>Measured deviation</th></tr>{rows}</table><p class='muted'>{html.escape(ext.get('caveat', ''))}</p>")
    # config
    parts.append("<h2>Configuration</h2><h3>Oscillators</h3><table><tr><th>ID</th><th>Preset</th><th>Waveform</th><th>Mode</th>"
                 "<th>f (Hz)</th><th>A</th><th>&phi;</th><th>Target</th><th>Region</th><th>Combine</th><th>Window</th><th>Fades</th></tr>")
    for o in cfg.get("oscillators", []):
        if not o.get("enabled", True):
            continue
        parts.append(f"<tr><td>{html.escape(o['id'])}</td><td>{o['preset']}</td><td>{o['waveform']}</td><td>{o['frequency_mode']}</td>"
                     f"<td class='num'>{o['frequency']:.6g}</td><td class='num'>{o['amplitude']:.5g}</td><td class='num'>{o['phase_deg']:g}</td>"
                     f"<td>{o['target']}</td><td>{o['region']}</td><td>{o['combine']}</td><td>{o['start_time']}&ndash;{o['end_time']}</td>"
                     f"<td>{o['fade_in']}/{o['fade_out']} {o['fade_shape']}</td></tr>")
    parts.append("</table>")
    parts.append("<h3>Input</h3>" + _kv_table(s.get("input", {}), ["path", "width", "height", "fps", "duration", "frame_count", "codec",
                                                                    "pix_fmt", "bit_depth", "color_space", "is_vfr", "has_audio", "audio_codec"]))
    out = s.get("output", {})
    parts.append("<h3>Output</h3>" + _kv_table({**out.get("plan", {}), "file": out.get("path"), "control": out.get("control"),
                                               "codec": out.get("encoding", {}).get("codec"), "pix_fmt": out.get("encoding", {}).get("pix_fmt"),
                                               "container": out.get("encoding", {}).get("container")}))
    parts.append("<h3>Timing</h3>" + _kv_table(s.get("timing", {})))
    if ver.get("audio"):
        parts.append("<h3>Audio</h3>" + _kv_table(ver["audio"]))
    parts.append("<h3>Software</h3>" + _kv_table(s.get("software", {})))
    parts.append("<details><summary class='muted'>Full configuration JSON</summary><pre><code>" +
                 html.escape(json.dumps(cfg, indent=2)) + "</code></pre></details>")
    parts.append("<p class='muted'>Measurement layers: (1) mathematically intended signal, (2) signal recovered from the encoded "
                 "video frames, (3) optical display output (only if an external measurement was imported). These are not "
                 "assumed to be identical.</p></main></body></html>")
    Path(path).write_text("".join(parts), encoding="utf-8")


def _plots(npz_path: Path, ver: dict, s: dict) -> str:
    d = np.load(npz_path, allow_pickle=True)
    t = d["times"]
    fs = float(ver.get("fps") or s.get("sampling", {}).get("fps"))
    pids = list(d["probe_ids"])
    win = ver.get("settings", {}).get("window", "hann")
    out = ["<h2>Time and frequency domain</h2>"]
    done = set()
    for o in ver.get("oscillators", []):
        pid = o.get("probe")
        if pid is None or pid in done or pid not in pids:
            continue
        done.add(pid)
        j = pids.index(pid)
        i_ = d["intended"][:, j]
        a_ = d["applied"][:, j]
        r_ = d["recovered"][:, j]
        b_ = d["background"][:, j]
        rr = np.where(np.isfinite(r_), r_, np.nan)
        res = rr - i_ - np.nanmean(rr - i_)
        span = min(t[-1], max(2.0, 6.0 / max(float(o.get("requested_frequency_hz") or 1) if isinstance(o.get("requested_frequency_hz"), (int, float)) else 1, 0.5)))
        t0 = float(t[len(t) // 3]) if t[-1] > span * 3 else 0.0
        xlim = (t0, min(t[-1], t0 + span))
        out.append(f"<h3>Probe {html.escape(pid)}</h3>")
        out.append(line_plot([
            {"label": "intended", "x": t, "y": i_, "color": "#90a4ae"},
            {"label": "applied (pre-encode)", "x": t, "y": a_, "color": "#ffb74d", "dash": True},
            {"label": "recovered (export)", "x": t, "y": rr - np.nanmean(rr - i_), "color": "#4fc3f7"},
            {"label": "residual", "x": t, "y": res, "color": "#e57373"},
        ], title=f"{pid}: intended / applied / recovered / residual (zoom {xlim[0]:.2f}-{xlim[1]:.2f} s)",
            xlabel="time (s)", ylabel="component delta", xlim=xlim))
        out.append(line_plot([
            {"label": "intended", "x": t, "y": i_, "color": "#90a4ae"},
            {"label": "recovered", "x": t, "y": rr - np.nanmean(rr - i_), "color": "#4fc3f7"},
        ], title=f"{pid}: full duration", xlabel="time (s)", ylabel="component delta"))
        ri = np.where(np.isfinite(rr), rr, 0)
        S_r = sp.amplitude_spectrum(ri, fs, win)
        S_i = sp.amplitude_spectrum(i_, fs, win)
        S_b = sp.amplitude_spectrum(b_, fs, win)
        vl = []
        rf = o.get("expected_sampled_frequency_hz")
        if isinstance(rf, (int, float)):
            vl.append((rf, f"{rf:g} Hz"))
        lo = max(1e-7, float(np.nanmax(S_r.amp)) * 1e-5)
        out.append(line_plot([
            {"label": "recovered", "x": S_r.freqs, "y": np.maximum(S_r.amp, lo), "color": "#4fc3f7"},
            {"label": "intended", "x": S_i.freqs, "y": np.maximum(S_i.amp, lo), "color": "#90a4ae", "dash": True},
            {"label": "background (content)", "x": S_b.freqs, "y": np.maximum(S_b.amp, lo), "color": "#81c784"},
        ], title=f"{pid}: amplitude spectrum ({win} window, resolution {fs / len(t):.4g} Hz)", xlabel="frequency (Hz)",
            ylabel="amplitude (log)", logy=True, vlines=vl, xlim=(0, fs / 2)))
        trk = o.get("phase_track")
        if trk and trk.get("t"):
            out.append(line_plot([{"label": "phase deviation", "x": trk["t"], "y": trk["deviation_deg"], "color": "#ba68c8"}],
                                 title=f"{pid}: windowed phase deviation (recovered - intended)", xlabel="time (s)",
                                 ylabel="deg", height=200))
    if "retention" in d and len(d["retention"]):
        out.append(line_plot([{"label": "retention", "x": t[:len(d["retention"])], "y": d["retention"], "color": "#ffb74d"}],
                             title="Preservation retention (applied / requested RMS delta)", xlabel="time (s)", ylabel="ratio",
                             height=180, ylim=(0, 1.05)))
    return "".join(out)
