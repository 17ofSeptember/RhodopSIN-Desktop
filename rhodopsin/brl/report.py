"""Results reports for Blind Recognition experiments (JSON, CSV, self-contained HTML)."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path

from ..branding import BRAND_CSS, html_brand
from ..core.report import CSS
from ..core.verification import _clean


def _bar_svg(rows: list[tuple[str, float | None, float | None, float | None]], title: str, width=760, height=240,
             ref: float | None = None, ref_label: str = "") -> str:
    """Horizontal-axis bar chart with 95% CI whiskers. rows: (label, value, lo, hi) in 0..1."""
    ml, mr, mt, mb = 60, 16, 30, 46
    pw, ph = width - ml - mr, height - mt - mb
    n = max(1, len(rows))
    bw = pw / n * 0.55
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" class="plot">',
           f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" class="pbg"/>',
           f'<text x="{ml}" y="18" class="ptitle">{html.escape(title)}</text>']
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        y = mt + ph - v * ph
        out.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml + pw}" y2="{y:.1f}" class="grid"/>'
                   f'<text x="{ml - 6}" y="{y + 4:.1f}" class="tick" text-anchor="end">{v:.2f}</text>')
    if ref is not None:
        y = mt + ph - ref * ph
        out.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml + pw}" y2="{y:.1f}" class="vline"/>'
                   f'<text x="{ml + pw - 4}" y="{y - 4:.1f}" class="vlab" text-anchor="end">{html.escape(ref_label)}</text>')
    cols = ["#4fc3f7", "#90a4ae", "#ffb74d", "#81c784", "#ba68c8"]
    for i, (lab, v, lo, hi) in enumerate(rows):
        cx = ml + (i + 0.5) * pw / n
        if v is not None:
            y = mt + ph - v * ph
            out.append(f'<rect x="{cx - bw / 2:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{mt + ph - y:.1f}" '
                       f'fill="{cols[i % len(cols)]}" opacity="0.85"/>')
            if lo is not None and hi is not None:
                y0, y1 = mt + ph - lo * ph, mt + ph - hi * ph
                out.append(f'<line x1="{cx:.1f}" y1="{y0:.1f}" x2="{cx:.1f}" y2="{y1:.1f}" stroke="#d6dde6"/>'
                           f'<line x1="{cx - 6:.1f}" y1="{y0:.1f}" x2="{cx + 6:.1f}" y2="{y0:.1f}" stroke="#d6dde6"/>'
                           f'<line x1="{cx - 6:.1f}" y1="{y1:.1f}" x2="{cx + 6:.1f}" y2="{y1:.1f}" stroke="#d6dde6"/>')
            out.append(f'<text x="{cx:.1f}" y="{y - 4:.1f}" class="tick" text-anchor="middle">{v:.2f}</text>')
        out.append(f'<text x="{cx:.1f}" y="{mt + ph + 16}" class="axl" text-anchor="middle">{html.escape(lab)}</text>')
    out.append("</svg>")
    return "".join(out)


def _fmt(v):
    if v is None:
        return "NA"
    if isinstance(v, float):
        return f"{v:.4g}"
    return html.escape(str(v))


def write_results(exp, res: dict) -> dict:
    from .experiment import BRLExperiment, _ts
    stamp = _ts()
    d = exp.dir / "results"
    files = {}
    pj = BRLExperiment._unique(d / f"results_{stamp}.json")
    pj.write_text(json.dumps(_clean(res), indent=2, ensure_ascii=False), encoding="utf-8")
    files["json"] = str(pj)
    pc = BRLExperiment._unique(d / f"trials_scored_{stamp}.csv")
    rows = res["trial_rows"]
    if rows:
        with open(pc, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: ("NA" if v is None else v) for k, v in r.items()})
        files["csv"] = str(pc)
    ph = BRLExperiment._unique(d / f"results_{stamp}.html")
    ph.write_text(_html(exp, res), encoding="utf-8")
    files["html"] = str(ph)
    return files


def _html(exp, r: dict) -> str:
    c = r["confirmatory"]
    parts = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
             f"content='width=device-width,initial-scale=1'><title>Blind Recognition Results {html.escape(r['experiment_id'])}</title>"
             f"<style>{CSS}{BRAND_CSS}</style></head><body><main>",
             html_brand("Blind Recognition Laboratory: results",
                        f"<div class='muted'>Experiment <code>{html.escape(r['experiment_id'])}</code> &middot; design hash "
                        f"<code>{html.escape(str(exp.manifest.get('design_hash', ''))[:16])}</code></div>")]
    parts.append("<h2>Prespecified principal test</h2><div class='panel'>"
                 f"<b>{html.escape(c['status'].upper())}</b> &middot; {html.escape(str(c.get('test_description')))}<br>"
                 f"Metric: {html.escape(str(c.get('metric_description')))} &middot; alpha {c['alpha']}<br>"
                 f"Statistic: {_fmt(c.get('statistic'))} &middot; p = {_fmt(c.get('p_value'))}"
                 f"{' &middot; encoded mean ' + _fmt(c.get('encoded_mean')) + ' vs control mean ' + _fmt(c.get('control_mean')) if c.get('encoded_mean') is not None else ''}"
                 f"<p>{html.escape(c['decision'])}</p>"
                 f"<div class='muted'>Plan fixed before testing: {c['plan_fixed_before_testing']}</div></div>")
    co = r["counts"]
    parts.append("<h2>Counts</h2><table>" + "".join(f"<tr><th>{html.escape(k)}</th><td>{_fmt(v)}</td></tr>" for k, v in co.items())
                 + "</table>")
    bc = r["by_condition"]
    bars = [(k, v["exact_or_stem"]["rate"], *v["exact_or_stem"]["ci95"]) for k, v in bc.items()]
    fm = r["false_match_rate"]
    parts.append(_bar_svg(bars, "Exact-or-stem match rate by condition (95% Wilson CI)", ref=fm["rate"],
                          ref_label=f"mismatched-pair rate {fm['rate']:.3f}" if fm["rate"] is not None else ""))
    bars = [(k, v["related_any"]["rate"], *v["related_any"]["ci95"]) for k, v in bc.items()]
    parts.append(_bar_svg(bars, "Exact, stem or related-term match rate by condition (95% Wilson CI)"))
    parts.append("<h2>By condition</h2><table><tr><th>Condition</th><th>n</th><th>Exact</th><th>Exact/stem</th><th>Related (any)</th>"
                 "<th>Phonetic</th><th>Orthographic</th><th>Mean level</th><th>Nothing specific</th><th>Mean confidence</th></tr>")
    for k, v in bc.items():
        def rr(x):
            return f"{x['rate']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]" if x["rate"] is not None else "NA"
        parts.append(f"<tr><td>{html.escape(v['label'])}</td><td>{v['n']}</td><td>{rr(v['exact'])}</td><td>{rr(v['exact_or_stem'])}</td>"
                     f"<td>{rr(v['related_any'])}</td><td>{rr(v['phonetic'])}</td><td>{rr(v['orthographic_match'])}</td>"
                     f"<td>{v['mean_level']:.3f}</td><td>{rr(v['nothing_specific'])}</td><td>{_fmt(v['confidence']['mean'])}</td></tr>")
    parts.append("</table>")
    parts.append("<h2>False matches and controls</h2><table>"
                 f"<tr><th>Mismatched-pair rate ({html.escape(fm['metric'])})</th><td>{_fmt(fm['rate'])} "
                 f"[{_fmt(fm['ci95'][0])}, {_fmt(fm['ci95'][1])}] (n = {fm['n']})</td></tr>"
                 f"<tr><th>Control trials vs nominal targets</th><td>{_fmt(r['control_nominal_rate']['rate'])} "
                 f"(n = {r['control_nominal_rate']['n']})</td></tr></table>")
    ps = r.get("physical_signal") or {}
    parts.append("<h2>Physical signal (stimulus verification)</h2><p class='muted'>Ideal-observer identification of the "
                 f"target from the decoded stimulus pixels: {_fmt(ps.get('correct'))}/{_fmt(ps.get('encoded_stimuli'))} "
                 f"(chance {_fmt(ps.get('chance'))}). This measures whether target information is physically present in the "
                 "video, not whether it was perceived.</p>")
    ex = r["exploratory"]
    parts.append("<h2>Exploratory analyses (not confirmatory)</h2><table>")
    for k, v in ex.items():
        parts.append(f"<tr><th>{html.escape(k)}</th><td><code>{html.escape(json.dumps(_clean(v))[:600])}</code></td></tr>")
    parts.append("</table>")
    s = r["sample_size"]
    parts.append("<h2>Sample size</h2><table>" + "".join(f"<tr><th>{html.escape(k)}</th><td>{_fmt(v)}</td></tr>" for k, v in s.items())
                 + "</table>")
    parts.append("<h2>Scoring method</h2><table>" + "".join(
        f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v)) if k != 'documentation' else '<pre>' + html.escape(str(v)) + '</pre>'}</td></tr>"
        for k, v in r["scoring_method"].items()) + "</table>")
    parts.append("<h2>Cautions</h2><ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in r["cautions"]) + "</ul>")
    parts.append("</main></body></html>")
    return "".join(parts)
