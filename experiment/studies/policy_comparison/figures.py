"""Regenerate the policy-comparison figures from its saved sweep.

Two metrics, and only two: AIM's own workload error, and range query error
stratified by interval width.  Four arms, a 2x2 over privacy definition
(bounded / unbounded) and release (standard DP / policy-aware).

Colour encodes the privacy definition, dash encodes the arm, so the 2x2 reads
off the legend directly.

    python experiment/studies/policy_comparison/figures.py
"""
import argparse
import re
from pathlib import Path

import numpy as np

from experiment.evaluation import results

AP = argparse.ArgumentParser(description=__doc__)
AP.add_argument("path", nargs="?",
                default="experiment/studies/policy_comparison/adult/results/sweep.json")
AP.add_argument("--out-dir", default="experiment/studies/policy_comparison/adult/figures",
                help="directory for generated SVG files")
ARGS = AP.parse_args()

PATH = ARGS.path
RESULT = results.load(PATH, "policy_comparison")
RES = RESULT["runs"]
ORD = {name: (name, RESULT["thresholds"].get(name))
       for name in RESULT["encoding"]}
OUT = Path(ARGS.out_dir)
OUT.mkdir(parents=True, exist_ok=True)

RHOS = sorted({r["rho"] for r in RES})
SEEDS = sorted({r["seed"] for r in RES})
BANDS = ["1-2", "3-5", "6-10", "11-20", ">20"]

# Two categorical slots, and deliberately only two: every figure here encodes
# the privacy definition by colour and everything else by position, dash or
# panel.  Six ordinal attributes were tried as six hues and rejected -- on the
# all-pairs list (six lines crossing in one axes) the green/orange pair falls to
# CVD dE 3.2, and those two carried opposite readings.  Slots 1-2 clear every
# check on the all-pairs list in both modes.

# (bounded, policy) -> (label, colour, dashed)
ARMS = [(True, False, "bounded standard DP", "s1", True),
        (True, True, "bounded policy", "s1", False),
        (False, False, "unbounded standard DP", "s2", True),
        (False, True, "unbounded policy", "s2", False)]

W, H = 740, 380
L, RGT, TOP, BOT = 66, 210, 66, 52          # margins: plot box is what's left

CSS = (":root{--sf:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--mut:#898781;"
       "--gr:#e1e0d9;--ax:#c3c2b7;--s1:#2a78d6;--s2:#eb6834;}"
       "@media (prefers-color-scheme:dark){:root{--sf:#1a1a19;--ink:#ffffff;"
       "--ink2:#c3c2b7;--mut:#898781;--gr:#2c2c2a;--ax:#383835;--s1:#3987e5;"
       "--s2:#d95926;}}"
       ".t{font:13px system-ui,sans-serif;fill:var(--ink2)}"
       ".ti{font:600 15px system-ui,sans-serif;fill:var(--ink)}"
       ".sub{font:12px system-ui,sans-serif;fill:var(--mut)}"
       ".lb{font:600 12px system-ui,sans-serif}")


def slug(name):
    """Filesystem-safe attribute name for an individual range figure."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def mean(rho, bounded, policy, path):
    """Mean over seeds of one metric, for one cell of the 2x2."""
    vals = []
    for r in RES:
        if (r["rho"] != rho
                or r["relation"] != ("bounded" if bounded else "unbounded")
                or r["measurement"] != ("policy" if policy else "standard")):
            continue
        v = results.value(r, path)
        if v is not None:
            vals.append(v)
    return float(np.mean(vals)) if vals else float("nan")


class Plot:
    """A single line chart.  x positions are supplied already spaced."""

    def __init__(self, title, sub, xlab, xticks, ymax, ymin=0.0, yfmt="{:.0f}"):
        self.p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}"'
                  f' width="{W}" height="{H}" role="img" aria-label="{title}">',
                  f"<style>{CSS}</style>",
                  f'<rect width="{W}" height="{H}" fill="var(--sf)"/>',
                  f'<text x="26" y="24" class="ti">{title}</text>',
                  f'<text x="26" y="42" class="sub">{sub}</text>']
        self.ymin, self.ymax, self.n = ymin, ymax, len(xticks)
        for i in range(5):
            v = ymin + (ymax - ymin) * i / 4
            y = self.y(v)
            self.p.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W-RGT}" y2="{y:.1f}"'
                          f' stroke="var(--gr)" stroke-width="1"/>')
            self.p.append(f'<text x="{L-10}" y="{y+4:.1f}" class="t"'
                          f' text-anchor="end">{yfmt.format(v)}</text>')
        base = self.y(ymin)
        self.p.append(f'<line x1="{L}" y1="{base:.1f}" x2="{W-RGT}" y2="{base:.1f}"'
                      f' stroke="var(--ax)" stroke-width="1"/>')
        for i, t in enumerate(xticks):
            self.p.append(f'<text x="{self.x(i):.1f}" y="{H-30}" class="t"'
                          f' text-anchor="middle">{t}</text>')
        self.p.append(f'<text x="26" y="{H-8}" class="sub">{xlab}</text>')

    def x(self, i):
        return L + (W - RGT - L) * i / max(self.n - 1, 1)

    def y(self, v):
        f = (v - self.ymin) / (self.ymax - self.ymin)
        return H - BOT - f * (H - BOT - TOP)

    def rule(self, v, label):
        y = self.y(v)
        self.p.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W-RGT}" y2="{y:.1f}"'
                      f' stroke="var(--ink2)" stroke-width="1"'
                      f' stroke-dasharray="4 3"/>')
        self.p.append(f'<text x="{W-RGT+8}" y="{y+4:.1f}" class="sub">{label}</text>')

    def line(self, ys, colour, dashed=False):
        pts = [(self.x(i), self.y(v)) for i, v in enumerate(ys) if v == v]
        d = " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        self.p.append(f'<path d="M{d}" fill="none" stroke="var(--{colour})"'
                      f' stroke-width="2" stroke-linejoin="round"{dash}/>')
        for x, y in pts:
            self.p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6"'
                          f' fill="var(--{colour})" stroke="var(--sf)"'
                          f' stroke-width="1.5"/>')

    def legend(self, entries):
        """entries: list of (label, colour, dashed)."""
        for n, (lab, col, dash) in enumerate(entries):
            y = TOP + 10 + n * 22
            da = ' stroke-dasharray="5 4"' if dash else ""
            self.p.append(f'<line x1="{W-RGT+8}" y1="{y}" x2="{W-RGT+34}"'
                          f' y2="{y}" stroke="var(--{col})" stroke-width="2"{da}/>')
            self.p.append(f'<text x="{W-RGT+40}" y="{y+4}" class="lb"'
                          f' fill="var(--{col})">{lab}</text>')

    def save(self, name):
        path = OUT / name
        with path.open("w", encoding="utf-8") as f:
            f.write("\n".join(self.p) + "\n</svg>")
        print("wrote", path)


def fig_workload():
    """AIM's own metric across the budget sweep, all four arms."""
    top = max(mean(r, b, p, ["workload_error"]) for r in RHOS
              for b, p, _, _, _ in ARMS) * 1.15
    g = Plot("3-way workload error, all four arms",
             f"3-way workload error, AIM's native metric. Mean over "
             f"{len(SEEDS)} seed{'s' if len(SEEDS) != 1 else ''}. "
             "Lower is better.",
             "zCDP budget rho (geometric, x4 per step)",
             [str(r) for r in RHOS], top, 0.0, "{:.2f}")
    for bounded, pol, lab, col, dash in ARMS:
        g.line([mean(r, bounded, pol, ["workload_error"]) for r in RHOS], col, dash)
    g.legend([(l, c, d) for _, _, l, c, d in ARMS])
    g.save("workload-error.svg")


def fig_range(ax, rho, name):
    """Absolute range error against interval width, all four arms."""
    attr, theta = ORD[ax]
    series = {(b, p): [mean(rho, b, p, ["range_error", ax, w]) for w in BANDS]
              for b, p, _, _, _ in ARMS}
    # An axis absent from this sweep -- an older results file, or one whose
    # bands are all narrower than the first band -- has nothing to draw.
    vals = [v for s in series.values() for v in s if v == v]
    if not vals:
        print(f"skipped {name}: no data for axis {ax}")
        return
    top = max(vals) * 1.12
    g = Plot(f"Range error on {attr}, by interval width",
             f"rho = {rho}, mean over {len(SEEDS)} "
             f"seed{'s' if len(SEEDS) != 1 else ''}, in records. Lower is better. "
             f"Policy threshold theta = {results.theta(theta)}.",
             "interval width (number of adjacent values summed)",
             BANDS, top)
    for bounded, pol, lab, col, dash in ARMS:
        g.line(series[(bounded, pol)], col, dash)
    g.legend([(l, c, d) for _, _, l, c, d in ARMS])
    g.save(name)


def fig_ratio_facets(rho):
    """Policy / standard DP against width, by ordinal and relation.

    Faceted rather than six lines in two axes.  Six overlapping series need six
    categorical hues, and six hues do not separate on the all-pairs list -- the
    green/orange pair sits at CVD dE 3.2, and those two carry opposite readings
    here.  One series per panel removes the question: identity comes from the
    row label, and colour is left to carry the one thing it separates cleanly,
    which is the privacy definition.
    """
    pw, ph = 210, 74                       # one panel
    left, top, cgap, rgap = 132, 96, 54, 30
    W2 = left + 2 * pw + cgap + 30
    H2 = top + len(ORD) * (ph + rgap) + 34
    ymax = 2.4

    def px(i, j):
        return left + i * (pw + cgap) + pw * j / (len(BANDS) - 1)

    def py(r, v):
        y0 = top + r * (ph + rgap)
        return y0 + ph - (min(v, ymax) / ymax) * ph

    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W2} {H2}"'
         f' width="{W2}" height="{H2}" role="img"'
         f' aria-label="Range error ratio by attribute and privacy definition">',
         f"<style>{CSS}</style>",
         f'<rect width="{W2}" height="{H2}" fill="var(--sf)"/>',
         f'<text x="26" y="30" class="ti">Range error ratio, policy / standard DP,'
         f' by attribute</text>',
         f'<text x="26" y="50" class="sub">rho = {rho}. Below the dashed line at'
         f' 1.0 the transform wins. Blue: bounded DP. Orange: unbounded.</text>']

    for i, (bounded, rel, col) in enumerate([(True, "BOUNDED", "s1"),
                                             (False, "UNBOUNDED", "s2")]):
        p.append(f'<text x="{(px(i,0)+px(i,4))/2:.1f}" y="{top-30}" class="lb"'
                 f' fill="var(--{col})" text-anchor="middle">{rel}</text>')
        for r, ax in enumerate(ORD):
            attr, theta = ORD[ax]
            # frame: the 1.0 rule is the only gridline that means anything
            p.append(f'<line x1="{px(i,0):.1f}" y1="{py(r,1.0):.1f}"'
                     f' x2="{px(i,4):.1f}" y2="{py(r,1.0):.1f}"'
                     f' stroke="var(--ink2)" stroke-width="1"'
                     f' stroke-dasharray="4 3"/>')
            p.append(f'<line x1="{px(i,0):.1f}" y1="{py(r,0.0):.1f}"'
                     f' x2="{px(i,4):.1f}" y2="{py(r,0.0):.1f}"'
                     f' stroke="var(--ax)" stroke-width="1"/>')
            if i == 0:
                p.append(f'<text x="{left-14}" y="{py(r,1.0)+4:.1f}" class="lb"'
                         f' fill="var(--ink)" text-anchor="end">{attr}</text>')
                p.append(f'<text x="{left-14}" y="{py(r,1.0)+20:.1f}" class="t"'
                         f' text-anchor="end">theta = {results.theta(theta)}</text>')
            pts, labels = [], []
            for j, b in enumerate(BANDS):
                sv = mean(rho, bounded, False, ["range_error", ax, b])
                qv = mean(rho, bounded, True, ["range_error", ax, b])
                if sv == sv and qv == qv:
                    pts.append((px(i, j), py(r, qv / sv)))
                    labels.append((px(i, j), py(r, qv / sv), qv / sv))
            if not pts:
                continue
            d = " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
            p.append(f'<path d="M{d}" fill="none" stroke="var(--{col})"'
                     f' stroke-width="2" stroke-linejoin="round"/>')
            for x, y in pts:
                p.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6"'
                         f' fill="var(--{col})" stroke="var(--sf)"'
                         f' stroke-width="1.5"/>')
            # The end points carry the reading; labelling every point is noise.
            # Place each label on the far side of its point from the 1.0 rule,
            # so a value near parity does not print on top of the rule.
            # ...and anchored inward, so neither runs into the row label on the
            # left nor off the panel on the right.
            for (x, y, v), anc in ((labels[0], "start"), (labels[-1], "end")):
                dy = -9 if v >= 1.0 else 17
                p.append(f'<text x="{x:.1f}" y="{y+dy:.1f}" class="t"'
                         f' text-anchor="{anc}">{v:.2f}</text>')
            if r == len(ORD) - 1:
                for j, b in enumerate(BANDS):
                    p.append(f'<text x="{px(i,j):.1f}" y="{py(r,0.0)+18:.0f}"'
                             f' class="t" text-anchor="middle">{b}</text>')

    p.append(f'<text x="26" y="{H2-8}" class="sub">interval width '
             f'(number of adjacent values summed)</text>')
    path = OUT / "range-ratio-by-attribute.svg"
    with path.open("w", encoding="utf-8") as f:
        f.write("\n".join(p) + "\n</svg>")
    print("wrote", path)


def fig_heatmap():
    """The whole grid at once: ratio per attribute x relation x budget x width.

    Colour carries the pattern -- blue where the transform wins, orange where it
    loses, intensity by how far from parity.  The number stays in the cell so
    the figure is still readable as data.
    """
    cw, ch = 56, 32                         # one cell
    pw, phh = cw * len(BANDS), ch * len(RHOS)
    left, top, colgap, rowgap = 84, 74, 46, 62
    W2 = left + 2 * pw + colgap + 96
    H2 = top + len(ORD) * (phh + rowgap) + 10

    def colour(r):
        """(css var, opacity) -- blue below parity, orange above."""
        t = np.log2(r)
        o = min(abs(t) / 1.0, 1.0) * 0.78 + 0.06
        return ("s1", o) if t < 0 else ("s2", o)

    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W2} {H2}"'
         f' width="{W2}" height="{H2}" role="img"'
         f' aria-label="Range error ratio grid">',
         f"<style>{CSS}</style>",
         f'<rect width="{W2}" height="{H2}" fill="var(--sf)"/>',
         f'<text x="26" y="28" class="ti">Range error ratio, policy / standard DP —'
         f' every budget and width band</text>',
         f'<text x="26" y="48" class="sub">Blue: the transform has lower error'
         f' than standard DP under the same privacy definition. Orange: higher.'
         f' Deeper colour is further from parity.</text>']

    for row, (ax, (attr, theta)) in enumerate(ORD.items()):
        y0 = top + row * (phh + rowgap)
        for col, (bounded, rel) in enumerate([(True, "BOUNDED"),
                                              (False, "UNBOUNDED")]):
            x0 = left + col * (pw + colgap)
            p.append(f'<text x="{x0}" y="{y0-10}" class="lb"'
                     f' fill="var(--ink)">{attr} (t={results.theta(theta)})'
                     f' — {rel}</text>')
            for i, rho in enumerate(RHOS):
                if col == 0:
                    p.append(f'<text x="{left-10}" y="{y0+i*ch+ch/2+4:.0f}"'
                             f' class="t" text-anchor="end">{rho}</text>')
                for j, b in enumerate(BANDS):
                    s = mean(rho, bounded, False, ["range_error", ax, b])
                    q = mean(rho, bounded, True, ["range_error", ax, b])
                    x, y = x0 + j * cw, y0 + i * ch
                    if s != s or q != q:
                        p.append(f'<rect x="{x}" y="{y}" width="{cw}"'
                                 f' height="{ch}" fill="none"'
                                 f' stroke="var(--gr)" stroke-width="1"/>')
                        continue
                    c, o = colour(q / s)
                    p.append(f'<rect x="{x}" y="{y}" width="{cw}" height="{ch}"'
                             f' fill="var(--{c})" fill-opacity="{o:.2f}"'
                             f' stroke="var(--sf)" stroke-width="1.5"/>')
                    p.append(f'<text x="{x+cw/2:.0f}" y="{y+ch/2+4:.0f}"'
                             f' class="t" fill="var(--ink)"'
                             f' text-anchor="middle">{q/s:.2f}</text>')
            for j, b in enumerate(BANDS):
                p.append(f'<text x="{x0+j*cw+cw/2:.0f}" y="{y0+phh+16}"'
                         f' class="t" text-anchor="middle">{b}</text>')

    lx = left + 2 * pw + colgap + 16
    p.append(f'<text x="{lx}" y="{top+2}" class="lb" fill="var(--ink)">ratio</text>')
    for n, v in enumerate([0.4, 0.6, 0.8, 1.0, 1.3, 1.7, 2.1]):
        c, o = colour(v)
        yy = top + 14 + n * 22
        p.append(f'<rect x="{lx}" y="{yy}" width="22" height="16"'
                 f' fill="var(--{c})" fill-opacity="{o:.2f}"'
                 f' stroke="var(--gr)" stroke-width="1"/>')
        p.append(f'<text x="{lx+28}" y="{yy+12}" class="t">{v:.1f}</text>')
    p.append(f'<text x="26" y="{H2-8}" class="sub">rows: zCDP budget rho'
             f'  |  columns: interval width band</text>')
    path = OUT / "range-ratio-grid.svg"
    with path.open("w", encoding="utf-8") as f:
        f.write("\n".join(p) + "\n</svg>")
    print("wrote", path)


if __name__ == "__main__":
    fig_workload()
    rho = max(RHOS)
    for ax, (name, _) in ORD.items():
        fig_range(ax, rho, f"range-{slug(name)}.svg")
    fig_ratio_facets(rho)
    fig_heatmap()
