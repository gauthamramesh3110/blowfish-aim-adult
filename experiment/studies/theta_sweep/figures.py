"""Render a threshold-radius sweep as report-ready SVG figures."""
import argparse
import json
import math
import statistics
from pathlib import Path


BANDS = ["1-2", "3-5", "6-10", "11-20", ">20"]
CSS = (":root{--sf:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--mut:#898781;"
       "--gr:#e1e0d9;--ax:#c3c2b7;--s1:#2a78d6;--s2:#eb6834;}"
       "@media (prefers-color-scheme:dark){:root{--sf:#1a1a19;--ink:#ffffff;"
       "--ink2:#c3c2b7;--mut:#898781;--gr:#2c2c2a;--ax:#383835;--s1:#3987e5;"
       "--s2:#d95926;}}"
       ".t{font:13px system-ui,sans-serif;fill:var(--ink2)}"
       ".ti{font:600 15px system-ui,sans-serif;fill:var(--ink)}"
       ".sub{font:12px system-ui,sans-serif;fill:var(--mut)}"
       ".lb{font:600 12px system-ui,sans-serif;fill:var(--ink)}")


def avg(values):
    return statistics.fmean(values)


def range_values(row):
    """Read current results and the historical Adult-age result format."""
    return row.get("range", row.get("age_range", {}))


def load(path, relation):
    with open(path, encoding="utf-8") as f:
        result = json.load(f)
    if result.get("experiment") not in {"theta-sweep", "age-theta"}:
        raise ValueError(f"not a theta-sweep result: {path}")
    if relation not in result["relations"]:
        raise ValueError(f"relation {relation!r} is absent from {path}")

    bounded = relation == "bounded"
    rows = [r for r in result["rows"] if bool(r["bounded"]) == bounded]
    standard = [r for r in rows if not r["policy"]]
    if not standard:
        raise ValueError("result has no standard-DP baseline")
    bands = [band for band in BANDS
             if all(band in range_values(r) for r in rows)]
    result["_bands"] = bands
    standard_mean = {band: avg([range_values(r)[band] for r in standard])
                     for band in bands}
    policy_mean = {
        theta: {band: avg([range_values(r)[band] for r in rows
                           if r["policy"] and r["theta"] == theta])
                for band in bands}
        for theta in result["thetas"]
    }
    return result, standard_mean, policy_mean


def save(path, parts):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n</svg>\n", encoding="utf-8")
    print("wrote", path)


def error_curves(result, standard, policy, relation, out):
    """Five panels: absolute error against theta and standard-DP baseline."""
    thetas = result["thetas"]
    bands = result["_bands"]
    units = result["axis"]["theta_units"]
    current = result["axis"]["base_theta"]
    name = result["axis"]["name"]
    title = name.replace("_", " ").title()
    w, h = 760, 690
    left, right, top, bottom = 92, 154, 82, 54
    gap = 18
    panel_h = (h - top - bottom - gap * (len(bands) - 1)) / len(bands)

    def x(theta):
        lo, hi = math.log2(min(thetas)), math.log2(max(thetas))
        return left + (w - left - right) * (math.log2(theta) - lo) / (hi - lo)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}"'
        f' width="{w}" height="{h}" role="img"'
        f' aria-label="{title} range error by threshold radius">',
        f"<style>{CSS}</style>",
        f'<rect width="{w}" height="{h}" fill="var(--sf)"/>',
        f'<text x="26" y="28" class="ti">{title} range error by policy threshold</text>',
        f'<text x="26" y="48" class="sub">{relation.capitalize()} DP, '
        f'rho = {result["rho"]}, mean over {len(result["seeds"])} seeds. '
        'Lower is better; each panel has its own error scale.</text>',
    ]

    # One compact legend, matching the main experiment's line vocabulary.
    lx, ly = w - right + 18, top - 22
    parts.extend([
        f'<line x1="{lx}" y1="{ly}" x2="{lx+28}" y2="{ly}"'
        ' stroke="var(--s1)" stroke-width="2"/>',
        f'<circle cx="{lx+14}" cy="{ly}" r="3.6" fill="var(--s1)"'
        ' stroke="var(--sf)" stroke-width="1.5"/>',
        f'<text x="{lx+36}" y="{ly+4}" class="lb">policy</text>',
        f'<line x1="{lx}" y1="{ly+20}" x2="{lx+28}" y2="{ly+20}"'
        ' stroke="var(--ink2)" stroke-width="1.5" stroke-dasharray="5 4"/>',
        f'<text x="{lx+36}" y="{ly+24}" class="lb">standard DP</text>',
    ])

    for row, band in enumerate(bands):
        y0 = top + row * (panel_h + gap)
        values = [policy[t][band] for t in thetas]
        ymax = max(values + [standard[band]]) * 1.18

        def y(value):
            return y0 + panel_h - value / ymax * panel_h

        # Frame and restrained horizontal grid.
        for fraction in (0.0, 0.5, 1.0):
            value = ymax * fraction
            yy = y(value)
            parts.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{w-right}"'
                         f' y2="{yy:.1f}" stroke="var(--gr)" stroke-width="1"/>')
            parts.append(f'<text x="{left-10}" y="{yy+4:.1f}" class="t"'
                         f' text-anchor="end">{value:.0f}</text>')

        # Current theta and the standard-DP baseline are reference rules.
        parts.append(f'<line x1="{x(current):.1f}" y1="{y0:.1f}"'
                     f' x2="{x(current):.1f}" y2="{y0+panel_h:.1f}"'
                     ' stroke="var(--ax)" stroke-width="1" stroke-dasharray="3 3"/>')
        parts.append(f'<line x1="{left}" y1="{y(standard[band]):.1f}"'
                     f' x2="{w-right}" y2="{y(standard[band]):.1f}"'
                     ' stroke="var(--ink2)" stroke-width="1.5"'
                     ' stroke-dasharray="5 4"/>')
        parts.append(f'<text x="{w-right+8}" y="{y(standard[band])+4:.1f}"'
                     f' class="sub">standard DP {standard[band]:.1f}</text>')
        # Keep the panel label away from the middle y tick, which shares the
        # vertical centre of every small multiple.
        parts.append(f'<text x="{left-10}" y="{y0+18:.1f}" class="lb"'
                     f' text-anchor="end">{band}</text>')

        points = [(x(theta), y(policy[theta][band])) for theta in thetas]
        d = " L".join(f"{xx:.1f} {yy:.1f}" for xx, yy in points)
        parts.append(f'<path d="M{d}" fill="none" stroke="var(--s1)"'
                     ' stroke-width="2" stroke-linejoin="round"/>')
        for theta, (xx, yy) in zip(thetas, points):
            parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.8"'
                         ' fill="var(--s1)" stroke="var(--sf)" stroke-width="1.5"/>')
            if theta == current:
                ratio = policy[theta][band] / standard[band]
                dy = -9 if yy - y0 > 20 else 16
                parts.append(f'<text x="{xx+7:.1f}" y="{yy+dy:.1f}" class="t">'
                             f'{policy[theta][band]:.1f} ({ratio:.2f}x)</text>')

        if row == len(bands) - 1:
            for theta in thetas:
                parts.append(f'<text x="{x(theta):.1f}" y="{h-29}" class="t"'
                             f' text-anchor="middle">{theta}</text>')

    parts.extend([
        f'<text x="{left}" y="{h-8}" class="sub">{name} threshold theta '
        f'(logarithmic spacing, {units})</text>',
        f'<text x="18" y="{top-8}" class="sub">range width</text>',
    ])
    save(Path(out) / "range-error-by-theta.svg", parts)


def ratio_grid(result, standard, policy, relation, out):
    """The complete theta x range-width ratio matrix."""
    thetas = result["thetas"]
    bands = result["_bands"]
    units = result["axis"]["theta_units"]
    current = result["axis"]["base_theta"]
    name = result["axis"]["name"]
    title = name.replace("_", " ").title()
    cw, ch = 92, 38
    left, top, right, bottom = 104, 92, 92, 54
    w = left + len(bands) * cw + right
    h = top + len(thetas) * ch + bottom

    def colour(ratio):
        distance = min(abs(math.log2(ratio)), 1.7) / 1.7
        return ("s1", 0.10 + 0.75 * distance) if ratio < 1 else (
            "s2", 0.10 + 0.75 * distance)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}"'
        f' width="{w}" height="{h}" role="img"'
        f' aria-label="{title} range error ratio by theta and interval width">',
        f"<style>{CSS}</style>",
        f'<rect width="{w}" height="{h}" fill="var(--sf)"/>',
        f'<text x="26" y="28" class="ti">{title} range error ratio, policy / standard DP</text>',
        f'<text x="26" y="48" class="sub">{relation.capitalize()} DP, '
        f'rho = {result["rho"]}, mean over {len(result["seeds"])} seeds. '
        'Blue is better than standard DP; orange is worse.</text>',
    ]

    for col, band in enumerate(bands):
        parts.append(f'<text x="{left+col*cw+cw/2}" y="{top-14}" class="lb"'
                     f' text-anchor="middle">{band}</text>')

    for row, theta in enumerate(thetas):
        y = top + row * ch
        label = f"{theta}  current" if theta == current else str(theta)
        parts.append(f'<text x="{left-12}" y="{y+ch/2+4:.1f}" class="lb"'
                     f' text-anchor="end">{label}</text>')
        for col, band in enumerate(bands):
            x = left + col * cw
            ratio = policy[theta][band] / standard[band]
            colour_name, opacity = colour(ratio)
            parts.append(f'<rect x="{x}" y="{y}" width="{cw}" height="{ch}"'
                         f' fill="var(--{colour_name})" fill-opacity="{opacity:.2f}"'
                         ' stroke="var(--sf)" stroke-width="1.5"/>')
            parts.append(f'<text x="{x+cw/2}" y="{y+ch/2+4:.1f}" class="lb"'
                         f' text-anchor="middle">{ratio:.2f}</text>')
        if theta == current:
            parts.append(f'<rect x="{left-2}" y="{y-1}"'
                         f' width="{len(bands)*cw+4}" height="{ch+2}"'
                         ' fill="none" stroke="var(--ink)" stroke-width="1.5"/>')

    lx = left + len(bands) * cw + 18
    parts.append(f'<text x="{lx}" y="{top+2}" class="lb">ratio</text>')
    for n, value in enumerate((0.1, 0.25, 0.5, 1.0, 1.25)):
        colour_name, opacity = colour(value)
        yy = top + 16 + n * 28
        parts.append(f'<rect x="{lx}" y="{yy}" width="24" height="18"'
                     f' fill="var(--{colour_name})" fill-opacity="{opacity:.2f}"/>')
        parts.append(f'<text x="{lx+32}" y="{yy+13}" class="t">{value:.2f}</text>')

    parts.extend([
        f'<text x="{left}" y="{h-15}" class="sub">columns: interval width '
        f'| rows: {name} threshold theta ({units})</text>',
        f'<text x="{left-12}" y="{top-14}" class="sub" text-anchor="end">theta</text>',
    ])
    save(Path(out) / "range-ratio-grid.svg", parts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", nargs="?",
                    default="experiment/studies/theta_sweep/adult/age/results/sweep.json")
    ap.add_argument("--relation", choices=("bounded", "unbounded"),
                    default="bounded")
    ap.add_argument("--out",
                    default="experiment/studies/theta_sweep/adult/age/figures")
    args = ap.parse_args()
    data, standard_values, policy_values = load(args.path, args.relation)
    error_curves(data, standard_values, policy_values, args.relation, args.out)
    ratio_grid(data, standard_values, policy_values, args.relation, args.out)
