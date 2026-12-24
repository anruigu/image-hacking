"""Tiny inline-SVG line chart for the write-up. Colours come from CSS variables
(--s1..--s4, --ink, --muted, --grid, --paper) so the page theme controls them."""
import math


def _ticks_log(lo, hi):
    out = []; e = math.floor(math.log10(lo))
    while 10 ** e <= hi * 1.001:
        if 10 ** e >= lo * 0.999: out.append(10 ** e)
        e += 1
    return out


def _fmt(v):
    if v == 0: return "0"
    if abs(v) >= 1000: return f"{v/1000:g}k"
    if abs(v) < 0.01: return f"{v:.3f}"
    return f"{v:g}"


def chart(series, *, title, ylabel, xlabel="training images", logx=True, logy=False, ymin=None, ymax=None,
          yticks=None, hlines=(), W=680, H=360, fmt="{:.2f}", legend_right=120):
    """series: list of dict(name, xs, ys, lo=None, hi=None, slot=1, dash=False).
    hlines: list of (y, label)."""
    L, R, T, B = 56, legend_right, 16, 44
    xs_all = [x for s in series for x in s["xs"]]
    ys_all = [y for s in series for y in s["ys"] if y is not None and math.isfinite(y)]
    ys_all += [h[0] for h in hlines]
    for s in series:
        for k in ("lo", "hi"):
            if s.get(k): ys_all += [v for v in s[k] if v is not None and math.isfinite(v)]
    x0, x1 = min(xs_all), max(xs_all)
    y0 = ymin if ymin is not None else min(ys_all); y1 = ymax if ymax is not None else max(ys_all)
    if not logy and ymin is None: y0 -= 0.05 * (y1 - y0)
    if not logy and ymax is None: y1 += 0.05 * (y1 - y0)
    fx = (lambda v: math.log10(v)) if logx else (lambda v: v)
    fy = (lambda v: math.log10(v)) if logy else (lambda v: v)
    X = lambda v: L + (fx(v) - fx(x0)) / (fx(x1) - fx(x0)) * (W - L - R)
    Y = lambda v: H - B - (fy(min(max(v, y0), y1)) - fy(y0)) / (fy(y1) - fy(y0)) * (H - T - B)
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{title}" class="chart">']
    if yticks is None:
        if logy: yticks = [t for t in _ticks_log(y0, y1)]
        else:
            step = 10 ** math.floor(math.log10((y1 - y0) / 4));
            for m in (1, 2, 5, 10):
                if (y1 - y0) / (step * m) <= 6: step *= m; break
            yticks = [round(math.ceil(y0 / step) * step + i * step, 10) for i in range(int((y1 - y0) / step) + 1)]
            yticks = [t for t in yticks if y0 <= t <= y1]
    for t in yticks:
        o.append(f'<line x1="{L}" x2="{W-R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="var(--grid)" stroke-width="1"/>')
        o.append(f'<text x="{L-8}" y="{Y(t)+4:.1f}" text-anchor="end" class="tick">{_fmt(t)}</text>')
    xt = _ticks_log(x0, x1) if logx else []
    for t in xt:
        o.append(f'<text x="{X(t):.1f}" y="{H-B+18}" text-anchor="middle" class="tick">{_fmt(t)}</text>')
        o.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{H-B}" y2="{H-B+4}" stroke="var(--muted)" stroke-width="1"/>')
    o.append(f'<line x1="{L}" x2="{W-R}" y1="{H-B}" y2="{H-B}" stroke="var(--muted)" stroke-width="1"/>')
    o.append(f'<text x="{(L+W-R)/2:.0f}" y="{H-6}" text-anchor="middle" class="axis">{xlabel}</text>')
    o.append(f'<text x="14" y="{(T+H-B)/2:.0f}" text-anchor="middle" class="axis" transform="rotate(-90 14 {(T+H-B)/2:.0f})">{ylabel}</text>')
    for h in hlines:
        yv, lab = h[0], h[1]; dy = 14 if len(h) > 2 and h[2] == "below" else -5
        o.append(f'<line x1="{L}" x2="{W-R}" y1="{Y(yv):.1f}" y2="{Y(yv):.1f}" stroke="var(--muted)" stroke-width="1" stroke-dasharray="3 4"/>')
        o.append(f'<text x="{W-R-6}" y="{Y(yv)+dy:.1f}" text-anchor="end" class="tick">{lab}</text>')
    ends = []
    for s in series:
        c = f'var(--s{s.get("slot", 1)})'
        pts = [(X(x), Y(y), x, y) for x, y in zip(s["xs"], s["ys"]) if y is not None and math.isfinite(y)]
        if s.get("lo"):
            up = [(X(x), Y(h)) for x, h in zip(s["xs"], s["hi"]) if h is not None and math.isfinite(h)]
            dn = [(X(x), Y(l)) for x, l in zip(s["xs"], s["lo"]) if l is not None and math.isfinite(l)]
            if len(up) == len(dn) == len(pts):
                o.append('<polygon points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in up + dn[::-1]) + f'" fill="{c}" opacity="0.13"/>')
        dash = ' stroke-dasharray="5 4"' if s.get("dash") else ""
        o.append('<polyline points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b, _, _ in pts) + f'" fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round"{dash}/>')
        for a, b, x, y in pts:
            o.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="{c}" stroke="var(--paper)" stroke-width="2"><title>{s["name"]}, {x:,} images: {fmt.format(y)}</title></circle>')
        ends.append([pts[-1][1], s["name"], c])
    ends.sort()
    for i in range(1, len(ends)):                       # keep end labels from colliding
        if ends[i][0] - ends[i - 1][0] < 15: ends[i][0] = ends[i - 1][0] + 15
    for yv, name, c in ends:
        o.append(f'<circle cx="{W-R+10}" cy="{yv-4:.1f}" r="4" fill="{c}"/><text x="{W-R+18}" y="{yv:.1f}" class="lab">{name}</text>')
    o.append("</svg>")
    return "\n".join(o)
