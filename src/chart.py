"""Controller trace for the shock scenario -> results/controller_trace.svg (scaled to 5M docs)."""
import json, os, sys
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
R = json.load(open(os.path.join(RES, "results.json"), encoding="utf-8"))
S = 5_000_000 / R["meta"]["n_test"]
a, b = R["shock_ocr4x_stress"]["trace"], R["shock_ocr4x_stress_no_controller"]["trace"]
B = R["shock_ocr4x_stress"]["budget"] * S
W, H, L, T, Rm, Bm = 520, 190, 46, 12, 10, 30
STEP = 2000 if B < 9000 else 5000
ymax = (int(max(B, max(d["projected"] for d in a) * S) * 1.1 / STEP) + 1) * STEP
xmax = a[-1]["done"]
X = lambda v: L + (W - L - Rm) * v / xmax
Y = lambda v: T + (H - T - Bm) * (1 - v / ymax)
pl = lambda tr, k: " ".join(f"{X(d['done']):.1f},{Y(d[k]*S):.1f}" for d in tr)
o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica,Arial" font-size="9">']
for v in range(0, ymax + 1, STEP):
    o.append(f'<line x1="{L}" x2="{W-Rm}" y1="{Y(v)}" y2="{Y(v)}" stroke="#e3e3e3"/><text x="{L-4}" y="{Y(v)+3}" text-anchor="end" fill="#555">₹{v//1000}k</text>')
for k in range(6):
    v = xmax * k / 5
    o.append(f'<text x="{X(v)}" y="{H-Bm+12}" text-anchor="middle" fill="#555">{k}M</text>')
o.append(f'<text x="{(L+W)/2}" y="{H-4}" text-anchor="middle" fill="#333">documents processed (scaled to 5M); scans arrive only after 2.5M, OCR cost ×4</text>')
o.append(f'<line x1="{L}" x2="{W-Rm}" y1="{Y(B)}" y2="{Y(B)}" stroke="#b3261e" stroke-dasharray="4 3"/><text x="{L+4}" y="{Y(B)-3}" fill="#b3261e">budget ₹{B/1000:.0f}k</text>')
o.append(f'<line x1="{L}" x2="{W-Rm}" y1="{Y(0.9*B)}" y2="{Y(0.9*B)}" stroke="#b3261e" stroke-opacity=".45" stroke-dasharray="2 3"/><text x="{L+4}" y="{Y(0.9*B)+10}" fill="#b3261e" fill-opacity=".8">usable = budget − 10% reserve</text>')
o.append(f'<polyline fill="none" stroke="#9aa0a6" stroke-width="1.6" points="{pl(b,"spent")}"/>')
o.append(f'<polyline fill="none" stroke="#1a5fb4" stroke-width="2" points="{pl(a,"spent")}"/>')
o.append(f'<polyline fill="none" stroke="#1a5fb4" stroke-width="1" stroke-dasharray="3 2" points="{pl(a,"projected")}"/>')
prev = None; steps = []
for d in a:
    if prev is not None and d["P"] != prev:
        o.append(f'<circle cx="{X(d["done"])}" cy="{Y(d["spent"]*S)}" r="2.6" fill="#1a5fb4"/>'); steps.append(d)
    prev = d["P"]
if steps:
    d0 = steps[0]
    o.append(f'<text x="{X(d0["done"])+8}" y="{Y(d0["spent"]*S)+14}" fill="#1a5fb4">precision level stepped down {max(d["P"] for d in a)} → {steps[-1]["P"]}</text>')
lx = L + 8; ly = Y(0.62 * ymax)
o.append(f'<line x1="{lx}" x2="{lx+16}" y1="{ly}" y2="{ly}" stroke="#1a5fb4" stroke-width="2"/><text x="{lx+20}" y="{ly+3}">spend, adaptive controller (human queue {R["shock_ocr4x_stress"]["human_pct"]:.1%})</text>')
o.append(f'<line x1="{lx}" x2="{lx+16}" y1="{ly+12}" y2="{ly+12}" stroke="#1a5fb4" stroke-dasharray="3 2"/><text x="{lx+20}" y="{ly+15}">its forecast of final spend (uses manifest format counts)</text>')
o.append(f'<line x1="{lx}" x2="{lx+16}" y1="{ly+24}" y2="{ly+24}" stroke="#9aa0a6" stroke-width="1.6"/><text x="{lx+20}" y="{ly+27}">fixed policy + hard stop only (human queue {R["shock_ocr4x_stress_no_controller"]["human_pct"]:.1%})</text>')
o.append("</svg>")
open(os.path.join(RES, "controller_trace.svg"), "w", encoding="utf-8").write("\n".join(o))
