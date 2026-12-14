"""Build vector plots and typeset numerical tables from measured results."""
import csv
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "assets"
OUT.mkdir(exist_ok=True)
DATA = {"scifact": "SciFact", "nfcorpus": "NFCorpus"}
METHOD = {"word": "Word", "char": "Trigram", "rrf": "RRF", "gate": "Gated RRF", "repair": "Repair"}
COND = {"clean": "Original", "delete": "Deletion", "swap": "Swap", "edited": "Pooled"}
INK, RULE, TEAL, RUST = "#162e40", "#d1dce2", "#00756f", "#b3471a"


def rows(file):
    with (ROOT / "results" / (file + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def label(c, x, y, s, size=8.3, color=INK, bold=False, align="left"):
    c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    c.setFillColor(HexColor(color))
    {"left": c.drawString, "right": c.drawRightString,
     "center": c.drawCentredString}[align](x, y, s)


def line(c, x, y, u, v, color=RULE, width=.5):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(x, y, u, v)


def symbol(c, x, y, color, square):
    c.setFillColor(HexColor(color))
    if square:
        c.rect(x-2.55, y-2.55, 5.1, 5.1, stroke=0, fill=1)
    else:
        c.circle(x, y, 2.9, stroke=0, fill=1)


def loss_chart():
    diag = {(r["dataset"], r["subset"]): r for r in rows("diagnostics")}
    c = Canvas(str(OUT / "loss.pdf"), pagesize=(240, 147), invariant=1)
    c.setTitle("Loss in nDCG@10 after a single attempted edit")
    label(c, 1, 136, "Loss in nDCG@10", 9.2, bold=True)
    for i, (d, color) in enumerate(zip(DATA.values(), [TEAL, RUST])):
        x = 105 + 61*i
        symbol(c, x, 139, color, i)
        label(c, x+6, 136, d, 8.3, color, bold=True)
    for val in [0, .05, .10, .15]:
        x = 52 + 1000*val
        line(c, x, 17, x, 126)
        label(c, x, 5, f"{val:.2f}", 7.9, align="center")
    for j, (m, name) in enumerate(METHOD.items()):
        y = 115 - 22*j
        label(c, 0, y-3, name, bold=m == "repair")
        for i, (d, color) in enumerate(zip(DATA, [TEAL, RUST])):
            loss = float(diag[d, "clean"][m]) - float(diag[d, "edited"][m])
            x, h = 52 + 1000*loss, y + (4.8 if i == 0 else -4.8)
            line(c, 52, h, x, h, color, 1.3)
            symbol(c, x, h, color, i)
            label(c, x+5.5, h-2.55, f"{loss:.3f}", 7.5, color)
    c.save()


def mixture_chart():
    c = Canvas(str(OUT / "mixture.pdf"), pagesize=(240, 160), invariant=1)
    c.setTitle("Expected nDCG@10 difference between repair and rank fusion")

    def x(p):
        return 32 + 198*p

    def y(v):
        return 28 + 830*(v+.05)

    label(c, 1, 150, "Repair minus RRF  /  nDCG@10", 9, bold=True)
    for v in [-.04, -.02, 0, .02, .04, .06]:
        label(c, 27, y(v)-2.7, f"{v:+.2f}" if v else "0", 7.6, align="right")
        line(c, x(0), y(v), x(1), y(v))
    for p in [0, .25, .5, .75, 1]:
        label(c, x(p), 16, f"{p:.0%}", 7.6, align="center")
        line(c, x(p), 28, x(p), y(.073))
    for d, tint in [("scifact", "#d0e9e6"), ("nfcorpus", "#fae0d2")]:
        df = rows(d + "_mixture")
        c.setFillColor(HexColor(tint))
        c.setFillAlpha(.8)
        path = c.beginPath()
        path.moveTo(x(0), y(float(df[0]["lo"])))
        for seq, field in [(df, "lo"), (df[::-1], "hi")]:
            for r in seq:
                path.lineTo(x(float(r["p"])), y(float(r[field])))
        path.close()
        c.drawPath(path, stroke=0, fill=1)
        c.setFillAlpha(1)
    line(c, x(0), y(0), x(1), y(0), "#657480", .8)
    for d, color in zip(DATA, [TEAL, RUST]):
        df = rows(d + "_mixture")
        a, b = float(df[0]["delta"]), float(df[-1]["delta"])
        line(c, x(0), y(a), x(1), y(b), color, 1.6)
        if d == "nfcorpus":
            symbol(c, x(-a/(b-a)), y(0), color, True)
            label(c, 53, 89, "13.6%", 7.8, color, True)
            label(c, 134, 123, DATA[d], 8.4, color, True)
        else:
            label(c, 162, 42, DATA[d], 8.4, color, True)
    label(c, 131, 3, "Share of queries assigned to the edit condition", 8, align="center")
    c.save()


def table(name, lines):
    (OUT / (name + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main_tables():
    main = {(r["dataset"], r["method"], r["condition"]): r for r in rows("summary")}
    seeds = {(r["dataset"], r["method"], r["condition"], int(r["seed"])): r for r in rows("seeds")}
    metrics = ("ndcg10", "recall100")
    summary, detail = [], []
    for d in DATA:
        if summary:
            summary.append(r"\midrule")
        for m in METHOD:
            row = [DATA[d] if m == "word" else "", METHOD[m]]
            for c in ("clean", "delete", "swap"):
                for metric in metrics:
                    v = float(main[d,m,c][metric])
                    top = max(float(main[d,k,c][metric]) for k in METHOD)
                    val = f"{v:.4f}"
                    if v == top:
                        val = r"\mathbf{" + val + "}"
                    if c != "clean":
                        val += r"\,{\scriptstyle\pm " + f"{float(main[d,m,c]['sd_'+metric]):.4f}" + "}"
                    row.append("$" + val + "$")
            summary.append(" & ".join(row) + r" \\")
        for c in ("delete", "swap"):
            if detail:
                detail.append(r"\midrule")
            for m in METHOD:
                row = [DATA[d] if m == "word" else "", COND[c] if m == "word" else "", METHOD[m]]
                for s in (11, 23, 37, 53, 71):
                    row.append(" / ".join(f"{float(seeds[d,m,c,s][k]):.4f}" for k in metrics))
                detail.append(" & ".join(row) + r" \\")
    table("summary", summary)
    table("seeds", detail)
    contrasts = []
    for r in rows("paired"):
        if r["method"] != "repair" or r["reference"] != "rrf":
            continue
        if r["condition"] == "clean" and contrasts:
            contrasts.append(r"\midrule")
        row = [DATA[r["dataset"]] if r["condition"] == "clean" else "", COND[r["condition"]],
               "$%+.4f$" % float(r["delta"]), "$[%+.4f, %+.4f]$" % (float(r["lo"]), float(r["hi"])),
               r["wins"], r["ties"], r["losses"]]
        contrasts.append(" & ".join(row) + r" \\")
    table("contrasts", contrasts)


if __name__ == "__main__":
    loss_chart()
    mixture_chart()
    main_tables()
