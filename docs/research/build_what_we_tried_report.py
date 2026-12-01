"""Build a short plain-English PDF report of what the Blowfish AIM research tried.

The chart is drawn with the project's Matplotlib; the PDF is laid out with
ReportLab, which lives in a separate bundled Python on this PC:

  .venv/Scripts/python.exe docs/research/build_what_we_tried_report.py --chart
  <python with reportlab> docs/research/build_what_we_tried_report.py

Every number below is copied from a study RESULT.md, README, or analysis CSV.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "tmp/pdfs/what-we-tried"
OUTPUT = ROOT / "output/pdf/blowfish_aim_what_we_tried.pdf"
RECT = ROOT / "experiment/studies/rectangle_frontier/analysis"

# Blowfish / standard DP at rho = 0.01 on Adult (lower than 1 favours Blowfish).
# (label, range ratio, three-way cell ratio)
SUMMARY = [
    ("Age threshold,\nmeasure only", 24.92 / 71.66, 0.161439 / 0.157159),
    ("Age threshold,\npolicy in selection", 24.61 / 71.66, 0.177669 / 0.157159),
    ("Workload frontier\n(age ranges), α=0", 31 / 109, 15.47 / 15.13),
    ("Rectangle frontier\n(6 ordered attrs), α=0", 0.00188 / 0.00309, 0.14916 / 0.14968),
]


def chart():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    WORK.mkdir(parents=True, exist_ok=True)
    labels = [s[0] for s in SUMMARY]
    y = np.arange(len(SUMMARY))
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    h = 0.36
    ax.barh(y - h / 2, [s[1] for s in SUMMARY], h, color="#1d4ed8", label="Range queries")
    ax.barh(y + h / 2, [s[2] for s in SUMMARY], h, color="#9ca3af", label="Three-way cells")
    for yi, s in zip(y, SUMMARY):
        ax.text(s[1] + 0.02, yi - h / 2, f"{s[1]:.2f}", va="center", fontsize=8, color="#1d4ed8")
        ax.text(s[2] + 0.02, yi + h / 2, f"{s[2]:.2f}", va="center", fontsize=8, color="#4b5563")
    ax.axvline(1, color="#111827", linewidth=0.9)
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.3)
    ax.set_xlabel("Blowfish error ÷ standard-DP error  (below 1 = Blowfish better)", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(WORK / "summary.png", dpi=220)


if "--chart" in sys.argv:
    chart()
    raise SystemExit(0)

from PIL import Image as PILImage  # noqa: E402
from reportlab.lib.colors import HexColor, white  # noqa: E402
from reportlab.lib.pagesizes import letter  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import inch  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)

pdfmetrics.registerFont(TTFont("Body", "C:/Windows/Fonts/arial.ttf"))
pdfmetrics.registerFont(TTFont("Body-Bold", "C:/Windows/Fonts/arialbd.ttf"))
pdfmetrics.registerFont(TTFont("Body-Italic", "C:/Windows/Fonts/ariali.ttf"))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic")

INK, MUTED, ACCENT, RULE = HexColor("#111827"), HexColor("#4b5563"), HexColor("#1d4ed8"), HexColor("#d1d5db")
TITLE = ParagraphStyle("t", fontName="Body-Bold", fontSize=18, leading=22, textColor=INK, spaceAfter=4)
SUB = ParagraphStyle("s", fontName="Body", fontSize=9.5, leading=13, textColor=MUTED, spaceAfter=10)
H1 = ParagraphStyle("h1", fontName="Body-Bold", fontSize=12.5, leading=16, textColor=ACCENT,
                    spaceBefore=10, spaceAfter=4)
BODY = ParagraphStyle("b", fontName="Body", fontSize=9.8, leading=13.6, textColor=INK, spaceAfter=5)
BULLET = ParagraphStyle("bl", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=3)
CELL = ParagraphStyle("c", fontName="Body", fontSize=8.6, leading=11, textColor=INK)
CELLB = ParagraphStyle("cb", parent=CELL, fontName="Body-Bold", textColor=white)
CAP = ParagraphStyle("cap", fontName="Body-Italic", fontSize=8.3, leading=11, textColor=MUTED,
                     spaceBefore=2, spaceAfter=8)
BOX = ParagraphStyle("box", parent=BODY, fontSize=9.8, leading=13.6, spaceAfter=0)


def p(text, style=BODY):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(item, BULLET, bulletText="•") for item in items]


def table(rows, widths, bold_rows=()):
    data = [[Paragraph(c, CELLB if r == 0 else CELL) for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    for r in bold_rows:
        style.append(("BACKGROUND", (0, r), (-1, r), HexColor("#eff6ff")))
    t.setStyle(TableStyle(style))
    return t


def figure(path, width):
    w, h = PILImage.open(path).size
    return Image(str(path), width=width, height=width * h / w)


def callout(text):
    t = Table([[Paragraph(text, BOX)]], colWidths=[7.0 * inch])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), HexColor("#eff6ff")),
                           ("LINEBEFORE", (0, 0), (0, -1), 3, ACCENT),
                           ("LEFTPADDING", (0, 0), (-1, -1), 9), ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Body", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(0.75 * inch, 0.5 * inch, "Blowfish AIM research summary · November 2026")
    canvas.drawRightString(7.75 * inch, 0.5 * inch, f"Page {doc.page}")
    canvas.restoreState()


story = [
    p("Blowfish AIM: what we tried and what we learned", TITLE),
    p("A plain-English summary of the October–November 2026 experiments on the Adult dataset. "
      "All comparisons use the same privacy budget (ρ) for both methods.", SUB),

    callout("<b>Short version.</b> We spent most of the time trying to make Blowfish beat standard "
            "differential privacy (DP) on <i>single-cell</i> accuracy. It never did, because the policy "
            "gives no discount on single cells. When we switched to questions the policy <i>does</i> "
            "discount, wide range and rectangle counts, Blowfish was clearly better: about half the "
            "error, with no loss on cell accuracy."),

    p("1. The goal", H1),
    p("AIM builds a synthetic version of a dataset by measuring a set of small tables with added "
      "noise and fitting a model to them. We compared two versions at the same budget:"),
    *bullets([
        "<b>Standard DP</b> protects against changing any one person's whole record.",
        "<b>Blowfish</b> protects against changing one value to a <i>nearby</i> value, for example "
        "age 30–34 to 35–39. Values far apart are not directly protected. Because it protects less, "
        "it can add less noise.",
    ]),
    p("We wanted to know whether that weaker guarantee buys better synthetic data, and for which "
      "kinds of questions."),

    p("2. The key idea we found late", H1),
    p("Under Blowfish, a question gets cheaper only if its answer changes <b>gradually</b> as you "
      "step between nearby values. A count over a wide age range only changes at its two edges, so "
      "it is cheap. A single cell, such as \"ages 30–34, female, high income\", changes sharply at "
      "every edge, so it costs the same as or more than under standard DP. In two dimensions, a "
      "rectangle costs roughly its <b>perimeter</b> under Blowfish but its <b>area</b> under "
      "standard DP."),
    p("Our main accuracy measure, average error over all three-way cells, is exactly the kind of "
      "question Blowfish does not discount. That explains most of what follows."),

    p("3. Phase one: trying to improve cell accuracy", H1),
    p("Each attempt below changed one part of AIM to use the policy. The target was three-way cell "
      "error. Numbers are at ρ=0.01 unless noted."),
    table([
        ["What we tried", "In plain words", "Result"],
        ["Age-group policy", "Protect only changes within age groups (child, adult, senior…).",
         "Exact group totals; fine-age error 0.69×. Cell error unchanged (+1.4%, not significant; separate three-seed run)."],
        ["Age threshold policy", "Protect neighbouring age bins only. Use it when measuring.",
         "Age-range error about 3× lower. Cell error 2.7% higher."],
        ["Policy in selection too", "Also use the policy when choosing what to measure.",
         "Range error the same. Cell error 13% higher."],
        ["Adaptive AIM schedule", "Let AIM choose how many rounds to run.",
         "Cell error 2–5% higher at every budget (not significant)."],
        ["Sensitivity discount", "Bank the savings from cheap age measurements.",
         "Age-table cell error 5.7% lower at ρ=0.0025 only. Overall cell error unchanged."],
        ["Transformed selection, replays", "Several ways to score candidates in the policy's own space.",
         "No gain. Some weightings 7% worse."],
        ["Graph-derived weighted counts", "Add cheap custom age queries for AIM to choose from.",
         "Rarely chosen, or harmful when pushed: 24.2% vs 21.8% cell error for plain Blowfish."],
        ["Optimized strategies", "Search for the best noise strategy for each measurement.",
         "At most 0.37% change. Gains came from adding three-way tables, not the policy."],
    ], [1.45 * inch, 2.55 * inch, 3.0 * inch]),
    p("These are archived in <font face='Courier'>experiment/studies/archive/</font>. The pattern was "
      "the same every time: range questions improved, cell accuracy did not.", CAP),

    p("4. Phase two: matching the question to the policy", H1),
    p("Next we changed what AIM is asked to optimise. We added a weight α. At α=0 AIM targets cells, "
      "as before. At α=1 it targets range questions, and its scoring accounts for how much noise "
      "each arm would add."),
    p("<b>Workload frontier (stopped early).</b> We crossed age ranges with cells of other "
      "attributes, such as age range × race × sex. That was a design mistake. The other attributes "
      "are categorical, so these questions are still sharp and get no discount. As expected, the two "
      "arms tied on this measure. Pure age-range error was still 3–5× lower under Blowfish. The "
      "lesson: compute the expected discount before running a study."),
    p("<b>Rectangle frontier (completed, 90 fits).</b> We fixed the mistake by using rectangles over "
      "pairs of the six ordered attributes: age, hours per week, education, final weight, capital "
      "gain, and capital loss. All of them have neighbour-based policies, so every rectangle should "
      "be discounted. Before fitting we predicted Blowfish's error at about 0.61× standard DP's."),
    KeepTogether([
        table([
            ["Budget ρ", "Rectangle error at α=1 (Blowfish ÷ DP)", "Seeds favouring Blowfish",
             "Cell error at α=0 (Blowfish ÷ DP)"],
            ["0.0025", "0.47", "5 of 5", "0.94 (Blowfish better)"],
            ["0.01 (main test)", "0.55", "5 of 5", "1.00 (tie)"],
            ["0.04", "0.65", "5 of 5", "1.02 (tie)"],
        ], [1.25 * inch, 2.2 * inch, 1.55 * inch, 2.0 * inch], bold_rows=(2,)),
        Spacer(1, 6),
    ]),
    *bullets([
        "<b>Rectangles:</b> Blowfish roughly halves the error, and every seed agrees at every budget.",
        "<b>Bigger rectangles gain more:</b> at ρ=0.01 the ratio falls from 0.87 for single cells to "
        "about 0.35 for rectangles over 64 cells, as the perimeter-versus-area idea predicts.",
        "<b>Cells:</b> no cost. Cell error is the same at ρ=0.01 and 0.04, and slightly better for "
        "Blowfish at the smallest budget.",
        "<b>Optimising for rectangles did not help.</b> Setting α=1 made both rectangle and cell error "
        "<i>worse</i> in both arms. The Blowfish advantage was already there at α=0. It comes from "
        "cheaper measurement noise, not from the new scoring rule.",
    ]),
    KeepTogether([
        figure(RECT / "area_ratio.png", 7.0 * inch),
        p("Rectangle error ratio by rectangle size. Below 1 means Blowfish is better; the gap widens "
          "as rectangles get larger.", CAP),
    ]),

    KeepTogether([
        p("5. The overall picture", H1),
        figure(WORK / "summary.png", 6.6 * inch),
        p("Blowfish ÷ standard-DP error at ρ=0.01 on Adult, across the main comparisons. Blue bars "
          "are range questions (age ranges for the first three, rectangles for the last). Grey bars "
          "are three-way cells.", CAP),
    ]),

    p("6. What we learned", H1),
    *bullets([
        "<b>Blowfish helps range-style questions, not cell-style ones.</b> This follows from the "
        "theory and held in every experiment.",
        "<b>We aimed at the wrong target for too long.</b> Phase one kept changing the mechanism "
        "while measuring the one thing the policy cannot improve.",
        "<b>Work out the expected discount first.</b> It is cheap to compute from the public policy, "
        "and it would have flagged both the phase-one target and the workload-frontier design.",
        "<b>The comparison has a caveat.</b> The two methods protect different things. Blowfish does "
        "not protect far-apart values, so \"same budget\" is not the same guarantee.",
    ]),

    p("7. Open questions", H1),
    *bullets([
        "Why does targeting rectangles (α=1) hurt? AIM then runs about half as many rounds and puts "
        "almost all its budget on two-way tables. We have not tested this explanation.",
        "Does the rectangle result hold on the BRFSS Diabetes dataset?",
        "Can the savings from cheap range measurements ever buy better cell accuracy above the "
        "smallest budget?",
    ]),
    p("Limits: one main dataset, five seeds per setting, fixed bins, and no correction for "
      "multiple comparisons.", CAP),
]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
doc = SimpleDocTemplate(str(OUTPUT), pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                        topMargin=0.7 * inch, bottomMargin=0.75 * inch,
                        title="Blowfish AIM: what we tried and what we learned",
                        author="Gautham Ramesh Babu")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(OUTPUT)
