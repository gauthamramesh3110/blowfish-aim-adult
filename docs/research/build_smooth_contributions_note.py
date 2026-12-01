"""Build the discussion note PDF from its Markdown source.

Run with a Python environment containing reportlab. Output is in output/pdf/.
"""
from pathlib import Path
import re
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs/research/SMOOTH_CONTRIBUTIONS_FOR_AIM_2026-11-25.md"
OUT = ROOT / "output/pdf/smooth_contributions_for_blowfish_aim.pdf"
FONT = Path("C:/Windows/Fonts")
for name, file in [("Note", "arial.ttf"), ("NoteBold", "arialbd.ttf"), ("NoteItalic", "ariali.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONT / file)))
pdfmetrics.registerFontFamily("Note", normal="Note", bold="NoteBold", italic="NoteItalic")

INK = colors.HexColor("#17212f")
BLUE = colors.HexColor("#164b76")
MUTED = colors.HexColor("#526172")
RULE = colors.HexColor("#d8e1e9")
STYLES = {
    "title": ParagraphStyle("title", fontName="NoteBold", fontSize=19, leading=23, textColor=INK, spaceAfter=7),
    "body": ParagraphStyle("body", fontName="Note", fontSize=10.2, leading=13.4, textColor=INK, spaceAfter=7),
    "heading": ParagraphStyle("heading", fontName="NoteBold", fontSize=12.0, leading=15, textColor=BLUE, spaceBefore=9, spaceAfter=5, keepWithNext=True),
    "cell": ParagraphStyle("cell", fontName="Note", fontSize=9.0, leading=11.3, textColor=INK),
    "head": ParagraphStyle("head", fontName="NoteBold", fontSize=9.0, leading=11.3, textColor=colors.white),
    "small": ParagraphStyle("small", fontName="Note", fontSize=8.2, leading=10.4, textColor=MUTED, spaceAfter=4),
}

def markup(text):
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(text))

def paragraph(text, style="body"):
    return Paragraph(markup(text), STYLES[style])

def table(rows):
    n = len(rows[0])
    if n == 5:
        widths = [156, 87, 87, 87, 87]
    elif n == 4:
        widths = [36, 217, 251]
    elif n == 3:
        if rows[0][0] == "Arm":
            widths = [34, 230, 240]
        elif rows[0][0] == "Threshold":
            widths = [105, 108, 291]
        else:
            widths = [144, 260, 100]
    else:
        widths = [504 / n] * n
    data = [[paragraph(cell, "head" if i == 0 else "cell") for cell in row] for i, row in enumerate(rows)]
    obj = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    obj.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), BLUE),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("LEFTPADDING", (0,0), (-1,-1), 6),
        ("RIGHTPADDING", (0,0), (-1,-1), 6),
        ("TOPPADDING", (0,0), (-1,-1), 5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 5),
        ("LINEBELOW", (0,1), (-1,-1), 0.4, RULE),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#f1f6fa"), colors.white]),
    ]))
    return obj

def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.line(54, 43, 558, 43)
    canvas.setFillColor(MUTED)
    canvas.setFont("Note", 8)
    canvas.drawString(54, 30, "Smooth contributions for Blowfish AIM | Discussion proposal | 25 Nov 2026")
    canvas.drawRightString(558, 30, str(doc.page))
    canvas.restoreState()

lines = SOURCE.read_text(encoding="utf-8").splitlines()
story = []
i = 0
while i < len(lines):
    line = lines[i].strip()
    if not line:
        i += 1
        continue
    if line == "<!-- pagebreak -->":
        story.append(PageBreak())
        i += 1
        continue
    if line.startswith("# "):
        story.append(paragraph(line[2:], "title"))
        i += 1
        continue
    if line.startswith("## "):
        story.append(paragraph(line[3:], "heading"))
        i += 1
        continue
    if line.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                rows.append(cells)
            i += 1
        story.extend([table(rows), Spacer(1, 8)])
        continue
    parts = [line]
    i += 1
    while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|", "<!--")):
        parts.append(lines[i].strip())
        i += 1
    text = " ".join(parts)
    style = "small" if text.startswith(("Preparation:", "Discussion proposal")) else "body"
    story.append(paragraph(text, style))
OUT.parent.mkdir(parents=True, exist_ok=True)
doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=54, rightMargin=54,
                        topMargin=43, bottomMargin=56,
                        title="Smooth contributions for Blowfish AIM",
                        author="Gautham Ramesh Babu", subject="Discussion proposal on smoothing, threshold privacy and reconstruction")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(OUT)
