"""Build the simple one-page accounting pilot PDF from saved evidence."""
import argparse
import json
import reportlab
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,KeepTogether
from pypdf import PdfReader
from experiment.studies.adaptive_accounting import common

PIN="484021b8cb10a53dd319d7930ec9596639dd0884c5eba36f973d2525fcd7fc65"


def main(output=None,font="auto"):
    root=common.ROOT
    folder=common.STUDY/"results/pilot"/PIN[:12]/"adult"
    paths=[folder/f"{a}-rho0.01-seed9000.json" for a in ("scalar","attribute")]
    paths.append(folder/"scalar_refit-rho0.01-seed9000.json")
    a,b,c=[json.loads(p.read_text()) for p in paths]
    assert a["metadata"]==b["metadata"]==c["metadata"]
    assert a["metadata"]["fingerprint"]==common.fingerprint()==PIN
    assert a["metadata"]["rows"]==32561
    ae=a["outcome"]["metrics"]["workload_error"]
    be=b["outcome"]["metrics"]["workload_error"]
    ce=c["scalar_refit_error"]
    improvement=100*(1-be/ae)
    assert round(improvement)==21
    output=Path(output) if output else root/"output/pdf/aim_attribute_accounting_simple_report.pdf"
    if output.exists(): raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    fonts=Path("C:/Windows/Fonts")
    portable=font=="portable" or not (fonts/"calibri.ttf").is_file()
    if portable:
        fonts=Path(reportlab.__file__).resolve().parent/"fonts"
        normal,bold="Vera.ttf","VeraBd.ttf"
    else: normal,bold="calibri.ttf","calibrib.ttf"
    pdfmetrics.registerFont(TTFont("Report",str(fonts/normal)))
    pdfmetrics.registerFont(TTFont("ReportBold",str(fonts/bold)))
    pdfmetrics.registerFontFamily("Report",normal="Report",bold="ReportBold",italic="Report",boldItalic="ReportBold")
    ink=colors.HexColor("#202B36");blue=colors.HexColor("#145A7D")
    body=ParagraphStyle("body",fontName="Report",fontSize=10.5 if portable else 11.2,leading=13.3 if portable else 14.2,textColor=ink,spaceAfter=6)
    title=ParagraphStyle("title",parent=body,fontName="ReportBold",fontSize=20,leading=24,spaceAfter=4)
    subtitle=ParagraphStyle("subtitle",parent=body,fontSize=10,leading=12,textColor=colors.HexColor("#586572"),spaceAfter=12)
    heading=ParagraphStyle("heading",parent=body,fontName="ReportBold",fontSize=12,leading=15,textColor=blue,spaceBefore=6,spaceAfter=4)
    small=ParagraphStyle("small",parent=body,fontSize=9.2,leading=11,textColor=colors.HexColor("#586572"))
    callout=ParagraphStyle("callout",parent=body,fontName="ReportBold",fontSize=12,leading=15,textColor=blue,spaceAfter=0)
    story=[]
    def para(text,style=body): story.append(Paragraph(text,style))
    def section(text): para(text,heading)
    para("Using more of AIM's privacy budget",title)
    para("A simple report on the Adult dataset pilot | December 1, 2026",subtitle)
    section("What are we testing?")
    para("AIM builds a model for synthetic data by choosing tables of counts, adding noise, and updating the model. "
         "We ask: <b>does tracking privacy spending separately for each field improve accuracy?</b> "
         "Both versions use our existing adaptive Blowfish AIM with Haney's transform.")
    section("How is the budget matched?")
    para("Our Blowfish policy protects an allowed change to <b>one field of one person's record at a time</b>, "
         "while the other fields stay fixed. Both versions must meet the same privacy cap of <b>0.01</b> for each protected change.")
    para("<b>We do not divide 0.01 among the fields.</b> Each field has a cap of 0.01. "
         "For example, an age measurement costing 0.003 and an income measurement costing 0.003 use "
         "0.006 in the shared budget, but only 0.003 on each field's account. "
         "A joint age-income measurement charges its full cost to both fields. "
         "Privately choosing the next measurement charges every field.")
    section("What did we compare?")
    para("<b>Shared budget (baseline):</b> adds every selection and measurement cost into one budget. "
         "It already adapts measurement precision during the run.<br/>"
         "<b>Baseline + extra fitting:</b> uses the same noisy measurements, with 7,000 extra model-fitting steps. "
         "This checks whether more computation alone helps.<br/>"
         "<b>Attribute budgets:</b> tracks each field separately and continues while all field caps are respected.")
    section("What happened on Adult?")
    para("We used all 32,561 records and 14 fields. Error measures how well the fitted model answers count "
         "questions involving three fields at once, averaged over all 364 such tables. <b>Lower is better.</b>")
    data=[["Method","Rounds","Error"],
          ["Shared budget (baseline)","25",f"{ae:.5f}"],
          ["Baseline + extra fitting","25",f"{ce:.5f}"],
          ["Attribute budgets","32",f"{be:.5f}"]]
    table=Table(data,colWidths=[328,76,120],hAlign="LEFT")
    table.setStyle(TableStyle([
        ("FONTNAME",(0,0),(-1,-1),"Report"),("FONTSIZE",(0,0),(-1,-1),11),
        ("FONTNAME",(0,0),(-1,0),"ReportBold"),("BACKGROUND",(0,0),(-1,0),colors.HexColor("#EAF0F5")),
        ("TEXTCOLOR",(0,0),(-1,-1),ink),("ALIGN",(1,0),(-1,-1),"RIGHT"),
        ("LEFTPADDING",(0,0),(-1,-1),9),("RIGHTPADDING",(0,0),(-1,-1),9),
        ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
        ("LINEBELOW",(0,0),(-1,0),.6,colors.HexColor("#C9D5DF")),
        ("BACKGROUND",(0,3),(-1,3),colors.HexColor("#F0F7F2")),("FONTNAME",(0,3),(-1,3),"ReportBold")]))
    story.append(table);story.append(Spacer(1,8))
    para("Attribute accounting produced about 21% lower error, even against the extra-fitting control.",callout)
    story.append(Spacer(1,7))
    para("The baseline stopped with its busiest field at only <b>56% of its cap</b>. Attribute accounting "
         "continued to 32 rounds and reached the cap. Its summed release cost was 0.02812; this is allowed "
         "because no individual field exceeded 0.01. The comparison uses the same one-field Blowfish policy, not whole-record DP.")
    section("What can we conclude?")
    para("<b>This is one paired run, so the improvement is promising but not confirmed.</b> "
         "The next step is 20 paired runs with different random seeds. We will check whether the gain is consistent "
         "and remains after the extra-fitting control. We scored the fitted model, before sampling synthetic rows.")
    def footer(canvas,doc):
        canvas.saveState();canvas.setStrokeColor(colors.HexColor("#D8DFE5"));canvas.setLineWidth(.5)
        canvas.line(44,32,568,32)
        canvas.setFont("Report",8);canvas.setFillColor(colors.HexColor("#687480"))
        canvas.drawString(44,20,"Source: saved adaptive AIM Adult pilot | privacy cap 0.01 | random seed 9000")
        canvas.drawRightString(568,20,"1")
        canvas.restoreState()
    doc=SimpleDocTemplate(str(output),pagesize=letter,rightMargin=44,leftMargin=44,
                          topMargin=36,bottomMargin=42,title="AIM attribute accounting: simple pilot report",
                          author="Blowfish AIM research",pageCompression=1)
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    reader=PdfReader(output)
    assert len(reader.pages)==1,f"Report must be one page, got {len(reader.pages)}"
    text=reader.pages[0].extract_text()
    for token in ("0.14745","0.14732","0.11639","7,000","0.02812","not confirmed","20 paired"):
        assert token in text,token
    assert "\u25a0" not in text
    provenance=dict(pdf=output.name,pages=1,word_count=len(text.split()),source_fingerprint=PIN,
                    sources_sha256={str(p.relative_to(root)):common.sha(p) for p in paths},
                    script_sha256=common.sha(Path(__file__)),pdf_sha256=common.sha(output),
                    content_validation="passed",visual_validation="render and inspect separately")
    output.with_suffix(".provenance.json").write_text(json.dumps(provenance,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(dict(output=str(output),pages=1,words=len(text.split())),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--font",choices=["auto","portable"],default="auto")
    args=parser.parse_args();main(args.output,args.font)
