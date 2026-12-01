"""Build a concise two-page PDF; equations rendered by the project Matplotlib.

Run with the bundled Python (ReportLab):
  python docs/research/build_policy_budget_brief.py
"""
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
WORK=ROOT/'tmp/pdfs/policy-budget-brief'
OUTPUT=ROOT/'output/pdf/policy_budget_and_adaptive_aim_experiments.pdf'
EQUATIONS={
    'noise':r'$\sigma=\frac{\Delta}{\sqrt{2b}}\qquad \mathbb{E}|n|=\sqrt{\frac{2}{\pi}}\,\sigma\approx0.798\sigma$',
    'weights':r'$e_j=\sum_i a_{ji}n_i\qquad r_j=\sqrt{\sum_i a_{ji}^{\,2}}$',
    'range':r'$s_j=\sigma r_j\qquad \mathbb{E}|e_j|=\sqrt{\frac{2}{\pi}}\,s_j=\frac{\Delta r_j}{\sqrt{\pi b}}$',
    'average':r'$R=\frac{1}{K}\sum_{j=1}^{K}r_j\qquad \mathbb{E}[\mathrm{MAE}]=\frac{\Delta R}{\sqrt{\pi b}}$',
    'match':r'$\frac{\Delta_P R_P}{\sqrt{\pi b_P}}=\frac{\Delta_D R_D}{\sqrt{\pi b_D}}$',
    'budget':r'$b_P=b_D\left(\frac{\Delta_P R_P}{\Delta_D R_D}\right)^2=b_D\left(\frac{E_P}{E_D}\right)^2$',
}

if '--math-only' in sys.argv:
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.mathtext import math_to_image
    from matplotlib.font_manager import FontProperties
    WORK.mkdir(parents=True,exist_ok=True)
    for key,expression in EQUATIONS.items():
        math_to_image(expression,WORK/(key+'.png'),prop=FontProperties(size=13),dpi=320,format='png',color='#183247')
    raise SystemExit(0)

subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),__file__,'--math-only'],check=True,cwd=ROOT)
from PIL import Image as PILImage
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,Table,TableStyle,PageBreak,KeepTogether
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.colors import HexColor,white
from reportlab.lib.pagesizes import letter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

fontdir=ROOT/'.venv/Lib/site-packages/matplotlib/mpl-data/fonts/ttf'
for name,file in [('Brief','DejaVuSans.ttf'),('BriefBold','DejaVuSans-Bold.ttf'),('BriefItalic','DejaVuSans-Oblique.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(fontdir/file)))
pdfmetrics.registerFontFamily('Brief',normal='Brief',bold='BriefBold',italic='BriefItalic',boldItalic='BriefBold')
NAVY=HexColor('#183247');TEAL=HexColor('#087E8B');MUTED=HexColor('#526471');PALE=HexColor('#EDF5F5')
styles={
    'title':ParagraphStyle('Title',fontName='BriefBold',fontSize=20,leading=24,textColor=NAVY,spaceAfter=5),
    'subtitle':ParagraphStyle('Subtitle',fontName='Brief',fontSize=9.2,leading=12.5,textColor=MUTED,spaceAfter=8),
    'body':ParagraphStyle('Body',fontName='Brief',fontSize=9.3,leading=12.6,textColor=NAVY,spaceAfter=3),
    'heading':ParagraphStyle('Heading',fontName='BriefBold',fontSize=10.4,leading=14,textColor=TEAL,spaceBefore=4,spaceAfter=3,keepWithNext=True),
    'small':ParagraphStyle('Small',fontName='Brief',fontSize=8.0,leading=11,textColor=MUTED,spaceAfter=4),
    'cell':ParagraphStyle('Cell',fontName='Brief',fontSize=9,leading=12,textColor=NAVY),
    'headercell':ParagraphStyle('HeaderCell',fontName='BriefBold',fontSize=9,leading=12,textColor=white),
}
story=[]
def p(text,style='body'):
    return Paragraph(text,styles[style])
def body(text):story.append(p(text))
def heading(text):story.append(p(text,'heading'))
def equation(key):
    path=WORK/(key+'.png')
    with PILImage.open(path) as im:w,h=im.size
    width=w*72/320;height=h*72/320
    scale=min(1.0,524/width)
    img=Image(str(path),width=width*scale,height=height*scale)
    img.hAlign='LEFT'
    story.extend([Spacer(1,1),img,Spacer(1,4)])
def box(text):
    table=Table([[p(text)]],colWidths=[524])
    table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),PALE),('BOX',(0,0),(-1,-1),.4,HexColor('#CADFE1')),('LEFTPADDING',(0,0),(-1,-1),9),('RIGHTPADDING',(0,0),(-1,-1),9),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
    story.extend([table,Spacer(1,5)])

story.append(p('Policy budget derivation','title'))
story.append(p('Match expected age-range error, then return the saving to adaptive AIM.','subtitle'))

heading('1. Fix the reference and define the budget')
body('Use the <b>same age ranges</b>. <b>b<sub>D</sub></b> is Standard DP\'s age budget; <b>b<sub>P</sub></b> is the required Policy DP age budget. Both are allocated <b>zCDP (ρ) budgets</b>, not ε.')
body('Public operators specify what to measure and how to reconstruct ranges. For example, (1, 1, 0, 0) adds two age bins. Counts are private; these rules are public.')

heading('2. Convert budget into measurement noise')
body('<b>Δ</b> is the measured vector\'s L2 sensitivity; <b>b</b> its budget; <b>σ</b> the independent Gaussian noise standard deviation in each measured coordinate. For zero-mean noise n:')
equation('noise')
body('The factor √(2/π) is an exact Gaussian identity. Expectation averages over fresh noise draws. Four times the budget halves expected error for a fixed strategy.')

heading('3. Combine the signed noises to get a range error')
body('Combine signed noises <b>before</b> taking absolute values: +5 and -4 give error +1. For range j, <b>a<sub>ji</sub></b> is the public weight on measurement noise i:')
equation('weights')
body('<b>r<sub>j</sub></b> summarizes how independent measurement noises combine; <b>s<sub>j</sub></b> is the range-error standard deviation. The weights capture reconstruction-induced correlations:')
equation('range')
body('Example: adding two independent noises with σ = 10 gives expected absolute range error 11.28, rather than 15.96.')

heading('4. Average the errors across ranges')
body('<b>K</b> is the number of ranges; <b>R</b> their average reconstruction factor. Average <b>range-query errors</b>, not individual bin noises:')
equation('average')
body('Range errors may be correlated; averaging their expectations still works.')

heading('5. Equalize the two methods and solve')
body('D/P identify the methods. <b>E<sub>D</sub>/E<sub>P</sub></b> are expected range MAEs calculated at the <b>same reference budget b<sub>D</sub></b>. Equalize the errors:')
equation('match')
equation('budget')
body('The square reverses the 1/√b relationship. Sensitivities <b>do not cancel</b>. If E<sub>D</sub> = 10 and E<sub>P</sub> = 5, then b<sub>P</sub> = b<sub>D</sub>/4. The saving is b<sub>D</sub> - b<sub>P</sub>.')
box('<b>Scope:</b> Matches average expected error under fixed, unbiased linear reconstruction, not every range or the final AIM model. Include public-total corrections in the reconstruction weights.')

story.append(PageBreak())
story.append(p('Next experiments: full adaptive AIM','title'))
story.append(p('Age-only θ = 1 encoded bin | Adult and Diabetes | Same total privacy budget','subtitle'))
box('<b>Research question:</b> Can Policy DP meet Standard DP-level age-range accuracy with a smaller initial age allocation, letting adaptive AIM use the saving to improve three-way accuracy?')

heading('A. Establish full adaptive baselines')
body('Use published AIM\'s workload weights, candidate/capacity rules, adaptive precision, adaptive round count and privacy-budget filter [1]. Replace the current fixed ten-round, 30/10/60 variant.')
body('For Policy DP, calibrate measurement noise, fitting operators and noise-based selection/annealing thresholds consistently. Validate the privacy accounting.')

heading('B. Compare the agreed three configurations')
rows=[['Configuration','Initial age measurement'],
      ['Standard DP AIM','Ordinary full adaptive AIM allocation'],
      ['Policy DP AIM','Policy measurement; ordinary allocation'],
      ['Policy DP AIM + reallocation','Policy measurement; analytically reduced age allocation']]
table=Table([[p(x,'headercell' if i==0 else 'cell') for x in row] for i,row in enumerate(rows)],colWidths=[209,315],hAlign='LEFT')
table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),NAVY),('VALIGN',(0,0),(-1,-1),'TOP'),('ROWBACKGROUNDS',(0,1),(-1,-1),[HexColor('#F1F6F7'),white]),('LINEBELOW',(0,-1),(-1,-1),.4,HexColor('#CADFE1')),('LEFTPADDING',(0,0),(-1,-1),9),('RIGHTPADDING',(0,0),(-1,-1),9),('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8)]))
story.extend([table,Spacer(1,7)])
body('Reduce <b>only the initial age budget</b> using page 1. Leave the saving in the global ledger. AIM chooses subsequent queries, precision and round count; do not prescribe extra measurements.')
body('Starting linear estimates retain <b>30.7% of age\'s allocation on Adult</b> and <b>37.8% on Diabetes</b>. Recompute the absolute saving from full AIM\'s initialization budget. Final-model accuracy matching remains untested.')
body('Two-/three-way measurements need their own error calculation; they do not inherit the age-range saving.')

heading('C. Hold the comparison fair and inspect where budget goes')
body('Match total ρ (or ε and δ), preprocessing, bins, workload weights, capacity rules and seeds. Keep adaptation active in all three configurations. Charge every selection and measurement.')
body('Record final age-range MAE, predeclared age-containing three-way error, all-three-way error, rounds, selected queries, per-query spending and runtime. Report paired seed differences with uncertainty.')

heading('D. Decide whether the transfer worked')
body('Predeclare the allowed age-range deterioration relative to DP. Success requires <b>DP-level range accuracy within that tolerance</b> and <b>better target three-way accuracy</b> than Policy DP without reallocation. Also compare joint error with DP.')
body('If the range target fails or joint accuracy does not improve, report it. More measurements alone do not establish utility improvement.')

heading('References and scope')
story.append(p('[1] McKenna et al. (2022), <link href="https://www.vldb.org/pvldb/vol15/p2599-mckenna.pdf" color="#087E8B">AIM</link>, Algorithms 2-4 and Section 5. [2] Haney et al. (2015), <link href="https://arxiv.org/html/1404.3722" color="#087E8B">Design of Policy-Aware Differentially Private Algorithms</link>. [3] Bun and Steinke (2016), <link href="https://arxiv.org/abs/1605.02065" color="#087E8B">Concentrated Differential Privacy</link>.','small'))
story.append(p('This is a proposed experiment, not a demonstrated joint-accuracy result. The derivation uses public operators, not ratios of final AIM errors. Procedural guidance: PDF and experimental-design skills; Kassis et al. (2026), <link href="https://doi.org/10.48550/arXiv.2609.00065" color="#087E8B">Scientific Agent Skills</link>.','small'))

OUTPUT.parent.mkdir(parents=True,exist_ok=True)
def page(canvas,doc):
    canvas.saveState()
    canvas.setStrokeColor(HexColor('#D6E1E5'));canvas.setLineWidth(.5)
    canvas.line(44,31,568,31)
    canvas.setFont('Brief',7.4);canvas.setFillColor(MUTED)
    canvas.drawString(44,19,'Blowfish / AIM research note | 27 October 2026')
    canvas.drawRightString(568,19,str(doc.page))
    canvas.restoreState()
doc=SimpleDocTemplate(str(OUTPUT),pagesize=letter,rightMargin=44,leftMargin=44,topMargin=36,bottomMargin=42,
    title='Policy Budget Derivation and Adaptive AIM Experiments',author='Research working note')
doc.build(story,onFirstPage=page,onLaterPages=page)
from pypdf import PdfReader
reader=PdfReader(OUTPUT)
assert len(reader.pages)==2,f'Expected two pages; got {len(reader.pages)}'
text='\n'.join(page.extract_text() for page in reader.pages)
assert 'Policy DP AIM + reallocation' in text
assert 'Standard DP AIM + reallocation' not in text
assert 'Sensitivities do not cancel' in text
print('Created',OUTPUT)
print('Pages',len(reader.pages),'Extracted words',len(text.split()),'Bytes',OUTPUT.stat().st_size)
