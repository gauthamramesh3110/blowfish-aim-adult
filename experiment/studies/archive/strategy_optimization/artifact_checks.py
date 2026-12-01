"""Check figure exports and report links using bundled Python, Pillow and pypdf."""
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from PIL import Image
from pypdf import PdfReader

ROOT=Path('experiment/studies/archive/strategy_optimization')


def main():
    manifest=json.loads((ROOT/'analysis/figure_manifest.json').read_text())
    results=[]
    for name,metadata in manifest.items():
        prefix=ROOT/'analysis/figures'/name
        with Image.open(prefix.with_suffix('.png')) as picture:
            assert min(picture.size)>=1000
            assert all(abs(dpi-300)<.1 for dpi in picture.info['dpi'])
            assert picture.mode in ('RGB','RGBA')
            dimensions=picture.size
        svg=ET.parse(prefix.with_suffix('.svg')).getroot()
        assert len(svg.findall('.//{http://www.w3.org/2000/svg}text'))>5,'SVG text must remain editable'
        pdf=PdfReader(prefix.with_suffix('.pdf'))
        assert len(pdf.pages)==1
        assert len(pdf.pages[0].extract_text())>40
        fonts=pdf.pages[0]['/Resources']['/Font'].get_object()
        for font in fonts.values():
            font=font.get_object()
            assert font['/Subtype']!='/Type3'
            descendants=font.get('/DescendantFonts',[font])
            for descendant in descendants:
                descriptor=descendant.get_object()['/FontDescriptor'].get_object()
                assert any(key in descriptor for key in ('/FontFile','/FontFile2','/FontFile3')),'font not embedded'
        assert metadata['source_documents'] and metadata['caption']
        assert all((Path(path)).exists() for path in metadata['source_documents'])
        results.append({'figure':name,'png_pixels':dimensions,'dpi':300,
                        'pdf_pages':1,'embedded_fonts':True,'editable_svg_text':True})
    for document in ('README.md','REPORT.md'):
        text=(ROOT/document).read_text(encoding='utf-8')
        for target in re.findall(r'\]\(([^)]+)\)',text):
            if target.startswith(('http:','https:','#')):continue
            assert (ROOT/target).exists(),(document,target)
    (ROOT/'analysis/artifact_checks.json').write_text(json.dumps(
        {'figures':results,'report_links':'valid','visual_inspection':'recorded separately after rendering'},indent=2)+'\n')
    print(len(results),'figure sets passed export checks; local report links valid')


if __name__=='__main__':main()
