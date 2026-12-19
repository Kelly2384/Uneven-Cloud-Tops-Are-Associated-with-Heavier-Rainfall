"""Editable Word companion of the verified lifecycle statistics PDF."""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_config import parse_study_args

def main():
    config = parse_study_args()

    from docx import Document
    from docx.shared import Inches, Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    OUT = config.output_dir / "table_s1c"
    rows=json.loads((OUT/'statistics.json').read_text(encoding='utf-8'))['stages']
    doc=Document()
    s=doc.sections[0]
    s.page_width=Pt(595.28);s.page_height=Pt(841.89)
    s.top_margin=s.bottom_margin=Pt(48);s.left_margin=s.right_margin=Pt(52)
    normal=doc.styles['Normal'];normal.font.name='Arial';normal.font.size=Pt(10)
    normal.paragraph_format.space_after=Pt(0)
    normal.paragraph_format.line_spacing=1.12

    def para(text,bold=False,after=8):
        p=doc.add_paragraph();p.add_run(text).bold=bold
        p.paragraph_format.space_after=Pt(after)
        p.paragraph_format.keep_with_next=True
        return p

    def table(headers,widths):
        t=doc.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
        for col,w in zip(t.columns,widths):col.width=Pt(w)
        for c,w,text in zip(t.rows[0].cells,widths,headers):c.width=Pt(w);c.text=text
        return t

    def finish(t,widths):
        borders=OxmlElement('w:tblBorders')
        for name in ['top','left','bottom','right','insideH','insideV']:
            edge=OxmlElement('w:'+name);edge.set(qn('w:val'),'single' if name in ['top','bottom'] else 'nil');edge.set(qn('w:sz'),'7');edge.set(qn('w:color'),'000000');borders.append(edge)
        t._tbl.tblPr.append(borders)
        for i,row in enumerate(t.rows):
            trpr=row._tr.get_or_add_trPr();trpr.append(OxmlElement('w:cantSplit'))
            if i==0:trpr.append(OxmlElement('w:tblHeader'))
            for j,(c,w) in enumerate(zip(row.cells,widths)):
                c.width=Pt(w);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                pr=c._tc.get_or_add_tcPr();mar=OxmlElement('w:tcMar')
                for n,v in [('top',160),('bottom',160),('left',100),('right',100)]:
                    el=OxmlElement('w:'+n);el.set(qn('w:w'),str(v));el.set(qn('w:type'),'dxa');mar.append(el)
                pr.append(mar)
                if i==0:
                    b=OxmlElement('w:tcBorders');edge=OxmlElement('w:bottom');edge.set(qn('w:val'),'single');edge.set(qn('w:sz'),'4');b.append(edge);pr.append(b)
                for p in c.paragraphs:
                    p.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 else WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.keep_with_next=i<len(t.rows)-1
                    for r in p.runs:r.font.name='Arial';r.font.size=Pt(9)

    def mathrun(text):
        r=OxmlElement('m:r');props=OxmlElement('w:rPr');size=OxmlElement('w:sz');size.set(qn('w:val'),'18');props.append(size);r.append(props)
        txt=OxmlElement('m:t');txt.text=text;r.append(txt);return r

    p=para('',after=18);p.add_run('Table. ').bold=True
    p.add_run('Sample characteristics and relationships between near-surface rain rate and TB_SD across cloud life stages.')
    para('(a) Sample characteristics',True)
    widths=[190,100,100,100]
    t=table(['Parameter','Developing','Mature','Dissipating'],widths)
    for label,key in [('Number of precipitation systems','events'),('Number of precipitation pixels','pixels')]:
        cells=t.add_row().cells;cells[0].text=label
        for c,r in zip(cells[1:],rows):c.text=f"{r[key]:,}"
    for label,key,fmt in [('Observed precipitation area (km²)','observed_area_km2',',.0f'),('Near-surface rain rate (mm h⁻¹)','rain_mean','.2f'),('TB_Avg (K)','tb_avg_mean','.2f'),('TB_SD (K)','tb_sd_mean','.2f')]:
        cells=t.add_row().cells;cells[0].text=label
        for c,r in zip(cells[1:],rows):
            a=r['event_summary'][key];c.text=f"{a['mean']:{fmt}} ± {a['sd']:{fmt}}"
    finish(t,widths)
    p=para('(b) TB_SD–rain-rate relationships',True);p.paragraph_format.space_before=Pt(20)
    widths=[80,145,125,65,75]
    t=table(['Life stage','Fitted relationship','95% CI','p-value','n'],widths)
    for label,r in zip(['Developing','Mature','Dissipating'],rows):
        c=t.add_row().cells;c[0].text=label
        m=OxmlElement('m:oMath');m.append(mathrun(f"y = {r['a']:.2f} × "))
        ss=OxmlElement('m:sSup');base=OxmlElement('m:e');base.append(mathrun('10'));sup=OxmlElement('m:sup');sup.append(mathrun(f"{r['b']:.4f}x"));ss.append(base);ss.append(sup);m.append(ss);c[1].paragraphs[0]._p.append(m)
        c[2].text=f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]"
        c[3].text='< 0.001' if r['p']<.001 else f"{r['p']:.3f}"
        c[4].text=f"{r['pixels']:,}"
    finish(t,widths)
    p=doc.add_paragraph('Note. Panel (a) gives event-level means ± standard deviations; observed area = rain-pixel count × 25 km². In panel (b), x = TB_SD (K) and y = near-surface rain rate (mm h⁻¹). CI = 95% confidence interval of slope b; CIs and p-values account for clustering by event; n = precipitation-pixel sample size.')
    p.paragraph_format.space_before=Pt(12)
    for r in p.runs:r.font.size=Pt(9)
    path=OUT/'Table_lifecycle_JJA_final.docx'
    doc.save(path)
    check=Document(path)
    assert len(check.tables)==2 and len(check.tables[0].rows)==7 and len(check.tables[1].rows)==4
    assert len(check._element.xpath('//m:oMath'))==3
    print(path)


if __name__ == "__main__":
    main()
