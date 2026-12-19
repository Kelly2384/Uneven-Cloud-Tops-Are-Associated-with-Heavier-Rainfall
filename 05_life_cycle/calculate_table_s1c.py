"""Create the final stage table from reviewed events and exact pixel ownership."""
import sys
import argparse
import os
import ast
import csv
import json
from pathlib import Path
from collections import Counter
import h5py
import numpy as np
from scipy.stats import linregress, t

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_config import add_study_args, config_from_args

STAGES=['developing','mature','dissipating']
LABELS=['Developing','Mature','Dissipating']

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_study_args(parser, lifecycle=True)
    parser.add_argument("--selected-cases", type=Path)
    parser.add_argument("--no-pdf", action="store_true",
                        help="Write the statistics and audit without the optional PDF.")
    args = parser.parse_args()
    config = config_from_args(parser, args)
    selected_cases = args.selected_cases or config.reference_dir / "selected_cases.csv"
    with selected_cases.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["month"] in config.months]
    if {r["month"] for r in rows} != set(config.months):
        raise ValueError("The reviewed case list has no events for one or more requested months.")
    if any(sum(r["life_stage"] == stage for r in rows) < 2 for stage in STAGES):
        raise ValueError("The clustered regression needs at least two events per stage.")
    assert len({r['track_id'] for r in rows})==len(rows)
    handles={}; event_maps={}; records=[]; chunks={s:[] for s in STAGES}; seen={}; types=Counter()
    for r in rows:
        month=r['month']; stage=r['life_stage']; tid=r['track_id']; key,mid=tid.rsplit('_',1)
        base = config.lifecycle_dir(month)
        if month not in handles:
            handles[month] = h5py.File(config.matched_file(month), "r")
            with config.lifecycle_csv(month, "lifecycle").open(encoding="utf-8-sig", newline="") as stream:
                event_maps[month] = {x["track_id"]: x for x in csv.DictReader(stream)}
        e=event_maps[month][tid]; g=handles[month][key]
        with np.load(base/'rc_pixels'/f'{key}.npz') as z:
            for a,b in [('lon','lon'),('lat','lat'),('precip_near_surface','precip')]:
                assert np.array_equal(g[a][:],z[b],equal_nan=True),(tid,a)
            mask=z['owner']==int(mid)
        ids=np.asarray(ast.literal_eval(e['original_system_ids']),dtype=int)
        original=np.isin(g['system_id'][:],ids)
        assert not np.any(mask & ~original),(tid,'unexpected original system')
        assert set(np.unique(g['system_id'][:][mask]).astype(int))==set(ids),(tid,'missing original system')
        if e['event_type']=='1to1':
            assert np.array_equal(mask,original),(tid,'one-to-one mismatch')
        assert mask.sum()==int(e['n_pixels']),(tid,'count mismatch')
        used=seen.setdefault((month,key),np.zeros(len(mask),bool))
        assert not np.any(used&mask),(tid,'duplicate pixel across events')
        used |= mask
        rain=g['precip_near_surface'][:][mask].astype(float)
        avg=g['tb_mean'][:][mask].astype(float); sd=g['tb_std'][:][mask].astype(float)
        valid=np.isfinite(rain)&np.isfinite(avg)&np.isfinite(sd)&(rain>0)
        assert valid.all(),(tid,'invalid selected data')
        record={'track_id':tid,'stage':stage,'month':month,'event_type':e['event_type'],
                'original_system_ids':e['original_system_ids'],'n_pixels':int(mask.sum()),
                'observed_area_km2':int(mask.sum())*25.,'rain_mean':float(rain.mean()),
                'tb_avg_mean':float(avg.mean()),'tb_sd_mean':float(sd.mean()),
                'system_id_check':'passed','pixel_order_check':'passed'}
        records.append(record); chunks[stage].append((sd,np.log10(rain))); types[e['event_type']]+=1
    for f in handles.values(): f.close()
    result=[]
    for stage in STAGES:
        rr=[r for r in records if r['stage']==stage]
        x=np.concatenate([c[0] for c in chunks[stage]]); y=np.concatenate([c[1] for c in chunks[stage]])
        fit=linregress(x,y); n=len(x); G=len(rr)
        # Cluster-robust covariance for the original log-linear model; events are clusters.
        X=np.column_stack([np.ones(n),x]); bread=np.linalg.inv(X.T@X); meat=np.zeros((2,2))
        for xx,yy in chunks[stage]:
            xxmat=np.column_stack([np.ones(len(xx)),xx])
            score=xxmat.T@(yy-fit.intercept-fit.slope*xx)
            meat+=np.outer(score,score)
        cov=(G/(G-1))*((n-1)/(n-2))*bread@meat@bread
        se=float(np.sqrt(cov[1,1])); crit=t.ppf(.975,G-1)
        result.append({'stage':stage,'events':G,'pixels':n,'a':float(10**fit.intercept),'b':float(fit.slope),
            'ci_low':float(fit.slope-crit*se),'ci_high':float(fit.slope+crit*se),
            'p':float(2*t.sf(abs(fit.slope/se),G-1)),'r_squared_log10':float(fit.rvalue**2),
            'event_summary':{k:{'mean':float(np.mean([r[k] for r in rr])),
                                 'sd':float(np.std([r[k] for r in rr],ddof=1))}
                             for k in ['observed_area_km2','rain_mean','tb_avg_mean','tb_sd_mean']}})
    output = config.output_dir / "table_s1c"
    output.mkdir(parents=True, exist_ok=True)
    payload={'months': list(config.months), 'method':'log10(R)=intercept+b*TB_SD; pixel OLS, event-cluster robust CI and two-sided p, df=G-1',
             'population':'All owned precipitation pixels of manually selected systems; no extra MERSI TB or regional pixel filter',
             'descriptive_weighting':'Equal event weights; mean +/- between-event sample SD',
             'area':'Observed rain-pixel count times nominal 25 km2; not whole-cloud area',
             'validation':{'events':len(records),'pixel_total':sum(r['n_pixels'] for r in records),'event_types':dict(types),
                           'source_ids_and_order':'all passed','duplicate_pixels':0},'stages':result}
    (output/'statistics.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    with (output/'event_audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    if not args.no_pdf:
        make_pdf(result, output)
    print(json.dumps(payload,ensure_ascii=False,indent=2))

def make_pdf(result, output):
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    import pdfplumber

    font_dir = Path(os.environ.get("STUDY_FONT_DIR", Path(os.environ.get("WINDIR", "")) / "Fonts"))
    pdfmetrics.registerFont(TTFont('Arial', str(font_dir / 'arial.ttf')))
    pdfmetrics.registerFont(TTFont('Arial-Bold', str(font_dir / 'arialbd.ttf')))
    pdfmetrics.registerFontFamily('Arial',normal='Arial',bold='Arial-Bold',italic='Arial',boldItalic='Arial-Bold')
    body=ParagraphStyle('body',fontName='Arial',fontSize=10,leading=14)
    small=ParagraphStyle('small',parent=body,fontSize=9,leading=12)
    center=ParagraphStyle('center',parent=small,alignment=1)
    def P(s,style=small):return Paragraph(s,style)
    def table(data,widths):
        tab=Table(data,colWidths=widths,hAlign='LEFT')
        tab.setStyle(TableStyle([('FONTNAME',(0,0),(-1,-1),'Arial'),('FONTSIZE',(0,0),(-1,-1),9),
             ('LINEABOVE',(0,0),(-1,0),.85,colors.black),('LINEBELOW',(0,0),(-1,0),.5,colors.black),
             ('LINEBELOW',(0,-1),(-1,-1),.85,colors.black),('ALIGN',(1,0),(-1,-1),'CENTER'),
             ('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),9),
             ('BOTTOMPADDING',(0,0),(-1,-1),9),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5)]))
        return tab
    story=[P('<b>Table.</b> Sample characteristics and relationships between near-surface rain rate and TB_SD across cloud life stages.',body),Spacer(1,18),P('<b>(a) Sample characteristics</b>',body),Spacer(1,8)]
    data=[[P('Parameter')]+[P(s,center) for s in LABELS],
          [P('Number of precipitation systems')]+[str(r['events']) for r in result],
          [P('Number of precipitation pixels')]+[f"{r['pixels']:,}" for r in result]]
    for label,key,fmt in [('Observed precipitation area (km<super>2</super>)','observed_area_km2',',.0f'),
                           ('Near-surface rain rate (mm h<super>-1</super>)','rain_mean','.2f'),
                           ('TB_Avg (K)','tb_avg_mean','.2f'),('TB_SD (K)','tb_sd_mean','.2f')]:
        data.append([P(label)]+[P(f"{r['event_summary'][key]['mean']:{fmt}} ± {r['event_summary'][key]['sd']:{fmt}}",center) for r in result])
    story += [table(data,[190,100,100,100]),Spacer(1,22),P('<b>(b) TB_SD–rain-rate relationships</b>',body),Spacer(1,8)]
    data=[[P(s,center) for s in ['Life stage','Fitted relationship','95% CI','p-value','n']]]
    for label,r in zip(LABELS,result):
        p='< 0.001' if r['p']<.001 else f"{r['p']:.3f}"
        data.append([P(label),P(f"y = {r['a']:.2f} × 10<super>{r['b']:.4f}x</super>",center),
                     P(f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]",center),P(p,center),P(f"{r['pixels']:,}",center)])
    story += [table(data,[80,145,125,65,75]),Spacer(1,14),P('Note. Panel (a) gives event-level means ± standard deviations; observed area = rain-pixel count × 25 km<super>2</super>. In panel (b), x = TB_SD (K) and y = near-surface rain rate (mm h<super>-1</super>). CI = 95% confidence interval of slope b; CIs and p-values account for clustering by event; n = precipitation-pixel sample size.',small)]
    path=output/'Table_lifecycle_JJA_final.pdf'
    SimpleDocTemplate(str(path),pagesize=A4,leftMargin=52,rightMargin=52,topMargin=48,bottomMargin=48,title='Cloud life stage statistics').build(story)
    with pdfplumber.open(path) as pdf:
        assert len(pdf.pages)==1,'Unexpected pagination'
        pdf.pages[0].to_image(resolution=140).save(output/'table_preview.png')

if __name__=='__main__':main()
