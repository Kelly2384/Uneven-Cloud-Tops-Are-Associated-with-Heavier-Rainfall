import sys
import argparse
import os
from pathlib import Path
import sys,json
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'05_life_cycle'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_config import add_study_args, config_from_args

import plot_track_sequence as plot
def main():
    parser = argparse.ArgumentParser()
    add_study_args(parser, lifecycle=True, select_months=False)
    parser.add_argument("--pmr-dir", type=Path)
    args = parser.parse_args()
    config = config_from_args(parser, args)
    pmr_dir = args.pmr_dir or Path(os.environ.get("LIFECYCLE_PMR_DIR") or
                                  config.data_root / "PMR" / "cloud_example")
    out = config.output_dir
    tid='20240601_0231_1217'
    month = tid[:6]
    base = config.lifecycle_dir(month)
    row=pd.read_csv(config.lifecycle_csv(month, "lifecycle")).set_index('track_id').loc[tid]
    tracks=pd.read_csv(config.lifecycle_csv(month, "tracking"))
    group=tracks[tracks.track_id.eq(tid)]
    h5=config.matched_file(month)
    h9=config.himawari_root / month
    pmr=next(pmr_dir.glob('*20240601_0231*'))
    frames=plot.load_frames(group,h9)
    assert all(not f.get('error') for f in frames.values()), 'Missing frame'
    old=plot.event_extent(row,group,h5,frames,rc_dir=base/'rc_pixels')
    bounds=[]
    for t in group.itertuples():
     f=frames[int(t.step)]
     yy,xx=np.where(f['labels']==int(t.mcs_id))
     bounds.append([float(f['lon1d'][xx].min()),float(f['lon1d'][xx].max()),float(f['lat1d'][yy].min()),float(f['lat1d'][yy].max())])
    edges=plot.read_pmr_swath_edges(pmr,(90,120,10,35))
    xs=[]
    for lon,lat in edges:
     good=np.isfinite(lon)&(abs(lat-float(row.centroid_lat))<0.15)
     xs.append(float(np.nanmedian(lon[good])))
    cx=float(np.mean(xs))
    # Reduce the previous view span by 20%; retain a 1-degree west cloud margin.
    previous_lo=min(b[0] for b in bounds)-1.5
    previous_width=2*(cx-previous_lo)
    width=0.8*previous_width
    lo=min(b[0] for b in bounds)-1.0
    hi=lo+width
    # Preserve the original longitude/latitude span ratio in the square panels.
    original_ratio=(old[1]-old[0])/(old[3]-old[2])
    ycenter=0.5*(min(b[2] for b in bounds)+max(b[3] for b in bounds))
    yspan=(hi-lo)/original_ratio
    ylo=ycenter-yspan/2
    yhi=ycenter+yspan/2
    assert np.isclose((hi-lo)/(yhi-ylo),original_ratio)
    extent=(lo,hi,ylo,yhi)
    assert all(lo<b[0]<b[1]<hi and ylo<b[2]<b[3]<yhi for b in bounds)
    print('Original extent',old,'New extent',extent,'Swath center',cx,flush=True)
    plot.load_frames=lambda *a,**k: frames
    out.mkdir(parents=True, exist_ok=True)
    out = out / "fig_s04.png"
    plot.draw_event(row,None,group,h5,h9,out,rc_dir=base/'rc_pixels',pmr_path=pmr,extent_override=extent,output_dpi=600)
    from PIL import Image
    im=Image.open(out)
    meta={'track_id':tid,'extent_before':old,'extent_after':extent,'cloud_bounds':bounds,'dpi':im.info.get('dpi'),'size':im.size,'swath_center_longitude':cx}
    out.with_suffix('.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved',out,meta,flush=True)


if __name__ == "__main__":
    main()
