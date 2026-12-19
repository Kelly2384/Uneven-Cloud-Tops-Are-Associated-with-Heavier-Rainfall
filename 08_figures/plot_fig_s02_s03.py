import argparse
import os
from pathlib import Path
import sys
import pandas as pd
from matplotlib.figure import Figure

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str((root/"05_life_cycle").resolve()))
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
    out.mkdir(parents=True, exist_ok=True)
    save=Figure.savefig
    def highres(self, filename, *args, **kwargs):
        kwargs["dpi"]=600
        return save(self,filename,*args,**kwargs)
    Figure.savefig=highres
    load=plot.load_frames
    def checked_frames(*args,**kwargs):
        frames=load(*args,**kwargs)
        bad={k:v.get("error") for k,v in frames.items() if v.get("error")}
        if bad:
            raise RuntimeError(f"Missing or invalid source frames: {bad}")
        return frames
    plot.load_frames=checked_frames
    for month,tid,stage,name in [
        ("202406","20240616_1044_1124","developing","fig_s02.png"),
        ("202408","20240821_1449_1143","mature","fig_s03.png"),
    ]:
        base = config.lifecycle_dir(month)
        events=pd.read_csv(config.lifecycle_csv(month, "lifecycle"),encoding="utf-8-sig")
        tracks=pd.read_csv(config.lifecycle_csv(month, "tracking"),encoding="utf-8-sig")
        row=events.loc[events.track_id.eq(tid)].iloc[0]
        group=tracks.loc[tracks.track_id.eq(tid)]
        pmr=list(pmr_dir.glob(f"FY3G_PMR*_{row.time_key}_5000M_*.HDF"))
        assert len(pmr)==1,(tid,pmr)
        print("Rendering",name,tid,stage,flush=True)
        plot.draw_event(row,None,group,
                        config.matched_file(month),
                        config.himawari_root / month,out/name,
                        rc_dir=base/"rc_pixels",pmr_path=pmr[0])
        print("Saved",out/name,flush=True)


if __name__ == "__main__":
    main()
