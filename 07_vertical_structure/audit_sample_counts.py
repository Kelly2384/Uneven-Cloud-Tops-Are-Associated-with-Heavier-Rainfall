"""Audit effective sample labels in the final eight-panel Figure 3."""
import sys
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_config import parse_study_args

def main():
    config = parse_study_args()
    combined, samples_path, strong, methods_path = config.products(
        "figure3_combined_stats.npz", "environmental_samples.npz",
        "strong_echo_statistics.npz", "echo_methods_and_validation.json",
    )
    with np.load(combined) as f:
        d={k:f[k] for k in f.files}
    with np.load(samples_path) as f:
        group=3*f['tb_group'].astype(np.int64)+f['sd_group'].astype(np.int64)
        cape=f['cape_j_kg']
        np.testing.assert_array_equal(np.bincount(group,minlength=12).reshape(4,3),d['selected_n'])
        np.testing.assert_array_equal(np.bincount(group[np.isfinite(cape)],minlength=12).reshape(4,3),d['cape_n'])
        for t in range(4):
            for s in range(3):
                values=cape[(group==3*t+s)&np.isfinite(cape)]
                assert float(np.median(values))==float(d['cape_med'][t,s])
    with np.load(strong) as f:
        np.testing.assert_array_equal(d['native_valid_n'],f['radar_n'])
        np.testing.assert_array_equal(d['echo_n'][1],f['strong_n'])
        np.testing.assert_allclose(d['echo_top_quantiles_km'][1],f['top_quantiles_km'],rtol=0,atol=1e-7)
    np.testing.assert_array_equal(d['top_n'],d['echo_n'][0])
    assert np.all(d['echo_n'][1]<=d['echo_n'][0])
    assert np.all(d['echo_n'][0]<=d['native_valid_n'])
    assert np.all(d['cape_n']<=d['selected_n'])
    assert np.all(d['native_valid_n']<=d['selected_n'])
    assert np.all(d['height_n'][np.isfinite(d['med'])]>=30)
    rows=[]
    for t in range(4):
        for s in range(3):
            rows.append(dict(tb_avg_low_k=[233,243,253,263][t],tb_avg_high_k=[243,253,263,273][t],
                             tb_sd_low_k=[0,2,6][s],tb_sd_high_k=[2,6,10][s],
                             matched_n=int(d['selected_n'][t,s]),panel_a_valid_cape_n=int(d['cape_n'][t,s]),
                             panel_b_ge20_echo_n=int(d['top_n'][t,s]),
                             panel_c_valid_radar_n=int(d['native_valid_n'][t,s]),
                             panel_c_ge40_echo_n=int(d['echo_n'][1,t,s]),
                             panel_c_occurrence_percent=float(100*d['echo_n'][1,t,s]/d['native_valid_n'][t,s]),
                             panel_d_ge40_echo_n=int(d['echo_n'][1,t,s])))
    with (config.work_dir/'effective_sample_counts.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report=dict(
        panel_a='n = finite ERA5 CAPE samples after spatiotemporal interpolation.',
        panel_b='n = pixels with at least one finite native radar gate at nonnegative height and reflectivity >=20 dBZ.',
        panel_c='n = pixels with at least one finite native reflectivity/height pair at nonnegative height, including pixels without a >=40-dBZ echo. This is the occurrence denominator.',
        panel_d='n = pixels with at least one finite native radar gate at nonnegative height and reflectivity >=40 dBZ.',
        totals=dict(matched=int(d['selected_n'].sum()),panel_a=int(d['cape_n'].sum()),
                    panel_b=int(d['top_n'].sum()),panel_c=int(d['native_valid_n'].sum()),
                    panel_c_ge40_numerator=int(d['echo_n'][1].sum()),panel_d=int(d['echo_n'][1].sum())),
        checks=dict(cape_counts_reproduced_from_pixel_cache=True,cape_medians_reproduced=True,
                    valid_radar_counts_match_independent_archive=True,
                    ge40_counts_and_heights_match_independent_archive=True,
                    ge20_counts_match_threshold_statistics=True,
                    displayed_profile_medians_have_at_least_30_valid_pixels=True),
        statistics_sha256=hashlib.sha256(combined.read_bytes()).hexdigest())
    (config.work_dir/'effective_sample_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    meta=json.loads(methods_path.read_text(encoding='utf-8'))
    meta['effective_sample_labels']={k:report[k] for k in ('panel_a','panel_b','panel_c','panel_d')}
    meta['effective_sample_totals']=report['totals']
    methods_path.write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    main()
