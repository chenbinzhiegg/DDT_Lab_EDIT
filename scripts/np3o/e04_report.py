"""Verify signs independently of the evaluator and retain the positive control."""
import csv
import sys
from pathlib import Path
import numpy as np


def report(root):
    rows = []
    for seed in sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit()):
        d = np.load(root/str(seed)/f'base_s{seed}_play.npz')
        safety = ['no_fall','no_premature_reset','no_nonwheel_contact','no_self_contact','no_exceedance']
        safe = np.logical_and.reduce([d['cond_'+k] for k in safety])
        rest = np.logical_and.reduce([d[k] for k in d.files if k.startswith('cond_')
            and k not in ('cond_air_angle_in_range','cond_final_heading_in_range')])
        for i,name in enumerate(('source','actor','mirror','edited')):
            sl = slice(i*64,(i+1)*64)
            air,final = d['air_deg'][sl],d['final_heading_deg'][sl]
            def score(target):
                return rest[sl] & (abs(air-target)<=5) & (abs(final-target)<=5)
            assert np.array_equal(score(-90),d['pass_all'][sl])
            rows.append([seed,name,score(90).sum(),score(-90).sum(),(~safe[sl]).sum(),
                         (~d['cond_no_exceedance'][sl]).sum(),(~d['cond_no_fall'][sl]).sum(),
                         *[round(float(np.nanmean(v)),3) for v in (air,final,d['post_offset_max_deg'][sl])],
                         round(float(np.nanpercentile(d['dual_peak_N'][sl],95)),1)])
    with (root/'scores.csv').open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow('seed arm plus90 minus90 unsafe exceed fall air final post impact_p95'.split())
        w.writerows(rows)
    for r in rows:
        print(*r)


if __name__=='__main__':
    report(Path(sys.argv[1]))
