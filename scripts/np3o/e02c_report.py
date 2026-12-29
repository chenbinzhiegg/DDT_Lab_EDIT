import csv
from pathlib import Path
import sys
import numpy as np


def report(root):
    rows, events = [], []
    for seed in sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit()):
        folder = root/str(seed)
        data = np.load(folder/'switch.npz')
        metrics = np.load(folder/f'base_s{seed}_play.npz')
        x = data['trace']
        assert x.shape==(149,6,192,50) and np.isfinite(x).all()
        def metric(key):
            return metrics[key].reshape(6,192)
        bad = ~np.logical_and.reduce([metric('cond_no_'+k) for k in (
            'fall','exceedance','self_contact','nonwheel_contact','premature_reset')])
        for i,name in enumerate(data['arms']):
            rows.append([seed,name,metric('pass_all')[i].sum(),bad[i].sum(),
                         (~metric('cond_no_fall')[i]).sum(),(~metric('cond_no_exceedance')[i]).sum(),
                         metric('cond_final_heading_in_range')[i].sum(),
                         metric('cond_final_yaw_rate_lt_0_5')[i].sum(),
                         (x[:,i,:,1]!=0).any(0).sum()])
        for k,(label,on,off,phase) in enumerate(data['events']):
            truth,mode,det = x[:,3,k,:3].T.astype(int)
            assert np.array_equal(mode,det)
            assert np.all(truth==label*((np.arange(149)>=on)&(np.arange(149)<off)))
            assert np.array_equal(x[:,2,k,1],truth)
            hit = np.flatnonzero(mode[on:off]==label)
            clear = np.flatnonzero(np.convolve((mode[off:]==0).astype(int),np.ones(5),'valid')==5)
            events.append([seed,k,'ABCDEF'[label-1],phase,on,off,
                           hit[0]*20 if len(hit) else -1,clear[0]*20 if len(hit) and len(clear) else -1,
                           int((mode[:on]!=0).any()),int((mode[-5:]==0).all()),
                           int(metric('pass_all')[3,k]),int(bad[3,k]),int(metric('cond_final_heading_in_range')[3,k])])
    for name,header,values in [
        ('scores','seed arm pass unsafe fall exceed final_heading final_rate ever_active',rows),
        ('events','seed env case phase on off detect_ms return_ms false_before end_base pass unsafe final_heading',events)]:
        with (root/(name+'.csv')).open('w') as f:
            w = csv.writer(f,lineterminator='\n')
            w.writerow(header.split())
            w.writerows(values)
    for r in rows: print(*r)
    for j in (6,7):
        times = [v[j] for v in events if v[j]>=0]
        if times: print(j,len(times),np.percentile(times,[50,95]))
    print(np.array([r[8:] for r in events]).sum(0))
    for j in (2,3):
        for c in sorted({r[j] for r in events}):
            a = [r for r in events if r[j]==c]
            print(c,len(a),sum(r[10] for r in a),sum(r[11] for r in a))


if __name__=='__main__':
    report(Path(sys.argv[1]))
