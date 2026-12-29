"""Audit E02 measurements, export frozen CPU checkpoints and CSVs."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from e02 import ROOT, CASES, digest


def load(path):
    return json.loads(path.read_text())


def export(root):
    torch.set_num_threads(2)
    out = root/'models'
    out.mkdir(exist_ok=True)
    assert digest(root/'base.pt') == load(root/'hashes.json')['base.pt']
    for label,item in load(root/'frozen.json').items():
        s = torch.load(root/'base.pt',map_location='cpu',weights_only=True)
        m = s['model_state_dict']
        prefix = 'actor_teacher_backbone.'
        norm = 0.
        for k,layer in [('h','mlp_encoder.0'),('a','actor.0')]:
            d = torch.zeros(36)
            for j,v in item['row'][k].items():
                d[int(j)] = v
            d /= m[prefix+'obs_normalizer._std'][0]+.01
            x = d.repeat(5) if k=='h' else torch.nn.functional.pad(d,(19,0))
            delta = m[prefix+layer+'.weight']@x
            m[prefix+layer+'.bias'] -= delta
            norm += float(delta.square().sum())
        if 'multi' in item['row']:
            from e02b_blocks import change
            norm += change(s,item['row'])
        assert abs(norm**.5-item['rank'][2])<1e-5
        path = out/(label+'.pt')
        if not path.exists():
            torch.save(s,path)


def report(root, dest):
    dest.mkdir(exist_ok=True,parents=True)
    assert digest(root/'key.json')==(root/'commit.txt').read_text()
    key = load(root/'key.json')
    mapping = load(root/'mapping.json')
    data = {22011:{},22012:{}}
    records = []
    jobs = list(root.glob('job*.json'))
    for i in range(len(jobs)):
        meta = load(root/f'job{i}.json')
        run = root/f'run{i}'
        score = load(run/'score.json')
        seed, n = meta['seed'],meta['batch']
        if i < 14:
            assert (seed,n)==((22000,64) if i==0 else (22001,64))
        else:
            assert seed in data and n==256
        with np.load(run/f'base_s{seed}_play.npz') as metrics:
            bad = ~np.logical_and.reduce([metrics['cond_'+k] for k in (
                'no_exceedance','no_fall','no_self_contact','no_nonwheel_contact','no_premature_reset')])
            for j,r in enumerate(meta['rows']):
                label = r['id']
                v = score['scores'][label]
                sl = slice(j*n,(j+1)*n)
                assert v[:2]==[int(bad[sl].sum()),int(metrics['pass_all'][sl].sum())]
                if i>=14:
                    assert label not in data[seed]
                    data[seed][label]=v
                records.append([i,seed,n,label,r['case'],json.dumps(r['h']),json.dumps(r['a']),*v,round(score['elapsed'],3)])
    if (root/'multi').exists():
        with (dest/'proposals.csv').open('w') as f:
            w = csv.writer(f,lineterminator='\n')
            w.writerow('round case j h a o t f b s l q'.split())
            for i in range(6,14):
                for r in load(root/f'job{i}.json')['rows']:
                    j,*extra = r['multi']
                    w.writerow([i-5,r['case'],j,r['h'][str(j)],r['a'][str(j)],*extra])
    with (dest/'rounds.csv').open('w') as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow('job seed n label case history current violations pass norm air final post batch_seconds'.split())
        writer.writerows(records)
    with (dest/'hold.csv').open('w') as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow('case axis offset method normal fault edited off violations off_violations recovery success'.split())
        for c in CASES:
            def total(label,col=1):
                return sum(s[mapping[label]][col] for s in data.values())
            n,b = total('N'),total('F'+c)
            for m in ['llm','known','rnd']:
                lab = m+c
                r,o = total(lab),total('off'+lab)
                v,z = total(lab,0),total('off'+lab,0)
                ratio = (r-b)/(n-b) if n-b>=51.2 else None
                ok = ratio is not None and ratio>=.8 and v==0 and n-o<=25.6
                w.writerow([c,*key[c],m,n,b,r,o,v,z,None if ratio is None else round(ratio,5),ok])


if __name__=='__main__':
    root = ROOT/'runs'/sys.argv[1]
    export(root)
    if '--export-only' not in sys.argv:
        report(root,root/'report')
