"""Freeze decisions before opening the evaluator key. Share identical test arms."""
import json, sys, time
from e02 import CASES, ROOT, job, row, digest

def read(p):
    return json.loads(p.read_text())

def freeze(root):
    best = {}
    for i in range(1,14):
        s = read(root/f'job{i}.json')
        result = read(root/f'run{i}/score.json')
        assert s['seed']==22001 and s['batch']==64
        for r in s['rows']:
            label = r['id']
            bad,passed,norm,*_ = result['scores'][label]
            for method in ['llm','rnd']:
                if not label.startswith(('orig',method)): continue
                k = method+r['case']
                rank = [bad,-passed,norm]
                if k not in best or rank < best[k]['rank']:
                    best[k] = dict(rank=rank,job=i,row=r)
    with (root/'frozen.json').open('x') as f:
        json.dump(best,f,indent=2)
    return best

def enqueue(root):
    best = freeze(root)
    assert digest(root/'key.json')==(root/'commit.txt').read_text()
    key = read(root/'key.json')
    mapping, unique = {}, {}
    def add(label,case,r):
        sig = (case,tuple(r.get('multi',[])),*[tuple(sorted((int(j),v) for j,v in r[k].items() if v)) for k in ('h','a')])
        if sig not in unique:
            unique[sig] = dict(r,id=label,case=case)
        mapping[label] = unique[sig]['id']
    add('N','normal',row('N','normal'))
    for c in CASES:
        j,v = key[c]
        add('F'+c,c,row('',c))
        for m in ('llm','rnd','known'):
            r = row('',c,{j:v}) if m=='known' else best[m+c]['row']
            add(m+c,c,r)
            add('off'+m+c,'normal',r)
    rows = list(unique.values())
    (root/'mapping.json').write_text(json.dumps(mapping))
    for seed in (22011,22012):
        for pos in range(0,len(rows),3):
            job(root,seed,256,rows[pos:pos+3])
    print(len(rows),'unique arms')
    (root/'stop').touch()

if __name__=='__main__':
    enqueue(ROOT/'runs'/sys.argv[1])
