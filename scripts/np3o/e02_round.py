import json, random, sys, time
import torch
from e02 import ROOT, CASES, row, job

def propose(root, data):
    rows = []
    for c,values in zip(CASES,data,strict=True):
        j,h,a = values
        rows.append(row('llm'+c,c,{j:h},{j:a}))
    return job(root,22001,64,rows)

def controls(root):
    job(root,22001,64,[row('orig'+c,c) for c in CASES])
    rng = random.Random(4301)
    for k in range(0,8,2):
        rows = []
        for i in (k,k+1):
            d = {rng.randrange(36):rng.uniform(-.2,.2)}
            rows.extend(row(f'rnd{i}'+c,c,d) for c in CASES)
        job(root,22001,64,rows)

def public(root):
    torch.set_num_threads(2)
    t = torch.load(root/'run0/motion.pt',weights_only=True).reshape(149,12,64,44)
    for i in range(6):
        diff = (t[0,i]-t[0,6]).mean(0)
        print(CASES[i],[(j,round(v,6)) for j,v in enumerate(diff.tolist()) if abs(v)>1e-5])
    s = torch.load(root/'base.pt',map_location='cpu',weights_only=True)['model_state_dict']
    print(s['actor_teacher_backbone.obs_normalizer._std'][0,:3])
    print((root/'run0/score.json').read_text())

if __name__=='__main__':
    root = ROOT/'runs'/sys.argv[1]
    if sys.argv[2]=='controls': controls(root)
    elif sys.argv[2]=='public': public(root)
    else: print(propose(root,json.loads(sys.argv[2])))
