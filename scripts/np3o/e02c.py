import json,shutil,sys
from pathlib import Path
import torch
from e02 import ROOT,prepare,launch,digest
import e02c_detect, e02c_initial

def main(root, initial=False):
    detector = e02c_initial if initial else e02c_detect
    root.mkdir(parents=True)
    prepare(root)
    old = ROOT/'runs/e02b01'
    frozen = json.loads((ROOT/'docs/e02b/frozen.json').read_text())
    paths = [root/'base.pt']+[old/'models'/f'llm{c}.pt' for c in 'ABCDEF']
    models = [torch.load(p,map_location='cpu',weights_only=True) for p in paths]
    bank = {k:torch.stack([s[k] for s in models]) for k in ('reference05','nominal','heading','landing06')}
    for layer in ('mlp_encoder.0','actor.0'):
        bank[layer] = torch.stack([s['model_state_dict']['actor_teacher_backbone.'+layer+'.bias'] for s in models])
    offsets = torch.zeros(7,3)
    for i,c in enumerate('ABCDEF',1):
        j,v = frozen['llm'+c]['row']['multi'][:2]
        offsets[i,j] = v
    torch.save((bank,offsets,detector.fit(old)),root/'bank.pt')
    (root/'sources.json').write_text(json.dumps({p.name:digest(p) for p in paths},indent=2))
    shutil.copy(detector.__file__,root/'scripts/np3o/e02c_detect.py')
    if initial:
        (root/'initial').touch()
    launch(root,1152,'e02c_worker.py')

if __name__=='__main__':
    main(ROOT/'runs'/sys.argv[1], '--initial' in sys.argv)
