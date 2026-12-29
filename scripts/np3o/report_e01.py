"""Check recorded E01 trajectories and produce one row per closed-loop group."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from e01 import MODES, digest


def report(root):
    torch.set_num_threads(2)
    for file, sha in json.loads((root/'hashes.json').read_text()).items():
        if digest(root/file) != sha:
            raise ValueError(file)
    rows = []
    for name, n, seed in [('clean',16,42), ('noise',64,21001)]:
        folder = root/name
        payload = json.loads((folder/'result.json').read_text())
        if (payload['seed'],payload['num_envs'],payload['corruption']) != (seed,n,name=='noise'):
            raise ValueError(name)
        for mode in MODES:
            tr = torch.load(folder/f'{mode}_control.pt',map_location='cpu',weights_only=True)
            obs = tr['obs']
            if obs.shape[1:] != (n,10,36) or tr['action'].shape != (*obs.shape[:2],8):
                raise ValueError(obs.shape)
            intended = obs.clone()
            if mode not in ('base','oracle'):
                intended[:, :, :, 2] = obs[:,:,:,2].double()+0.1
            torch.testing.assert_close(tr['input'],intended,atol=1e-7,rtol=0)
            s = payload['results'][mode+'.pt']['summary']
            cond = s['per_condition_pass']
            metrics = np.load(next(p for p in folder.glob(f'{mode}_s{seed}_*.npz') if '_full' not in p.name))
            if metrics['pass_all'].sum() != s['pass_all']:
                raise ValueError(mode)
            rows.append([name,mode,n,len(obs),s['pass_all'],s['mean']['air_deg'],
                         s['mean']['final_heading_deg'],s['mean']['post_offset_max_deg'],
                         s['p95']['dual_peak_N'],*[n-cond[k] for k in (
                             'final_heading_in_range','post_offset_le_10','no_exceedance',
                             'no_fall','no_self_contact','no_nonwheel_contact','no_premature_reset')]])
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('group mode n ticks passed air final post impact_p95 heading_fail post_fail exceed fall self other reset'.split())
    writer.writerows(rows)


if __name__ == '__main__':
    report(Path(sys.argv[1]))
