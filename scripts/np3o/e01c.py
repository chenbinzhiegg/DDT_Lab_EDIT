"""E01-C: factorial checkpoint edits on top of E01-B's two neural biases."""
import json
import torch
if __package__:
    from .e01 import ROOT, digest, prepare, simulate
else:
    from e01 import ROOT, digest, prepare, simulate

BLOCKS = ('O', 'T', 'L', 'OT', 'OL', 'TL', 'OTL')


def edit(s, blocks):
    if 'O' in blocks:
        s['reference05'][:, -1, 2] += .1
    if 'T' in blocks:
        # Preserve the +0.1 shift after interpolation for the edited network.
        s['nominal'][:, :, 2] += .1
        w = s['heading']
        # Integrated drift near brake and settle centers, plus rate term.
        w[2] += .8*w[0] + .4*w[1]
        w[5] += .96*w[3] + .4*w[4]
    if 'L' in blocks:
        for model in s['forecast08'].values():
            model['bias'] -= .1*model['weights'][:, 2].sum().item()
        w = s['landing06']
        # Landing's yaw error saturates at -2 under the injected drift.
        w[22] += (.35/.15)*2*w[9]
        w[30] += 2*w[31]


def main(name):
    out = ROOT/'runs'/name
    out.mkdir(parents=True)
    prepare(out)
    for blocks in BLOCKS:
        s = torch.load(out/'both.pt',map_location='cpu',weights_only=True)
        edit(s,blocks)
        torch.save(s,out/f'{blocks}.pt')
    modes = ('base','fault','both',*BLOCKS)
    (out/'edits.json').write_text(json.dumps(modes))
    (out/'hashes.json').write_text(json.dumps({p.name:digest(p) for p in out.glob('*.pt')},indent=2))
    simulate(out,modes,[('clean',16,42),('noise',64,21001)])


def hold(name):
    out = ROOT/'runs'/name
    hashes = json.loads((out/'hashes.json').read_text())
    for file, sha in hashes.items():
        if digest(out/file) != sha:
            raise ValueError(file)
    for group, n in [('clean',16),('noise',64)]:
        res = json.loads((out/group/'result.json').read_text())['results']
        s = res['OTL.pt']['summary']
        minimum = n if group == 'clean' else res['base.pt']['summary']['pass_all'] - 3
        checks = ['no_exceedance','no_fall','no_self_contact','no_nonwheel_contact','no_premature_reset']
        if s['pass_all'] < minimum or any(s['per_condition_pass'][k] != n for k in checks):
            raise ValueError(f'{group}: joint candidate did not pass development')
    for seed in (21002,21003):
        group = f'hold{seed}'
        result = out/group/'result.json'
        if result.exists():
            data = json.loads(result.read_text())
            if data['seed'] != seed or not data['corruption'] or data['num_envs'] != 64:
                raise ValueError(group)
            continue
        simulate(out, ('base','fault','OTL'), [(group,64,seed)])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--hold',action='store_true')
    args = parser.parse_args()
    (hold if args.hold else main)(args.name)
