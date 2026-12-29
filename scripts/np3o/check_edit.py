"""Read-only CPU check of two B3 affine paths under a persistent offset."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn.functional import linear

ROOT = Path(__file__).resolve().parents[2]


def check(library, channel, offset):
    protocol = json.loads((ROOT / 'docs/spin90/benchmark/protocol.json').read_text())
    model = protocol['models']['B3']
    path = library / model['path']
    if hashlib.sha256(path.read_bytes()).hexdigest() != model['sha256']:
        raise ValueError('B3 SHA-256 mismatch')
    state = torch.load(path, weights_only=True, map_location='cpu')
    prefix = 'actor_teacher_backbone.'
    actor = {k[len(prefix):]: v for k, v in state['model_state_dict'].items()
             if k.startswith(prefix)}
    std = actor['obs_normalizer._std'].flatten()
    delta = torch.zeros_like(std)
    delta[channel] = offset / (std[channel] + 0.01)
    rng = torch.Generator().manual_seed(42)
    print('B3 SHA-256 OK', 'live_mix[92:94]', state['live_mix'][0, 92:94].flatten().tolist())
    for name in ('mlp_encoder.0', 'actor.0'):
        w, b = actor[name + '.weight'], actor[name + '.bias']
        shift = torch.zeros(w.shape[1])
        if name == 'mlp_encoder.0':
            shift[:] = delta.repeat(5)
        else:
            # After encoder compensation, velocity and latent inputs are unchanged.
            shift[-36:] = delta
        x = torch.randn(256, len(shift), generator=rng)
        base = linear(x, w, b)
        fault = linear(x + shift, w, b)
        edited = linear(x + shift, w, b - w @ shift)
        before, after = [(y - base).abs().max().item() for y in (fault, edited)]
        print(name, list(w.shape), 'max error', before, '->', after)
        if not (before > 1e-5 and after <= 1e-5):
            raise ValueError('insufficient excitation or compensation failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--library', type=Path, default=ROOT.parent / 'DDT_Lab_EGG')
    parser.add_argument('--channel', type=int, choices=range(36), default=2)
    parser.add_argument('--offset', type=float, default=0.1)
    args = parser.parse_args()
    check(args.library, args.channel, args.offset)
