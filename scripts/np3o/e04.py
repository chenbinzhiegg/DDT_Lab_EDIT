import sys, shutil, json, types
from pathlib import Path
import torch
from e01 import ROOT,prepare,digest
from e02 import launch
from e04_edit import edit,build,maps
from e04_report import report


@torch.inference_mode()
def check(root):
    sys.path.insert(0,str(root/'scripts/np3o'))
    pkg = types.ModuleType('pinned_actor')
    pkg.__path__ = [str(root/'source/ddt_lab/ddt_lab/algorithms/np3o')]
    sys.modules['pinned_actor'] = pkg
    from pinned_actor.actor_critic import MlpBarlowTwinsActor
    def policy(name):
        state = torch.load(root/name,map_location='cpu',weights_only=True)
        net = MlpBarlowTwinsActor(36,5,8,[128,64],[32,16],[512,256,128],[64],torch.nn.ELU()).eval()
        prefix = 'actor_teacher_backbone.'
        net.load_state_dict({k[len(prefix):]:v for k,v in state['model_state_dict'].items() if k.startswith(prefix)})
        net.landing_params = state['landing_params']
        return build(lambda x:net(x[:,-1],x[:,-6:-1]),state,16)
    base,edited = policy('base.pt'),policy('minus90.pt')
    p,s,a,b = maps()
    frames = torch.load(root/'base.pt',weights_only=True,map_location='cpu')['reference05']
    torch.manual_seed(404)
    errors = []
    for frame in frames:
        x = frame.expand(16,-1,-1)+.02*torch.randn(16,10,36)
        expected = base(x[...,p]*s)[...,a]*b
        diff = (edited(x)-expected).abs()
        if diff.max()>1e-4 and len(errors)%5==0: print(len(errors),diff.amax(0).tolist())
        errors.append(diff.max())
    err = torch.stack(errors).max().item()
    print('mirror max error',err,flush=True)
    assert err<1e-4
    return err


def main(root):
    torch.set_num_threads(2)
    root.mkdir(parents=True)
    prepare(root)
    folder = root/'scripts/np3o'
    shutil.copy(Path(__file__).with_name('e04_edit.py'),folder)
    for file,old,new in [('train_noise90.py','torch.pi / 2 - self.yaw',"getattr(self,'target_sign',1)*torch.pi / 2 - self.yaw"),
                         ('e06_land.py','torch.pi/2 - self.base.base.yaw',"getattr(self.base.base,'target_sign',1)*torch.pi/2 - self.base.base.yaw")]:
        path = folder/file
        text = path.read_text()
        assert text.count(old)==1
        path.write_text(text.replace(old,new))
    evaluator = folder/"eval_spin30.py"
    evaluator.write_text(evaluator.read_text().replace("TARGET_DEG = args.target","TARGET_DEG = -90"))
    for name in ('actor','minus90'):
        state = torch.load(root/'base.pt',map_location='cpu',weights_only=True)
        edit(state,name=='minus90')
        torch.save(state,root/(name+'.pt'))
    err = check(root)
    (root/'edit.json').write_text(json.dumps(dict(error=err,sha256=digest(root/'minus90.pt'))))
    if '--trim' in sys.argv:
        evaluator.write_text(evaluator.read_text().replace('choices=[30, 60, 90]', 'choices=[30, 60, 90, -90]'))
        launch(root,608,'e04_trim.py',target=-90)
        assert (root/'trim.json').exists()
    elif '--check' not in sys.argv:
        launch(root,256,'e04_worker.py')
        report(root)


if __name__=='__main__':
    main(ROOT/'runs'/sys.argv[1])
