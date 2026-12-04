"""Train small reproducible synthetic demo models; no commercial captures."""
import sys
import json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from benchmark import AudioMLP,data
from parametric_model import DriveMLP
from export_model import export_model
from tempfile import TemporaryDirectory

def build(folder):
    out=Path(folder);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.manual_seed(2026)
    reports=[]
    for name,model in [('mlp',AudioMLP()),('drive_mlp',DriveMLP())]:
        opt=torch.optim.Adam(model.parameters(),lr=.003,foreach=False)
        def sample(seed):
            x,y=data(8,512,seed)
            d=torch.rand(8,1,generator=torch.Generator().manual_seed(seed+100))
            if name=='drive_mlp':
                y=.7*torch.tanh((1+4*d)*x[:,8:]+.18*x[:,7:-1])
            return x,y,d
        def predict(x,d):
            return model(x,d) if name=='drive_mlp' else model(x)
        x,y,d=sample(9000)
        with torch.no_grad():before=(predict(x,d)-y).square().mean().item()/y.square().mean().item()
        for i in range(400):
            a,b,c=sample(500+i%64)
            opt.zero_grad(set_to_none=True)
            loss=(predict(a,c)-b).square().mean()
            loss.backward();opt.step()
        with torch.no_grad():after=(predict(x,d)-y).square().mean().item()/y.square().mean().item()
        if not 0<=after<before:raise RuntimeError('Synthetic model did not improve.')
        config=dict(model=name,sample_rate=48000,context=8)
        if name=='drive_mlp':config['control']='drive'
        with TemporaryDirectory() as tmp:
            ck=Path(tmp)/'best.pt'
            torch.save(dict(config=config,weights=model.state_dict()),ck)
            export_model(ck,out/(name+'_synthetic.snm'))
        reports.append(dict(model=name,initial_esr=before,validation_esr=after,validation_seed=9000))
    (out/'demo_report.json').write_text(json.dumps(reports,indent=2,allow_nan=False),encoding='utf-8')
    (out/'README.txt').write_text('Synthetic trained demonstrations only. Not hardware captures. Use 48 kHz model domain. Drive applies only to drive_mlp. Start with low monitor volume. Copy to your own model folder if editing.\n',encoding='utf-8')
if __name__=='__main__':build(sys.argv[1])
