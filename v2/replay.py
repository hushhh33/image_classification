"""Replay all held-out predictions from the saved five-fold neural heads and LR."""
import os,sys
from pathlib import Path
import torch,csv,json,numpy as np,joblib
from fit import root,rows,test,modes,MIL
torch.set_num_threads(2)
out=root/('run_'+sys.argv[2])
features,valid,ids=torch.load(root/f'dino_{sys.argv[1]}.pt',map_location='cpu',weights_only=True)
assert ids==[r['digest'] for r in rows]
bundle=joblib.load(root/'run_112445/model.joblib')
x=np.array([[rows[i][k] for k in bundle['features']] for i in test])
lr=bundle['model'].predict_proba(x)[:,1]
saved=list(csv.DictReader((out/'test.csv').open()))
assert all((r['label'],r['case'])==(rows[i]['label'],rows[i]['case']) for i,r in zip(test,saved))
with torch.inference_mode():
    for mode,channels in modes.items():
        deep=[]
        raw=features[test][:,:,channels,:].flatten(2)
        for fold in range(5):
            state,mu,sd=torch.load(out/f'{mode}_{fold}.pt',map_location='cpu',weights_only=True)
            model=MIL(raw.shape[-1],mode)
            model.load_state_dict(state)
            model.eval()
            deep.append(model((raw-mu)/sd,valid[test]).sigmoid().numpy())
        p=np.mean(deep,axis=0)
        for w in [.25,.5,.75,1.]:
            k=mode if w==1 else f'{mode}+{w}'
            assert np.allclose([float(r[k]) for r in saved],w*p+(1-w)*lr,atol=1e-6,rtol=0)
        print('verified',mode)
print('replay OK')
