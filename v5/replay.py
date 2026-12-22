import sys,csv,torch,numpy as np
import fit
from fit import root,Classifier,pack,rows,test
torch.set_num_threads(2)
out=root/('run_'+sys.argv[2])
cache=torch.load(root/'v5'/f'volume_{sys.argv[1]}.pt',map_location='cpu',weights_only=True)
g,q,h,b,mask,pos=pack(cache)
print('patients with region',mask.any(1).sum(0))
print('slices',mask[:,:,0].sum(), 'lesion slices',sum(int((c[3]>0).sum()) for c in cache))
assert len(list(out.glob('*.pt')))==70
scores=[]
with torch.inference_mode():
 for f in range(5):
    for base in (2026,3026):
        state,stats=torch.load(out/f'AX_HC_{f}_{base}.pt',map_location='cpu',weights_only=True)
        model=Classifier('AX_HC').eval();model.load_state_dict(state,strict=True)
        inputs=tuple(((v-mu)/sd).clamp(-5,5) for v,(mu,sd) in zip((g,q,h,b),stats))+(mask,pos)
        scores.append(model(inputs,test)[0].sigmoid().numpy())
results=list(csv.DictReader((out/'test.csv').open()))
assert all((r['label'],r['case'])==(rows[i]['label'],rows[i]['case']) for r,i in zip(results,test))
err=np.max(np.abs(np.mean(scores,0)-np.array([float(r['AX_HC']) for r in results])))
assert err<1e-6
print('verified, maximum absolute error',err)
