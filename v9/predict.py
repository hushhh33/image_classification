"""Apply a trusted final bundle to one NCCT with its matching -roi.nii.gz."""
import sys,json,joblib,torch,numpy as np
from pathlib import Path
from core import load,features
from network import Joint
from prepare import sample
def predict(folder,path):
    folder,path=Path(folder),Path(path).absolute()
    lock=json.loads((folder/'final.json').read_text())['best']['selected']
    key=lock['name']
    names,clf=joblib.load(folder/'final.joblib')
    row=features(*load(path))
    prob=float(clf.predict_proba([[row[k] for k in names]])[0,1])
    if key!='LR':
        weight=next((w for w in [.25,.5] if key.endswith(str(w))),1.)
        mode=key.split('0')[0]
        model=Joint(mode).eval()
        model.load_state_dict(torch.load(folder/('final_'+mode+'.pt'),map_location='cpu',weights_only=True))
        x,p,_,_=sample(path)
        with torch.no_grad():
            image=model(torch.tensor(x[None]),torch.tensor(p[None])).sigmoid().item()
        prob=(1-weight)*prob+weight*image
    return dict(score=prob,threshold=lock['t'],prediction='CVST' if prob>=lock['t'] else 'PICH')
if __name__=='__main__':print(predict(*sys.argv[1:]))
