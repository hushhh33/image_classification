"""Apply the frozen LR to an NCCT and its adjacent -roi.nii.gz mask."""
from pathlib import Path
import json, math, sys
from extract import features

def score(bundle, row):
    z = bundle['intercept'] + sum(
        (row[k]-mu)/sd*w for k,mu,sd,w in zip(
            bundle['features'],bundle['mean'],bundle['scale'],bundle['coef'],strict=True))
    prob = 1/(1+math.exp(-z)) if z>=0 else math.exp(z)/(1+math.exp(z))
    return ('CVST' if prob>=bundle['threshold'] else 'PICH'),prob

if __name__=='__main__':
    model = json.loads(Path(sys.argv[1]).read_text())
    print(*score(model,features(Path(sys.argv[2]).resolve())))
