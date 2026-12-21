from pathlib import Path
from predict import score
import csv,json
root=Path('run_112445')
model=json.loads((root/'linear.json').read_text())
rows=[json.loads(line) for line in Path('features.jsonl').read_text().splitlines()]
test={(r['label'],r['case']):r for r in rows if r['split']=='Test'}
pred=list(csv.DictReader((root/'test.csv').open()))
assert len(pred)==len(test)==202
errors=[]
for p in pred:
    row=test.pop((p['label'],p['case']))
    label,prob=score(model,row)
    assert p['pred']==label
    errors.append(abs(prob-float(p['p_cvst'])))
assert max(errors)<1e-10
print('202 predictions verified. Max absolute difference',max(errors))
