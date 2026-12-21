from pathlib import Path
import joblib,json,sys
root=Path(sys.argv[1])
bundle=joblib.load(root/'model.joblib')
scaler,lr=bundle['model'].steps[0][1],bundle['model'].steps[1][1]
assert bundle['config']['model']=='LR' and list(lr.classes_)==[0,1]
obj=dict(features=bundle['features'],threshold=bundle['config']['threshold'],
         mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
         coef=lr.coef_[0].tolist(),intercept=float(lr.intercept_[0]))
(root/'linear.json').write_text(json.dumps(obj,indent=2))
