"""Clean reproduction in a new directory. Pass a source Train directory, never its parent."""
from pathlib import Path
import os,sys,subprocess
def reproduce(train,dest,workers=6):
    train=Path(train).resolve(strict=True)
    if train.name!='Train' or len(list(train.glob('*/*_ncct.nii.gz')))!=200:
        raise ValueError('Expected Train with 200 paired scans')
    dest=Path(dest).resolve()
    if dest.is_relative_to(train):raise ValueError('output must be outside Train')
    dest.mkdir(parents=True,exist_ok=False)
    # Use a directory link to avoid copying images. Only the Train directory is visible here.
    (dest/'Train').symlink_to(train,target_is_directory=True)
    env=dict(os.environ,ICH_ROOT=str(dest),SLURM_CPUS_PER_TASK=str(workers),
             OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    for num,script,args in [('113204','augment',[]),('1','prepare',[]),('2','fit',['1']),('3','verify',[str(dest/'run_2')])]:
        env['SLURM_JOB_ID']=num
        subprocess.run([sys.executable,'-u',str(Path(__file__).with_name(script+'.py')),*args],env=env,check=True)
    return dest/'run_2'
if __name__=='__main__':print(reproduce(*sys.argv[1:]))
