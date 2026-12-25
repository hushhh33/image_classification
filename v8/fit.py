from encode import *
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
import joblib
y=np.array([r['label']=='CVST' for r in rows],int)
vol=np.array([r['shape_ml'] for r in rows])
group=2*y+(vol>21.73).astype(int)
assert y.sum()==50
names=[k for k in rows[0] if k.startswith(('shape','core','context','position'))]
X=np.array([[[r[k] for k in names] for r in case[:3]] for case in data])
assert X.shape==(200,3,63)
modes=['last','multi','reg','S','SC','SD','SCD','L','LCD']
def save(name,x):
    (out/(name+'.json')).write_text(json.dumps(x,default=lambda v:v.tolist(),allow_nan=False))
def feat(mode,z=None):
    f=views[:,int(mode not in ['last','multi'])]
    if mode=='last':return f[:,-1,0]
    if mode in ['multi','reg']:return f[:,:,0].flatten(1)
    if z is not None:f=torch.cat([f[:,:2],z[:,None]],1)
    return f.flatten(1)
def head(n):
    return nn.Sequential(nn.Linear(n,32),nn.LayerNorm(32),nn.GELU(),nn.Linear(32,1)).cuda()
def adapter():
    mod=nn.Sequential(nn.Linear(3072,4,bias=False),nn.Linear(4,768,bias=False))
    nn.init.zeros_(mod[1].weight)
    return mod
def deep(mode,a,b,seed,tag):
    torch.manual_seed(seed)
    ia=torch.as_tensor(a,device='cuda');ib=torch.as_tensor(b,device='cuda')
    train=feat(mode)[ia]
    mu=train.mean(0);sd=train.std(0).clamp_min(1e-4)
    model=head(len(mu))
    params=[dict(params=model.parameters(),lr=.001)]
    handles=[];ad=nn.ModuleList()
    if mode.startswith('L'):
        ad=nn.ModuleList([adapter(),adapter()]).cuda()
        for mod,block in zip(ad,net.blocks[-2:]):
            handles.append(block.mlp.fc2.register_forward_hook(lambda l,i,o,m=mod:o+m(i[0])))
        params.append(dict(params=ad.parameters(),lr=.003))
    def forward(idx):
        if handles:
            z=cache[idx]
            for block in net.blocks[-2:]:z=block(z,rope)
            f=torch.cat([views[idx,1,:2],pool(net,z,w[idx])[:,None]],1).flatten(1)
        else:f=feat(mode)[idx]
        z=model[:3](((f-mu)/sd).clamp(-5,5))
        return model[3](z).flatten(),z
    opt=torch.optim.AdamW(params,weight_decay=.03)
    t=torch.tensor(y[a],device='cuda',dtype=torch.float)
    same=t[:,None]==t[None]
    pos=same.fill_diagonal_(True).clone().fill_diagonal_(False)
    logv=torch.tensor(np.log(vol[a]),device='cuda',dtype=torch.float)
    bonus=torch.log1p(3*(-(logv[:,None]-logv[None]).abs()).exp()*(~same))
    G=torch.tensor((group[a,None]==np.unique(group[a])).T,device='cuda',dtype=torch.float)
    G=G/G.sum(1,keepdim=True)
    logq=t.new_zeros(len(G))
    for step in range(10):
        opt.zero_grad(set_to_none=True)
        h,z=forward(ia)
        ce=F.binary_cross_entropy_with_logits(h,t,reduction='none')
        if 'D' in mode:
            loss=G@ce
            logq=logq+.2*loss.detach()
            obj=logq.softmax(0)@loss
        else:obj=(ce*(1+t)).mean()
        if 'C' in mode:
            u=F.normalize(z,dim=1)
            sim=u@u.T/.15
            den=(sim+bonus).fill_diagonal_(-torch.inf).logsumexp(1)
            obj=obj+.1*(den-(pos*sim).sum(1)/pos.sum(1)).mean()
        obj.backward()
        if handles and step==0:
            grad=torch.stack([m[1].weight.grad.norm() for m in ad])
            assert (grad>0).all() and grad.isfinite().all()
        opt.step()
    with torch.no_grad():
        p=forward(ib)[0].sigmoid()
        assert p.isfinite().all()
        if handles:
            upd=torch.stack([(m[1].weight@m[0].weight).norm() for m in ad])
            assert (upd>0).all()
            checks.append([tag,mode,*grad.tolist(),*upd.tolist()])
        if 'inner' not in tag:
            path=out/(tag+'_'+mode+'.pt')
            torch.save((model.state_dict(),ad.state_dict(),mu,sd,logq),path)
            state,delta,mu,sd,logq=torch.load(path,weights_only=True)
            model=head(len(mu));model.load_state_dict(state)
            ad.load_state_dict(delta)
            assert torch.allclose(p,forward(ib)[0].sigmoid(),atol=1e-6)
    for hook in handles:hook.remove()
    return p.cpu().numpy()
def fit(a,b,seed,tag):
    clf=make_pipeline(StandardScaler(),LogisticRegression(C=.02,max_iter=2000))
    clf.fit(X[a].reshape(-1,63),np.repeat(y[a],3))
    if 'inner' not in tag:joblib.dump((names,clf),out/(tag+'.joblib'))
    probs={'LR':clf.predict_proba(X[b,0])[:,1]}
    for mode in modes:
        probs[mode]=deep(mode,a,b,seed,tag)
    return probs
def splits(u,n):
    for a,b in StratifiedKFold(n,shuffle=True,random_state=2026).split(u,y[u]):
        yield u[a],u[b]
def combos(p):
    q={'LR':p['LR']}
    for k in modes:
        q[k]=p[k]
        for wgt in [.25,.5]:q[k+str(wgt)]=wgt*p[k]+(1-wgt)*p['LR']
    return q
def choose(u,tag):
    p={k:np.zeros(200) for k in ['LR']+modes}
    folds=[]
    for j,(a,b) in enumerate(splits(u,4)):
        folds.append(b)
        for k,v in fit(a,b,2026+j,tag+'inner'+str(j)).items():p[k][b]=v
    assert np.array_equal(np.sort(np.concatenate(folds)),np.sort(u))
    q=combos({k:v[u] for k,v in p.items()})
    grid=[];best={}
    for k,v in q.items():
        for t in np.arange(8,25)/40:
            ok=(v>=t)==y[u]
            rates=[ok[group[u]==g].mean() for g in range(4)]
            ba=np.mean([ok[y[u]==g].mean() for g in [0,1]])
            score=np.round([.5*(ba+min(rates[0],rates[3])),min(rates),ok.mean(),-abs(t-.5)],12).tolist()
            grid.append(dict(name=k,t=t,r=rates,score=score))
        best[k]=max(grid[-17:],key=lambda g:g['score'])
    best['selected']=max(grid,key=lambda g:g['score'])
    save(tag,dict(u=u,folds=folds,p={k:v[u] for k,v in p.items()},grid=grid,best=best))
    print(tag,best['selected'],flush=True)
    return best
def run():
    global views,cache,w,net,rope,checks
    out.mkdir();checks=[]
    views,cache,w,qc,ids=torch.load(root/('run_'+sys.argv[1])/'views.pt',map_location='cpu',weights_only=True)
    assert ids==[r['digest'] for r in rows]
    views,cache,w=views.cuda(),cache.cuda(),w.cuda()
    net=network();rope=net.rope_embed(H=8,W=8)
    with torch.no_grad():
        z=cache[:10]
        for block in net.blocks[-2:]:z=block(z,rope)
        err=(pool(net,z,w[:10])-views[:10,1,2]).abs().max().item()
        print('replay',err,torch.cuda.get_device_name());assert err<.001
    u=np.arange(200);P={};T={};fold=np.full(200,-1)
    for j,(a,b) in enumerate(splits(u,5)):
        tag='outer'+str(j);fold[b]=j
        best=choose(a,tag)
        q=combos(fit(a,b,2026,tag))
        for k,g in best.items():
            P.setdefault(k,np.zeros(200))[b]=q[g['name']]
            T.setdefault(k,np.zeros(200))[b]=g['t']
    final=choose(u,'final')
    fit(u,u,2026,'final')
    assert len(checks)==60
    save('checks',checks)
    save('oof',dict(y=y,vol=vol,group=group,p=P,t=T,fold=fold,qc=qc))
    report={}
    for k,p in P.items():
        ok=(p>=T[k])==y
        report[k]=dict(acc=ok.mean(),sd=np.std([ok[fold==i].mean() for i in range(5)],ddof=1),
          rec=ok[y==1].mean(),spec=ok[y==0].mean(),auc=roc_auc_score(y,p),
          correct=[ok[group==i].sum() for i in range(4)])
    save('metrics',report);print('finished',report['selected'])
if __name__=='__main__':run()
