import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import argparse, json, time, csv, pathlib, math
import numpy as np
import torch
from torch import nn
from scipy.spatial.distance import cdist
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ROOT=pathlib.Path(__file__).resolve().parents[1]
T=1000
abar=torch.cat([torch.ones(1),torch.cumprod(1-torch.linspace(.0001,.02,T),0)])
a,b=abar.sqrt(),(1-abar).sqrt()
NFES=[1,2,4,8,16,32,64,128,256]
METHODS=['eps','vpv','fm']
def data(n,g,ds):
    if ds=='moons':
        k=torch.randint(2,(n,),generator=g); th=torch.rand(n,generator=g)*math.pi
        x=torch.stack([torch.cos(th),torch.sin(th)],1)
        y=torch.stack([1-torch.cos(th),.5-torch.sin(th)],1)
        return (torch.where(k[:,None]==0,x,y)-torch.tensor([.5,.25])+torch.randn(n,2,generator=g)*.06)*1.4
    k=torch.randint(8,(n,),generator=g); cells=torch.tensor([(i,j) for i in range(4) for j in range(4) if (i+j)%2==0])
    return (cells[k]+torch.rand(n,2,generator=g)-2)*.9
def net():
    return nn.Sequential(nn.Linear(3,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,2))
def call(m,x,u):
    return m(torch.cat([x,torch.full((len(x),1),float(u))],1))
def train(ds,seed,steps):
    path=ROOT/'results'/ds/str(seed); path.mkdir(parents=True,exist_ok=True)
    for meth in METHODS:
        torch.manual_seed(seed); m=net(); g=torch.Generator().manual_seed(seed+1000)
        opt=torch.optim.Adam(m.parameters(),lr=.001); losses=[]; st=time.perf_counter(); acc=0.
        for i in range(steps):
            x=data(256,g,ds); z=torch.randn(256,2,generator=g); t=torch.randint(1,T+1,(256,),generator=g); u=t[:,None]/T
            aa=a[t,None]; bb=b[t,None]
            if meth=='fm': xt=(1-u)*z+u*x; target=x-z
            else:
                xt=aa*x+bb*z; target=z if meth=='eps' else aa*z-bb*x
            pred=m(torch.cat([xt,u],1)); loss=(pred-target).square().mean()
            opt.zero_grad(); loss.backward(); opt.step(); acc+=float(loss.detach())
            if (i+1)%100==0 or i+1==steps:
                losses.append([i+1,acc/(100 if (i+1)%100==0 else (i+1)%100)]); acc=0.
        seconds=time.perf_counter()-st
        torch.save(m.state_dict(),path/(meth+'.pt'))
        (path/(meth+'_train.json')).write_text(json.dumps({'seconds':seconds,'params':sum(p.numel() for p in m.parameters()),'steps':steps,'losses':losses}))
        print(ds,seed,meth,seconds,losses[-1],flush=True)
@torch.no_grad()
def sample(m,z,meth,n,trace=False):
    x=z.clone(); calls=0; tr=[x[:24].numpy().copy()] if trace else None
    if meth in ['eps','vpv']:
        grid=np.rint(np.linspace(T,0,n+1)).astype(int)
        assert len(set(grid))==n+1
        for t,s in zip(grid[:-1],grid[1:]):
            h=call(m,x,t/T); calls+=1
            if meth=='eps': ep=h; x0=(x-b[t]*ep)/a[t]
            else: x0=a[t]*x-b[t]*h; ep=b[t]*x+a[t]*h
            x=a[s]*x0+b[s]*ep
            if trace: tr.append(x[:24].numpy().copy())
    else:
        heun=meth=='heun'; k=n//2 if heun else n; dt=1/k
        for i in range(k):
            v=call(m,x,i*dt); calls+=1
            if heun:
                w=call(m,x+dt*v,(i+1)*dt); calls+=1; x=x+dt*(v+w)/2
            else: x=x+dt*v
            if trace: tr.append(x[:24].numpy().copy())
    assert calls==n
    return x.numpy(),np.array(tr) if trace else None
def kernel(x,y):
    d=cdist(x,y,'sqeuclidean')
    return sum(np.exp(-d/(2*s*s)).mean() for s in [.1,.2,.5,1.,2.])/5
def mmd(x,y,ky): return float(kernel(x,x)+ky-2*kernel(x,y))
def evaluate():
    rows=[]
    for ds in ['moons','checker']:
      for seed in [11,22,33]:
        path=ROOT/'results'/ds/str(seed); g=torch.Generator().manual_seed(99000+seed)
        z=torch.randn(1024,2,generator=g); y=data(1024,g,ds).numpy(); y2=data(1024,g,ds).numpy(); ky=kernel(y,y)
        floor=mmd(y2,y,ky); rng=np.random.default_rng(7); dirs=rng.normal(size=(2,64)); dirs/=np.linalg.norm(dirs,axis=0)
        ref_proj=np.sort(y@dirs,axis=0)
        arr={'truth':y,'initial':z.numpy()}
        for meth in ['eps','vpv','euler','heun']:
          modelkey=meth if meth in ['eps','vpv'] else 'fm'
          m=net(); m.load_state_dict(torch.load(path/(modelkey+'.pt'),map_location='cpu')); m.eval()
          ref,_=sample(m,z,meth,256)
          for n in NFES:
            if meth=='heun' and n==1: continue
            x,tr=sample(m,z,meth,n,True)
            assert np.isfinite(x).all()
            elapsed=[]
            for _ in range(5):
                st=time.perf_counter(); sample(m,z,meth,n); elapsed.append((time.perf_counter()-st)*1000)
            r={'dataset':ds,'seed':seed,'method':meth,'nfe':n,'mmd2':mmd(x,y,ky),'ref_floor':floor,'swd':float(np.abs(np.sort(x@dirs,axis=0)-ref_proj).mean()),'mean_error':float(np.linalg.norm(x.mean(0)-y.mean(0))), 'endpoint_rmse':float(np.sqrt(np.mean((x-ref)**2))),'median_ms':float(np.median(elapsed)),'iqr_ms':float(np.percentile(elapsed,75)-np.percentile(elapsed,25))}
            rows.append(r); arr[f'{meth}_{n}']=x; arr[f'trace_{meth}_{n}']=tr
        np.savez_compressed(path/'samples.npz',**arr)
        print('evaluated',ds,seed,flush=True)
    with open(ROOT/'results'/'raw.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    for ds in ['moons','checker']:
      for meth in ['eps','vpv','euler','heun']:
        for n in NFES:
          rs=[r for r in rows if (r['dataset'],r['method'],r['nfe'])==(ds,meth,n)]
          if not rs:continue
          d={'dataset':ds,'method':meth,'nfe':n,'seeds':len(rs)}
          for k in ['mmd2','swd','mean_error','endpoint_rmse','median_ms','ref_floor','iqr_ms']:
              d[k+'_mean']=float(np.mean([r[k] for r in rs])); d[k+'_std']=float(np.std([r[k] for r in rs],ddof=1))
          summary.append(d)
    with open(ROOT/'results'/'summary.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    plot(summary)
def plot(summary):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names={'eps':'DDIM epsilon','vpv':'DDIM VP-v','euler':'FM Euler','heun':'FM Heun'}
    for ds in ['moons','checker']:
        fig,axs=plt.subplots(1,3,figsize=(14,4))
        for ax,k,label in zip(axs,['mmd2','median_ms','endpoint_rmse'],['MMD²','Batch sampling ms','Endpoint RMSE vs 256 NFE']):
            for meth in names:
                rs=[r for r in summary if r['dataset']==ds and r['method']==meth]
                ax.errorbar([r['nfe'] for r in rs],[r[k+'_mean'] for r in rs],yerr=[r[k+'_std'] for r in rs],marker='o',label=names[meth],capsize=2)
            ax.set_xscale('log',base=2);ax.set_yscale('log' if k!='endpoint_rmse' else 'symlog',**({'linthresh':.001} if k=='endpoint_rmse' else {}));ax.set_xlabel('NFE');ax.set_ylabel(label);ax.grid(alpha=.2)
        axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(ROOT/'results'/f'{ds}_curves.png',dpi=150);plt.close(fig)
        arr=np.load(ROOT/'results'/ds/'11'/'samples.npz')
        fig,axs=plt.subplots(4,5,figsize=(13,10))
        for i,meth in enumerate(names):
            for j,n in enumerate([2,4,8,32,128]):
                ax=axs[i,j]; x=arr[f'{meth}_{n}']; tr=arr[f'trace_{meth}_{n}']
                ax.scatter(*arr['truth'].T,s=2,alpha=.2,c='gray');ax.scatter(*x.T,s=2,alpha=.4)
                for p in range(tr.shape[1]):ax.plot(tr[:,p,0],tr[:,p,1],lw=.5,alpha=.5)
                ax.set(xlim=(-3.5,3.5),ylim=(-3.5,3.5),title=f'{names[meth]} NFE={n}');ax.set_aspect('equal');ax.set_xticks([]);ax.set_yticks([])
        fig.tight_layout();fig.savefig(ROOT/'results'/f'{ds}_trajectories.png',dpi=150);plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['train','eval']);p.add_argument('--dataset',default='moons');p.add_argument('--seed',type=int,default=11);p.add_argument('--steps',type=int,default=4000);args=p.parse_args()
    if args.mode=='train':train(args.dataset,args.seed,args.steps)
    else:evaluate()
