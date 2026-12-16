import experiment as e
import torch, numpy as np, csv, math
from scipy.stats import spearmanr
ROOT=e.ROOT
@torch.no_grad()
def step(m,x,meth,t,s):
    if meth=='fm':return x+(s-t)*e.call(m,x,t)
    h=e.call(m,x,t/e.T)
    if meth=='eps': ep=h;x0=(x-e.b[t]*ep)/e.a[t]
    else:x0=e.a[t]*x-e.b[t]*h;ep=e.b[t]*x+e.a[t]*h
    return e.a[s]*x0+e.b[s]*ep
def mid(meth,t,s):return (t+s)/2 if meth=='fm' else (t+s)//2
def feat(x):
    centers=torch.tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.],[0.,0.]])
    return torch.cat([x.tanh(),torch.exp(-((x[:,None]-centers[None])**2).sum(2)/.5)],1).double()
@torch.no_grad()
def main():
    rows=[]; summary=[]
    for ds in ['moons','checker']:
      for seed in [11,22,33]:
        z=torch.randn(1024,2,generator=torch.Generator().manual_seed(113000+seed))
        for meth in e.METHODS:
          m=e.net();m.load_state_dict(torch.load(ROOT/'results'/ds/str(seed)/(meth+'.pt'),map_location='cpu'));m.eval()
          for n in [4,8,16]:
            grid=np.linspace(0,1,n+1).tolist() if meth=='fm' else np.rint(np.linspace(e.T,0,n+1)).astype(int).tolist()
            prefixes=[z]; loc=[]
            for t,s in zip(grid[:-1],grid[1:]):
              x=prefixes[-1]; c=step(m,x,meth,t,s); f=step(m,step(m,x,meth,t,mid(meth,t,s)),meth,mid(meth,t,s),s)
              loc.append(float((c-f).square().mean().sqrt()));prefixes.append(c)
            endpoints=[]
            for j,x in enumerate(prefixes):
              for t,s in zip(grid[j:-1],grid[j+1:]):
                h=mid(meth,t,s);x=step(m,step(m,x,meth,t,h),meth,h,s)
              endpoints.append(feat(x).mean(0).numpy())
            D=np.diff(np.array(endpoints),axis=0); actual=endpoints[-1]-endpoints[0]
            resid=float(np.max(np.abs(D.sum(0)-actual))); cancel=np.abs(actual)/np.maximum(np.abs(D).sum(0),1e-30)
            corr=float(spearmanr(loc,np.linalg.norm(D,axis=1))[0])
            for i in range(n):
              for k in range(7):rows.append(dict(dataset=ds,seed=seed,method=meth,coarse_nfe=n,interval=i,feature=k,signed_contribution=D[i,k],local_rmse=loc[i]))
            summary.append(dict(dataset=ds,seed=seed,method=meth,coarse_nfe=n,max_telescope_error=resid,mean_cancellation_ratio=float(cancel.mean()),min_cancellation_ratio=float(cancel.min()),local_vs_propagated_rank=corr,diagnostic_nfe=3*n+n*(n+1)))
    for name,rr in [('markov_intervals',rows),('markov_diagnostic',summary)]:
      with open(ROOT/'results'/(name+'.csv'),'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    print('diagnostic cases',len(summary),'max residual',max(x['max_telescope_error'] for x in summary))
if __name__=='__main__':main()
