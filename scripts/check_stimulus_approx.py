"""Numerical check of Eq. (10): exact stimulus cue vs first-order approximation on random surface points."""
import numpy as np
rng=np.random.default_rng(0); n=200000
X=np.c_[rng.uniform(-1,1,n),rng.uniform(-1,1,n),np.ones(n)]*rng.uniform(.8,3,n)[:,None]
N=rng.normal(size=(n,3)); N/=np.linalg.norm(N,axis=1)[:,None]; N*=np.sign((N*-X).sum(1))[:,None]
mz=np.median(X[:,2]); a=.1
def S(l):
    L=l-X; r=np.linalg.norm(L,axis=1); return np.maximum((N*L).sum(1)/r,.05)/r**2
S0=S(np.zeros(3)); cosg=(N*-X).sum(1)/np.linalg.norm(X,axis=1)
for k in range(3):
    e=np.eye(3)[k]*a*mz; r=[np.log(np.clip((q:=S(s*e)/S0)/np.median(q),1/3,3)) for s in (1,-1)]
    exact=(r[0]-r[1])/2; g=(N[:,k]/cosg+3*X[:,k]/np.linalg.norm(X,axis=1))/np.linalg.norm(X,axis=1); approx=a*mz*(g-np.median(g))
    ok=cosg>.3; print('xyz'[k],'r = %.4f'%np.corrcoef(exact[ok],approx[ok])[0,1])
