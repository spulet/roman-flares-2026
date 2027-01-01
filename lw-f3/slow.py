"""LW-F3: does it vary apart from the event? 21-hour watch with the event left out, against stars of the same brightness; waves against a flare.
Needs the measured section of detector 18 (see HOW-TO-REPEAT.md, with --detector 18)."""
import os,sys; H=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'; R0=os.environ.get('ROMAN_HOME',H).rstrip('/\\')+'/'; sys.path[:0]=[R0+'planet-search']
import numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
from scipy.optimize import curve_fit
from planetsearch import season,share
R=share.Own(R0+'results/flares-long-watch/sections/1018_f3_wfi18',R0+'results/temporary'); HH=season.Histories(R,print); c=np.cos(np.radians(-69.88)); j=int(np.argmin(np.hypot((HH.ra-79.617479)*c,HH.dec+69.881026))); D=dict(ra=HH.ra,dec=HH.dec,mag=HH.mag,frames=HH.frames); print('star at',HH.ra[j],HH.dec[j],HH.mag[j],flush=True)
h=(pd.to_datetime(D['frames'].time,format='ISO8601')); h=((h-pd.Timestamp('2026-11-29 23:24:38.435')).dt.total_seconds()/3600).values
k=np.where((abs(D['mag']-D['mag'][j])<.25))[0]; k=np.unique(np.r_[j,np.random.default_rng(1).permutation(k)[:1500]]); Y=-100*np.asarray(HH._clean(k,1),float)/1.0857; me=int(np.where(k==j)[0][0])
ev=(h>2.3)&(h<5); P=np.r_[1.5,2,2.5,3,4,5,6,8,10,12,16,20,30]
def amp(Y,w):
    Y=Y-np.nanmedian(Y[:,w],1)[:,None]; out=[]
    b=np.floor(h[w]/.25).astype(int); u=np.unique(b); B=np.array([np.nanmedian(Y[:,w][:,b==q],1) for q in u]).T; t=np.array([h[w][b==q].mean() for q in u]); B=np.where(np.isfinite(B),B,np.nanmedian(B,1)[:,None])
    for p in P: A=np.c_[np.ones(len(t)),np.cos(2*np.pi*t/p),np.sin(2*np.pi*t/p)]; q=np.linalg.lstsq(A,B.T,rcond=None)[0]; r=B-(A@q).T; out.append((np.hypot(q[1],q[2]),1-(r**2).sum(1)/((B-B.mean(1)[:,None])**2).sum(1)))
    return B.std(1),np.array([o[0] for o in out]).T,np.array([o[1] for o in out]).T
for n,w in(('all images',np.ones(len(h),bool)),('event left out',~ev),('after the event, 5 h on',h>5)):
    sd,a,r=amp(Y,w); q=lambda x:100*(x<x[me]).mean(); print(f'{n}: scatter of quarter-hours {sd[me]:.3f}% (same brightness: middle {np.median(sd):.3f}%), higher than {q(sd):.0f}% of {len(k)}; best wave {P[r[me].argmax()]} h, height {a[me][r[me].argmax()]:.2f}% , explains {100*r[me].max():.0f}%, stronger than {q(r.max(1)):.0f}%')
y=Y[me]-np.nanmedian(Y[me][~ev]); g=np.isfinite(y); e=1.4826*np.nanmedian(abs(y[~ev]-np.nanmedian(y[~ev])))
def flare(t,t0,a,u,d,c0): return c0+a*np.where(t<t0,np.exp(-((t-t0)/u)**2),np.exp(-np.maximum(t-t0,0)/d))
def same(t,t0,a,u,c0): return c0+a*np.exp(-((t-t0)/u)**2)
X=lambda f:(((y[g]-f)/e)**2).clip(None,16).sum(); q,_=curve_fit(flare,h[g],y[g],[2.9,2.7,.2,.8,0],maxfev=20000); q2,_=curve_fit(same,h[g],y[g],[3.1,2.4,.6,0],maxfev=20000)
best=min((X(np.c_[np.ones(g.sum()),*[f(2*np.pi*m*h[g]/p) for m in(1,2,3) for f in(np.cos,np.sin)]]@np.linalg.lstsq(np.c_[np.ones(g.sum()),*[f(2*np.pi*m*h[g]/p) for m in(1,2,3) for f in(np.cos,np.sin)]],y[g],rcond=None)[0]),p) for p in np.geomspace(1,85,300))
print('misfit: flat %.0f, flare %.0f, even bump %.0f, best repeating wave with 3 parts %.0f (%.1f h); images %d'%(X(0),X(flare(h[g],*q)),X(same(h[g],*q2)),*best,g.sum())); print('flare fit',q.round(2)); np.savez(H+'lw-f3/record.npz',h=h,y=y)
