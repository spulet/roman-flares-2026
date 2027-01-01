"""A second check of the seven flare events with photutils, from the untouched archive pixels.
The planetsearch code is used only to download strips of the images and to know roughly where each star is. photutils finds the stars in every image,
lines the images up, and measures light in two circles minus a sky ring; the comparison stars are picked here by steadiness outside the event.
usage, from the main folder after HOW-TO-REPEAT.md: python photutils-check/check.py NAME [every]   (every image in the event, one in `every` outside it)"""
import sys,os,time,warnings,faulthandler; warnings.filterwarnings('ignore')
H=os.environ.get('ROMAN_HOME','.')+'/'; sys.path[:0]=[H+'planet-search']
import numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial import cKDTree
from astropy.stats import sigma_clipped_stats,SigmaClip
from photutils.detection import DAOStarFinder
from photutils.aperture import CircularAperture,CircularAnnulus,ApertureStats,aperture_photometry
from planetsearch import archive
name=sys.argv[1]; every=int(sys.argv[2]) if len(sys.argv)>2 else 1
c=pd.read_csv(H+'candidates.csv').set_index('name').loc[name]
z=np.load(H+f'results/flares-long-watch/sections/{c.section}/place.npz',allow_pickle=True); det=c.section[-5:]
def rough(i):
    x,y=z['X'][int(c.star)]/2044-1; return np.array([x**a*y**b for a in range(4) for b in range(4-a)])@z['maps'][i]
T=pd.to_datetime(pd.Series(z['time'].astype(str))); a,b=pd.Timestamp(c.from_utc),pd.Timestamp(c.to_utc)
use=np.where((T>=a-pd.Timedelta('40min'))&(T<=b+pd.Timedelta('40min'))|(np.arange(len(T))%every==0))[0]
HY,HX=65,350; RAD=(2.,3.)
def pieces(key,y1):
    """Where the compressed pieces start, for the light and the quality flags only, as far as row y1."""
    B=archive.image_blocks(key); o={}
    for k in('data','dq'):
        A,dt,shape=B[k]; h=archive.read_range(key,A,A+63); pos=[A+6+int.from_bytes(h[4:6],'big')]
        if h[10:14]!=b'lz4\0': o[k]=(B[k],None); continue
        for _ in range((y1*shape[1]*np.dtype(dt).itemsize-1)//archive.CHUNK+1): pos.append(pos[-1]+4+int.from_bytes(archive.read_range(key,pos[-1],pos[-1]+3),'big'))
        o[k]=(B[k],pos)
    return o
def strip(i):
    for go in range(4):
        try:
            x,y=rough(i); y0=int(np.clip(round(y)-HY,0,4088-2*HY)); x0=int(np.clip(round(x)-HX,0,4088-2*HX)); key=archive.keys_for(PROG,z['exposure'][i],det)[0]
            ix=pieces(key,y0+2*HY); d,q=[archive._strip_rows(key,*ix[k],y0,y0+2*HY)[:,x0:x0+2*HX] for k in('data','dq')]
            return d.astype(float),q.astype('u4'),(x-x0,y-y0)
        except Exception as e: err=e; time.sleep(2)
    raise err
import json; PROG=json.load(open(H+f'results/flares-long-watch/sections/{c.section}/section.json'))['program']
def find(d,q):
    _,med,sd=sigma_clipped_stats(d,mask=~np.isfinite(d)|((q&1)>0),sigma=3); t=DAOStarFinder(threshold=8*sd,fwhm=1.7)(np.nan_to_num(d-med))
    n=[k for k in('x_centroid','xcentroid') if k in t.colnames][0]; return np.c_[t[n],t[n.replace('x','y',1)]],np.array(t['flux'])
d,q,p0=strip(use[0]); ref,rf=find(d,q); tree=cKDTree(ref); dist,tg=tree.query(p0); assert dist<1.5,dist
def line_up(P,guess):
    M=None; X=ref-p0
    for tol in(2.,.7,.5):
        Q=np.array(guess)+X if M is None else np.c_[np.ones(len(X)),X]@M
        r,j=cKDTree(P).query(Q); k=r<tol
        if k.sum()<15: raise ValueError('few stars')
        if M is None: guess=np.array(guess)+np.median(P[j[k]]-Q[k],0); M=np.array([guess,[1,0],[0,1]],float); continue
        M,*_=np.linalg.lstsq(np.c_[np.ones(k.sum()),X[k]],P[j[k]],rcond=None)
    return np.c_[np.ones(len(X)),X]@M,k.sum()
SC=SigmaClip(3)
def measure(i):
    try:
        d,q,g=strip(i); P,_=find(d,q); W,n=line_up(P,g)
        bad=~np.isfinite(d)|((q&7)>0); d0=np.nan_to_num(d); sky=ApertureStats(d0,CircularAnnulus(W,6,10),mask=bad,sigma_clip=SC).median
        out=[]
        for r in RAD:
            A=CircularAperture(W,r); f=np.array(aperture_photometry(d0,A)['aperture_sum'])-sky*A.area; nb=np.array(aperture_photometry(bad.astype(float),A)['aperture_sum'])
            f[(nb>0)|(W[:,0]<12)|(W[:,1]<12)|(W[:,0]>2*HX-12)|(W[:,1]>2*HY-12)]=np.nan; out.append(f)
        return np.array(out),n
    except Exception as e: return repr(e)[:90],0
t0=time.time()
with ThreadPoolExecutor(16) as ex: R=list(ex.map(measure,use))
ok=[k for k,r in enumerate(R) if not isinstance(r[0],str)]; lost=[r[0] for r in R if isinstance(r[0],str)]
t=T.values[use][ok]; t=pd.Series(pd.to_datetime(t)); F=np.array([R[k][0] for k in ok])       # image, circle, star
w=b-a; inn=((t>=a)&(t<=b)).values; near=((t>a-6*w-pd.Timedelta('1h'))&(t<b+6*w+pd.Timedelta('1h'))).values
quiet=near&((t<a-.1*w)|(t>b+((.5 if c.kind!='flare' else 1e3)*w))).values; out=(t<a-.5*w).values|(t>b+2*w).values
near_n=np.array([((np.hypot(*(ref-p).T)<7)&(rf>.15*rf[j])).sum()-1 for j,p in enumerate(ref)]); res=[]; L=pd.DataFrame(dict(utc=t))
for r in range(2):
    f=F[:,r]; med=np.nanmedian(f[out],0); g=(np.isfinite(f).mean(0)>.8)&(med>.4*med[tg])&(med<12*med[tg])&(near_n==0); g[tg]=False; J=np.where(g)[0]; N=f/med
    e=np.nanmedian(N[:,J],1); sc=1.4826*np.nanmedian(abs((N[:,J]/e[:,None])[out]-1),0); J=J[np.argsort(sc)[:30]]; e=np.nanmedian(N[:,J],1); y=N[:,tg]/e
    def height(y):
        A,B=y[inn&np.isfinite(y)],y[quiet&np.isfinite(y)]; s=1.4826*np.median(abs(B-np.median(B))); return 100*(np.median(A)/np.median(B)-1),125*s*np.sqrt(1/len(A)+1/len(B)),len(A),len(B)
    h,s,n1,n2=height(y); cs=np.array([height(N[:,j]/np.nanmedian(N[:,J[J!=j]],1))[0] for j in J])
    res.append(dict(name=name,circle_px=RAD[r],change_pct=h,error=s,images_in=n1,images_quiet=n2,comparison_stars=len(J),largest_comparison_change_pct=abs(cs).max(),typical_comparison_change_pct=np.median(abs(cs)))); L[f'brightness_{RAD[r]:.0f}px']=y; L[f'comparison_{RAD[r]:.0f}px']=e
pd.DataFrame(res).to_csv(f'{name}-result.csv',index=False); L.to_csv(f'{name}-light.csv',index=False)
print(pd.DataFrame(res).round(3).to_string(index=False),f'\nimages {len(ok)} of {len(use)}, failed {len(lost)} {set(lost)}, {time.time()-t0:.0f} s, stars lined up {np.median([R[k][1] for k in ok]):.0f}',flush=True)
