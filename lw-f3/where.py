"""LW-F3: does the extra light come from the star? 1) star positions in Roman's own lists, in and out of the event. 2) difference of image stacks with each image
lined up on its neighbors (two images with a cosmic ray beside the star are left out), and the same for neighbors given a planted rise of the same size."""
import os,sys; H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0]=[os.path.join(H,'planet-search')]
import numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
from concurrent.futures import ThreadPoolExecutor as TP
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from planetsearch import archive
RA,DE=79.617479,-69.881026; c=np.cos(np.radians(DE)); d=pd.read_csv(os.path.join(H,'light','LW-F3.csv')); ray=['r0101802001001001091_0001','r0101802001001001093_0001']; use=d[(d.hours<9)&~d.image.isin(ray)].reset_index(drop=True)  # those two images have a cosmic ray beside the star
h=use.hours.values; inn=(h>2.65)&(h<3.9); out=(h<2.2)|(h>5)
key=[f'roman/public/1018/L2/{x}_wfi18_f146_cal.asdf' for x in use.image]
def lst(k):
    try: L=archive.read_list(k.replace('/L2/','/L4/').replace('_cal.asdf','_cat.parquet'),want=['ra_psf','dec_psf','x_psf','y_psf','psf_flux'])
    except Exception: return None
    e,n=(L['ra_psf']-RA)*c*3600,(L['dec_psf']-DE)*3600; q=np.hypot(e,n)<32; return np.c_[e[q],n[q],L['x_psf'][q],L['y_psf'][q],L['psf_flux'][q]]
with TP(16) as ex: P=list(ex.map(lst,key))
ref=next(p for p in P if p is not None); S=np.full((len(P),len(ref),5),np.nan)
for i,p in enumerate(P):
    if p is None: continue
    a,j=cKDTree(p[:,:2]).query(ref[:,:2],distance_upper_bound=.3); k=np.isfinite(a); o=np.median(p[j[k],:2]-ref[k,:2],0); a,j=cKDTree(p[:,:2]-o).query(ref[:,:2],distance_upper_bound=.05); k=np.isfinite(a); S[i,k]=p[j[k]]
m=-2.5*np.log10(np.nanmedian(S[:,:,4],0))+31.4; t=np.argmin(np.hypot(*ref[:,:2].T)); full=np.isfinite(S[:,:,0]).mean(0)>.9; good=full&(m<21.3)&(m>17.5); good[t]=False; G=np.where(good)[0]
pos=np.nanmedian(S[:,:,:2],0)
# line every image up on neighbors: x,y = linear map of mean sky position
M=[]; rms=[]
for i in range(len(P)):
    if P[i] is None: M.append(None); continue
    A=np.c_[np.ones(len(G)),pos[G]]; Y=S[i][G][:,2:4]; w=np.isfinite(Y[:,0])
    for _ in range(5): b=np.linalg.lstsq(A[w],Y[w],rcond=None)[0]; r=np.hypot(*(Y-A@b).T); w=r<3*np.nanmedian(r)
    M.append(b); rms.append(np.nanmedian(r[w]))
print('images',len(P),'in event',inn.sum(),'neighbors',len(G),'typical fit px',np.round(np.median(rms),3),'mag',m[t])
res=np.array([S[i][:,2:4]-np.c_[np.ones(len(ref)),pos]@M[i] if M[i] is not None else np.full((len(ref),2),np.nan) for i in range(len(P))])
mv=np.nanmean(res[inn],0)-np.nanmean(res[out],0); near=good&(abs(m-m[t])<.5); sd=np.nanstd(mv[near],0)
f=np.nanmean(S[inn][:,t,4])/np.nanmean(S[out][:,t,4])-1; print('rise in the lists %.2f%%'%(100*f)); print('star moved px',mv[t].round(4),'same for',near.sum(),'neighbors, scatter',sd.round(4)); print('would move if light is 0.62 px off: %.4f'%(.62*f/(1+f)),' -> implied offset px',(mv[t]/f).round(3),'+-',(sd/f).round(3))
# pixels
N,st=61,.25; g=(np.arange(N)-N//2)*st; gx,gy=np.meshgrid(g,g); C=np.where(good&(abs(m-m[t])<.6)&(np.hypot(*pos.T)<25))[0]
C=[q for q in C if np.sort(np.hypot(*(pos[m<22.5]-pos[q]).T))[1]>.45][:40]; T=[t]+list(C); print('control stars',len(C))
def cut(i):
    try:
        xy=np.array([np.r_[1,pos[q]]@M[i] for q in T]); y0=max(int(xy[:,1].min())-12,0); y1=min(int(xy[:,1].max())+13,4088); D,sat,bad=archive.read_strip(key[i],y0,y1,archive.strip_index(key[i])); D=D.astype(float); D[bad]=np.nan
        return np.array([map_coordinates(D,[gy+q[1]-y0,gx+q[0]],order=1,cval=np.nan) for q in xy])
    except Exception as e: return np.full((len(T),N,N),np.nan)
sel=np.where((inn|((h>.6)&(h<2.2))|((h>5)&(h<6.5))))[0]; sel=[i for i in sel if M[i] is not None]
with TP(16) as ex: R=np.array(list(ex.map(cut,sel)))
I=inn[sel]; a,b=np.nanmean(R[~I],0),np.nanmean(R[I],0); rr=np.hypot(gx,gy)
def center(D,A):
    """where the difference sits: fit of the star's own picture, moved, to the difference"""
    A=A-np.nanmedian(A[rr>6]); D=D-np.nanmedian(D[(rr>4)&(rr<7)]); w=rr<2.2; best=None
    for s in(1,.25,.05):
        c0=(0,0) if best is None else best[1:3]; u=np.arange(-6,7)*s*(1 if s<1 else .5)
        for dx in c0[0]+u:
            for dy in c0[1]+u:
                K=map_coordinates(A,[(gy-dy)/st+N//2,(gx-dx)/st+N//2],order=1,cval=0)[w]; B=np.c_[K,np.ones(len(K))]; q,_,_,_=np.linalg.lstsq(B,D[w],rcond=None); e=((D[w]-B@q)**2).sum()
                if q[0]>0 and (best is None or e<best[0]): best=(e,dx,dy,q[0])
    return best[1:]
x=center(b[0]-a[0],a[0]); print('LW-F3 difference: offset px',np.round(x[:2],2),'distance %.2f'%np.hypot(*x[:2]),'height %.2f%%'%(100*x[2]))
bg=lambda A:np.nanmedian(A[rr>6]); O=np.array([center(b[k]+f*(b[k]-bg(b[k]))-a[k],a[k]) for k in range(1,len(T))]); dd=np.hypot(O[:,0],O[:,1]); print('planted rise on controls: offsets px, middle %.2f, 84%% below %.2f, share over 0.5: %.0f%%'%(np.median(dd),np.quantile(dd,.84),100*(dd>.5).mean()),'heights',np.round(100*np.quantile(O[:,2],[.16,.5,.84]),2))
Z=np.array([[np.nansum((b[k]-a[k])[rr<2])/np.nansum((a[k]-bg(a[k]))[rr<2])] for k in range(len(T))])[:,0]; print('plain change inside 2 px: LW-F3 %.2f%%, controls middle %.2f%% scatter %.2f%%'%(100*Z[0],100*np.median(Z[1:]),100*1.4826*np.median(abs(Z[1:]-np.median(Z[1:])))))
np.savez(os.path.join(H,'lw-f3','stacks.npz'),out=a,inn=b,st=st,offsets=O)
