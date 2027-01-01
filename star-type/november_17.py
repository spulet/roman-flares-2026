"""LW-F2 in the November 17, 2026 watch: steady, or another flare? Roman's own star lists, compared with steady neighbors.
Downloads the public star lists of the images named in light/LW-F2-november-17.csv (about half a minute), and writes that table again with its brightness."""
import os,sys; H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0]=[os.path.join(H,'planet-search'),os.path.join(H,'code','planet-search')]
import numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); from planetsearch import archive; from concurrent.futures import ThreadPoolExecutor as TP; from scipy.spatial import cKDTree
RA,DE=80.201381,-69.471995; c=np.cos(np.radians(DE)); TABLE=os.path.join(H,'light','LW-F2-november-17.csv'); v=pd.read_csv(TABLE)
def one(r):
    try: L=archive.read_list(f'roman/public/1018/L4/{r.image}_wfi02_f146_cat.parquet',want=['ra_psf','dec_psf','x_psf','y_psf','psf_flux'])
    except Exception as e: return None
    e,n=(L['ra_psf']-RA)*c*3600,(L['dec_psf']-DE)*3600; q=(np.hypot(e,n)<60)&(L['psf_flux']>0); return np.c_[e[q],n[q],L['psf_flux'][q]]
with TP(24) as ex: P=list(ex.map(one,v.itertuples()))
g=[i for i,p in enumerate(P) if p is not None and len(p)>100]; t=pd.to_datetime(v.start_utc.iloc[g],format='ISO8601'); h=((t-t.iloc[0]).dt.total_seconds()/3600).values; P=[P[i] for i in g]; ref=P[len(P)//2]; j=np.argmin(np.hypot(*ref[:,:2].T)); S=np.full((len(P),len(ref)),np.nan)
for i,p in enumerate(P):
    a,q=cKDTree(p[:,:2]).query(ref[:,:2],distance_upper_bound=.3); k=np.isfinite(a); o=np.median(p[q[k],:2]-ref[k,:2],0); a,q=cKDTree(p[:,:2]-o).query(ref[:,:2],distance_upper_bound=.06); k=np.isfinite(a); S[i,k]=p[q[k],2]
S/=np.nanmedian(S,0); m=ref[:,2]; N=np.where((m>.5*m[j])&(m<4*m[j])&(np.isfinite(S).mean(0)>.9))[0]; N=N[N!=j]; sd=1.4826*np.nanmedian(abs(S[:,N]/np.nanmedian(S[:,N],1)[:,None]-1),0); N=N[sd<np.quantile(sd,.7)]; S/=np.nanmedian(S[:,N],1)[:,None]; S/=np.nanmedian(S,0)
print('visits',len(v),'used',len(P),'start',t.iloc[0],'end',t.iloc[-1],'hours %.2f'%h[-1],'star seen',np.isfinite(S[:,j]).sum(),'neighbors',len(N)); print('biggest gaps h',np.sort(np.diff(h))[-3:].round(2))
b=np.arange(len(P))//8; B=pd.DataFrame(S).groupby(b).median().values*100-100; H=pd.Series(h).groupby(b).mean().values; near=N[(m[N]>.7*m[j])&(m[N]<1.5*m[j])]
print('LW-F2 averages of 8:',dict(zip(H.round(2),B[:,j].round(2)))); print('their spread: LW-F2 %.3f%%, similar neighbors %.3f%% (%d); highest LW-F2 %.2f%%, neighbors middle highest %.2f%%'%(B[:,j].std(),np.median(B[:,near].std(0)),len(near),B[:,j].max(),np.median(B[:,near].max(0)))); print('share of neighbors with larger spread %.0f%%'%(100*(B[:,near].std(0)>B[:,j].std()).mean()))
o=pd.DataFrame(dict(image=v.image.values[g],start_utc=v.start_utc.values[g],hours=h.round(4),change_pct=(S[:,j]*100-100).round(3),average_of_8=B[b,j].round(3))); o.to_csv(TABLE,index=False)
