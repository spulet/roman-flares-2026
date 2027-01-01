"""A second, stronger image check of the long finds, with up to 30 images during and 40 around each, and a look at the known-star lists."""
import sys; H=(__import__('os').environ.get('ROMAN_HOME', '.').rstrip('/') + '/'); sys.path[:0]=[H+'planet-search',H+'results/flares-long-watch/code']
import numpy as np,pandas as pd,json,warnings; warnings.filterwarnings('ignore')
from concurrent.futures import ProcessPoolExecutor
from planetsearch import pictures,catalogs
from planetsearch.measure import Section
D0=H+'results/flares-long-watch/sections/'
def one(a):
    n,rec=a; s=Section(D0+n); e=pd.DataFrame(rec); z=np.load(D0+n+'/place.npz',allow_pickle=True); h=z['hours']; N=len(h)
    D=dict(X=z['X'],mag=z['mag'],maps=z['maps'],frames=pd.DataFrame(dict(exposure=z['exposure'].astype(str))))
    def plan(r):
        g=e.loc[r.Index]; k=int(g['at']) if g.way=='forward' else N-1-int(g['at']); st=1 if g.way=='forward' else -1
        m=int(min(max(g.fade_minutes*.8/1.95,6),30)); i=np.sort(np.arange(k+2*st,k+st*(m+2),st)); o=np.sort(np.arange(k-10*st,k-50*st,-st)); return [(i[(i>=0)&(i<N)],o[(o>=0)&(o<N)])],[o[(o>=0)&(o<N)]]
    c=pd.DataFrame(dict(star=e.star,d=2.5*np.log10(1-np.minimum((10**(.4*e.height_mag)-1)*.75,.9))),index=e.index)
    r=pictures.check(s,D,c,plan,say=lambda *x:None,threads=24).drop(columns=['star']).add_prefix('L_')
    e=pd.concat([e,r],axis=1); gaia=pd.read_csv(D0+n+'/known_gaia.csv'); vsx=pd.read_csv(D0+n+'/known_vsx.csv')
    zz=np.load(D0+n+'/stars.npz'); g=gaia.apply(pd.to_numeric,errors='coerce'); dx,dy,m=catalogs.position_error(zz['ra'],zz['dec'],-2.5*np.log10(np.maximum(zz['sn'],1e-3)),g.rename(columns=dict(RA_ICRS='ra',DE_ICRS='dec')))
    e['pos_err']=[f'{dx:.3f},{dy:.3f}']*len(e)
    for nm,t,(a_,b_) in (('gaia',g,('RA_ICRS','DE_ICRS')),('vsx',vsx,tuple(vsx.columns[:2]))):
        A,B=pd.to_numeric(t[a_],errors='coerce').values,pd.to_numeric(t[b_],errors='coerce').values; out=[]
        for q in e.itertuples():
            d=np.hypot((A-q.ra)*np.cos(np.radians(q.dec)),B-q.dec)*3600; j=int(np.nanargmin(d)); out.append(f'{d[j]:.2f}" '+' '.join(str(v) for v in (t if nm=='vsx' else gaia).iloc[j,2:].tolist()))
        e[nm]=out
    return e
if __name__=='__main__':
    d=pd.read_pickle(sys.argv[1])
    with ProcessPoolExecutor(5) as ex: R=pd.concat(ex.map(one,[(n,g.reset_index(drop=True).to_dict('records')) for n,g in d.groupby('section')]),ignore_index=True)
    R.to_pickle(sys.argv[2]); print(R[['section','star','way','strength','fade_minutes','rise_pct','mag','ra','dec']+[c for c in R if c[:2]=='L_' and c not in('L_note','L_depth_all_pct','L_other_strength')]+['gaia','vsx','pos_err']].round(3).T.to_string())
