"""What kind of star is LW-F2? Colors from the Roman project's own star lists and the Hubble Source Catalog, movement since 2003, and
corrected magnitudes for all seven candidates. usage, from the main folder: python star-type/star_type.py"""
import io,os,sys,urllib.request,warnings; warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial import cKDTree
HERE=os.path.dirname(os.path.abspath(__file__)); H=os.environ.get('ROMAN_HOME','.'); sys.path[:0]=[H+'/planet-search']
from planetsearch import archive
RA,DE=80.201381,-69.471995
def star_list(key,ra,de,size):
    """East and north of the position in arcseconds, and AB magnitude, from the star list that belongs to an image."""
    try: L=archive.read_list(key.replace('/L2/','/L4/').replace('_cal.asdf','_cat.parquet'),want=['x_psf','y_psf','ra_psf','dec_psf','psf_flux'])
    except (archive.Missing,KeyError,ValueError,OSError): return None
    x,y=(L['ra_psf']-ra)*np.cos(np.radians(de))*3600,(L['dec_psf']-de)*3600; k=(np.hypot(x,y)<size)&(L['psf_flux']>0); return np.c_[x[k],y[k],31.4-2.5*np.log10(L['psf_flux'][k])]
def near(p,q,r): d,i=cKDTree(p).query(q,distance_upper_bound=r); return np.isfinite(d),i
mad=lambda x:1.4826*np.nanmedian(abs(x-np.nanmedian(x)))
# 1. Every star within 80 arcseconds, in eight Roman filters (programs 1006 and 1041, October and November 2026)
o=pd.read_csv(HERE+'/images-used.csv',dtype=str)
with ThreadPoolExecutor(16) as ex: P=list(ex.map(lambda k:star_list(k,RA,DE,80),o.key))
ref=next(p for p,f in zip(P,o['filter']) if f=='f146' and p is not None); T=pd.DataFrame(ref[:,:2],columns=['east','north'])
for f in sorted(o['filter'].unique()):
    S=[]
    for p,g in zip(P,o['filter']):
        if g!=f or p is None: continue
        k,i=near(p[:,:2],ref[:,:2],.2); off=np.median(p[i[k],:2]-ref[k,:2],0); k,i=near(p[:,:2]-off,ref[:,:2],.06); s=np.full(len(ref),np.nan); s[k]=p[i[k],2]; S.append(s)
    S=np.array(S); T[f]=np.nanmedian(S,0); T[f+'_spread']=np.apply_along_axis(mad,0,S); T[f+'_images']=np.isfinite(S).sum(0)
j=np.hypot(T.east,T.north).idxmin()
# 2. The same stars in Hubble images of August 23, 2003 (Hubble Source Catalog version 3; AB magnitudes turned into Vega ones)
u=f'https://catalogs.mast.stsci.edu/api/v0.1/hsc/v3/summary/magaper2.csv?ra={RA}&dec={DE}&radius=0.024&pagesize=50000'
h=pd.read_csv(io.StringIO(urllib.request.urlopen(u,timeout=100).read().decode())); X=np.c_[(h.MatchRA-RA)*np.cos(np.radians(DE)),h.MatchDec-DE]*3600; Q=T[['east','north']].values
for r in(.15,.1,.1): k,i=near(X,Q,r); X=X-np.median(X[i[k]]-Q[k],0)
k,i=near(X,Q,.1); T['hubble_V']=np.where(k,h.A_F555W.values[np.minimum(i,len(h)-1)],np.nan); T['hubble_I']=np.where(k,h.A_F814W.values[np.minimum(i,len(h)-1)]-.42,np.nan); m=np.where(k[:,None],Q-X[np.minimum(i,len(h)-1)],np.nan)*1000/23.23
# 3. Movement against neighbors of similar brightness
w=k&(T.index!=j)&T.hubble_I.between(18.1,20.6)&(np.hypot(T.east,T.north)<45); A=np.c_[np.ones(len(T)),Q]; mv=[]
for a in(0,1):
    u_=w.values.copy()
    for _ in range(6): b=np.linalg.lstsq(A[u_],m[u_,a],rcond=None)[0]; e=m[:,a]-A@b; s=mad(e[u_]); u_=w.values&(abs(e)<3.5*s)
    mv.append((e[j],s)); T['moved_'+('east','north')[a]]=e
# 4. Place among its neighbors, and rough size
V,I=T.hubble_V,T.hubble_I; c=V-I; z=T.loc[j]; rc=c.between(.8,1.15)&I.between(18,19); n,e=np.histogram(I[rc],np.arange(18,19.01,.05)); n=np.convolve(n,[1,1,1],'same'); clump=e[n.argmax()]+.025; gb=c[(abs(V-z.hubble_V)<.35)&(c>.75)&(c<1.2)&(T.index!=j)]
out=[('V (Vega), Hubble 2003',z.hubble_V),('I (Vega), Hubble 2003',z.hubble_I),('V-I',c[j]),('V-I of giants at the same V, middle',gb.median()),('their spread',mad(gb)),('number of them',len(gb)),('red clump I, same catalog',clump),('moved east, mas a year, against neighbors',mv[0][0]),('moved north',mv[1][0]),('spread of one star, east',mv[0][1]),('spread, north',mv[1][1])]
for red in(.05,.10,.15):                                 # dust: E(V-I); typical total toward this galaxy is about 0.1
    q=c[j]-red; t=5040/(.3575+.9069*q-.2025*q*q+.0395*q*-.4-.0551*-.4-.0061*.16)     # Ramirez and Melendez 2005, giants, metals at 40% of the Sun's
    Mv=-.22+(z.hubble_I-clump)+q; L=10**(-.4*(Mv-.25-4.74)); out+=[(f'temperature in K if dust reddens by {red:.2f}',t),('  light in Suns',L),('  width in Suns',L**.5*(5772/t)**2)]
band=3.631e-20*10**(-.4*z.f146)*2.998e14*(1/.93-1/2.0)*4*np.pi*(49.59e3*3.0857e18)**2
l=pd.read_csv(HERE+'/../light/LW-F2.csv') if os.path.exists(HERE+'/../light/LW-F2.csv') else None
if l is not None: y=l.brightness/np.nanmedian(l.brightness[l.hours<17])-1; g=(l.hours>17.9)&y.notna(); out+=[('extra light up to the last image, erg, F146 only, at 49.6 kpc',band*np.trapezoid(y[g],l.hours[g]*3600))]
out=pd.DataFrame(out,columns=['what','value']); out.to_csv(HERE+'/lw-f2-numbers.csv',index=False,float_format='%.4g'); print(out.to_string(index=False)); print(z[[f for f in T if f[0]=='f' and len(f)==4]].round(3).to_string())
T.round(4).to_csv(HERE+'/neighbors.csv',index=False)
# 5. Magnitudes of all seven, from the Roman lists of 12 quiet images each
cand=pd.read_csv(HERE+'/../candidates.csv'); rows=[]
im=pd.read_csv(HERE+'/quiet-images.csv')
for r in cand.itertuples():
    with ThreadPoolExecutor(12) as ex: p=list(ex.map(lambda x:star_list(f'roman/public/1018/L2/{x}_{r.section[-5:]}_f146_cal.asdf',r.ra,r.dec,1),im[im.name==r.name].image))
    v=[q[np.hypot(q[:,0],q[:,1]).argmin()] for q in p if q is not None and len(q)]; v=np.array([q[2] for q in v if np.hypot(q[0],q[1])<.06]); rows.append((r.name,len(v),np.median(v) if len(v) else np.nan,mad(v) if len(v) else np.nan))
M=pd.DataFrame(rows,columns=['name','images','mag_f146_ab','spread']).round(3); M.to_csv(HERE+'/magnitudes.csv',index=False); print(M.to_string(index=False))
