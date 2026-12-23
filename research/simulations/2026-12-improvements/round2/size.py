# false-positive rate of the closed-form random-phase p on real 1928-99 labels, for useless AR(1) series turned into expanding percentiles
from waves import *
phi=float(sys.argv[1]); x=pickle.load(open(H/'waves_real.pkl','rb'))[1]; wk,T=x['wk'],x['T']; rng=np.random.default_rng(int(phi*1e4)); t0=time.time(); out=[]
from scipy.signal import lfilter
while time.time()-t0<50:
    z=lfilter([1],[1,-phi],rng.normal(size=len(wk)+2000))[2000:]; v=pct(z,wk)[0]; r=[]
    for y in T.values():
        ok=np.flatnonzero(~np.isnan(v)&~np.isnan(y)); a,b=ok[0],ok[-1]+1; c=contrast(y[a:b]); q=ranks(v[a:b]); r.append(cos_sf(c@q,cos_amps(c,q)))
    out.append(r)
o=np.array(out); print(f'phi {phi}: {len(o)} series; share p<.05',dict(zip(T,(o<.05).mean(0).round(3))),'p<.01',dict(zip(T,(o<.01).mean(0).round(3))),'p<.001',(o<.001).mean().round(4))
