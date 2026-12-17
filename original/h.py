from g import *
U=np.unique(np.r_[p,s.find_peaks(v,distance=25,prominence=9,height=-45)[0]])
T=np.array([t for t in U if t in p or abs(t-p).min()>=15])
T=T[(T>=2200)&(T<39500)]
def info(t):
 z=e[t-9:t+36];r=v[t-9:t+36]
 i=np.argmin(abs(t-p))
 ds=cs(B[i:i+1],B[sp].mean(0,keepdims=True))[0,0]
 return '%4s %5d %3d %3d %3d %3d %3d %3d  %s %d'%((str(i) if p[i]==t else '+'),t, (t-T[np.searchsorted(T,t)-1]),v[t],e[t],max(r[19:34]),np.mean(r[9:29]),np.mean(z[9:29]),''.join(' .-+xX#@'[np.clip(round((k+57)/5),0,7)] for k in r[::3]),ds*100)
if __name__=='__main__':
 for t in T:
  if t<6300 or 10000<t<16500 or abs(t-p).min()>=15: print(info(t))
