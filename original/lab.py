from prep import *
from sklearn.metrics.pairwise import cosine_similarity as cs
para="The quick brown fox jumps over the lazy dog. I have absolutely no idea whether this experiment is going to work, but I would be genuinely impressed if it did. Sometimes the most interesting questions have surprisingly simple answers."
def feats(r):
 x=np.fromfile('r%d'%r,'<f4')
 f=np.load('pt%d.npz'%r);p,e,l,low=[f[i] for i in ('p','e','l','low')]
 z=x[p[:,None]*48+np.arange(-12*48,60*48)]
 def spec(st,ln,step):
  d=z[:,48*(st+12):48*(st+12+ln)]
  k=np.fft.rfft(d*np.hanning(d.shape[1])**.5,2400)
  return 10*np.log10(1e-8+(abs(k[:,:600])**2).reshape(len(d),-1,step).mean(2))
 F=spec(-6,22,10)
 B=F[:,4:80]-F[:,4:80].mean(1,keepdims=True)
 F2=spec(1,47,2)[:,:40]
 H=np.stack([a[p[:,None]+np.arange(i,i+5)].max(1) for a in (l,e) for i in range(-10,50,5)],1)
 np.savez('f%d'%r,p=p,z=z,e=e[p],low=low,F=F,B=B,F2=F2,H=H)
if __name__=='__main__':
 for r in [12,13]:feats(r)
