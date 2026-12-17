from d import *
def spec(st=-5,ln=22):
 d=np.array([x[48*(t+st):48*(t+st+ln)] for t in p])
 k=np.fft.rfft(d*np.hanning(d.shape[1])**.55,2400)
 return abs(k[:,:800])**2
S=spec()
F=10*np.log10(1e-10+S.reshape(len(p),-1,10).mean(2))
from sklearn.metrics.pairwise import cosine_similarity as cs
from scipy.spatial.distance import cdist
def norm(f): return f-f.mean(1,keepdims=True)
B=norm(F[:,4:]);B-=B.mean(0)
D=cs(B); np.fill_diagonal(D,0)
def bins(i):
 return ''.join(' .-oO8#'[np.clip(round(z/4)+2,0,6)] for z in B[i].reshape(-1,2).mean(1))
if __name__=='__main__':
 for i,t in enumerate(p):
  if e[t]>-38 or v[t]>-34 or D[i].max()>.8:print('%3d %5d %3d %3d %3d '%(i,t,t-p[i-1] if i else 0,v[t],e[t]),bins(i), ' '.join('%d:%d'%(j,100*D[i,j]) for j in D[i].argsort()[:-4:-1]))
