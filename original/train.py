from chunks import *
from scipy.special import softmax, logsumexp
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import rbf_kernel
P=np.load("press.npy")
chars=np.array(list('etaoinshrdlucmfwypvbgkjqxz^.,'))
ids={v:k for k,v in enumerate(chars)}
def ints(a):return [ids[v] for v in a]
def norm(x):return (x-x.mean(1)[:,None])
def simset():
 sq=[np.load('sq%d.npy'%i) for i in range(6)]
 for F1 in [B,F[:,:60],F2[:,:14],norm(F[:,:36]),norm(F[:,:70].reshape(len(p),12,5).mean(2))]:
  v=StandardScaler().fit_transform(F1).astype('f')
  sq.append(cs(v))
 return sq
def makeK(sq):
 keep=np.where(P>0)[0]
 K=[]
 for a in sq:
  sd=a[np.ix_(keep,keep)]
  K.append(np.clip((a-np.mean(sd))/np.std(sd),-5,7))
 T=sum(k*w for k,w in zip(K,[.12,.10,.065,.14,.23,.025,.09,.09,.04,.05,.04]))
 return T
def align(w,ii,pr,sc,bonus=1):
 n,m=len(ii),len(w)
 f=np.full((n+1,m+1),-1e4)
 back={}
 f[0,0]=0
 for i in range(n+1):
  for j in range(m+1):
   if j>0 and f[i,j-1]-1.8>f[i,j]:f[i,j]=f[i,j-1]-1.8;back[i,j]=(i,j-1)
   if i==0:continue
   if f[i-1,j]>f[i,j]:f[i,j]=f[i-1,j];back[i,j]=(i-1,j)
   if j>0:
    h=i-1
    while h>0 and p[ii[i-1]]-p[ii[h-1]]<38:h-=1
    a=f[h,j-1]+pr[ii[i-1]]+sc[ii[i-1],ids[w[j-1]]]*bonus
    if a>f[i,j]:f[i,j]=a;back[i,j]=(h,j-1)
 i,j=n,m;hits=[]
 while i+j:
  h,k=back[i,j]
  if i!=h and j!=k:hits.append((ii[i-1],ids[w[j-1]]))
  i,j=h,k
 return hits[::-1]
def label(sets,sc=None,pr=P,bonus=1):
 if sc is None:sc=np.zeros((len(p),len(chars)))
 return {int(i):int(c) for u in sets for w,ii in zip(words[u],spans[u]) for i,c in align(w,ii,pr,sc,bonus)}
def model(T,labs,train,rate=2):
 ix=np.array(list(labs))
 y=np.array(list(labs.values()))
 A=T[:,ix].copy()
 A[np.abs(np.arange(len(p))[:,None]-ix)<1]=-10
 K=np.stack([logsumexp(A[:,y==j]*rate,axis=1)-.8*np.log(1+sum(y==j)) if (y==j).any() else np.zeros(len(p)) for j in range(len(chars))],1)
 return K-K.mean(1,keepdims=True)
def fit(sets,T):
 labs=label(sets)
 for r in range(4):
  sc=model(T,labs,sets,2)
  labs=label(sets,sc,bonus=.58)
 return labs,sc
def seq(x):return ''.join(chars[x])
def inspect(sc,pr=P,us=[2,3]):
 for u in us:
  for k,ii in enumerate(spans[u]):
   ind=ii[pr[ii]>0]
   print(k,words[u][k] if u<3 else '',seq(sc[ind].argmax(1)), ' '.join(seq(sc[j].argsort()[:-4:-1]) for j in ind))
if __name__=='__main__':
 S=simset()
 T=makeK(S)
 np.save('T',T)
 ll,sc=fit([0,1],T)
 inspect(sc)
