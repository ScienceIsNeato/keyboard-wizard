from q import *
from sklearn.cluster import AgglomerativeClustering
def dist(q):
 u=q[np.ix_(P,P)]
 return (q-np.median(u))/u.std()
Q=dist(M)*.32+dist(D)*.16+dist(a)*.13+dist(b)*.12+dist(h)*.2+dist(c)*.07
def groups(q=Q,n=26):
 y11=AgglomerativeClustering(n_clusters=n,metric='precomputed',linkage='average').fit_predict((100-q)[np.ix_(P,P)])
 r='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
 index=np.argsort(-np.bincount(y11))
 map1={j:r[k] for k,i in enumerate(index) for j in P[y11==i]}
 print(' '.join(''.join(map1[t] for t in word) for word in press))
 for k,i in enumerate(index):
  jj=P[y11==i];print(r[k],np.round(np.mean(A[jj],0)).astype(int),*jj)
if __name__=='__main__':groups(Q,43)
