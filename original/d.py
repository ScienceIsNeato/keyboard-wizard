from a import *
C=np.load('c2.npy')
J=C.argsort()[:,::-1]
def show(ii):
 for i in ii:
  t=p[i]; print('%3d %5d %3d %3d %3d '%(i,t,t-p[i-1] if i else 0,v[t],e[t]),' '.join('%3d/%02d'%(j,100*C[i,j]) for j in J[i,:6]))
if __name__=='__main__':show([*range(32),*np.where(p>27500)[0][:21]])
