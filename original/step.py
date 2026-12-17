from cl import *
mask=np.isin(np.arange(len(p)),P)
def details(Q):
 for w,lst in enumerate(press):
  print(w,' '.join('%d:%s'%(i,','.join('%d/%d'%(j,Q[i,j]*10) for j in (Q[i]*mask).argsort()[:-5:-1])) for i in lst))
if __name__=='__main__':details(Q)
