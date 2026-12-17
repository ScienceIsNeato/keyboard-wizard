from n import *
def simple(j):
 return (str(j)+' '+str(p[j])+' '+ ' '.join(map(str,(-A[j]).round().astype(int)))+' '+top(M,j,3))
if __name__=='__main__':
 for w,ii in enumerate(np.split(np.arange(len(p)),sp+1)):
  print(w,' '.join('%s:%d.%d'%(j,-L[j],-e[p[j]]) for j in ii[:-1] if L[j]>-43 or e[p[j]]>-35))
