from dat import *
def db(x):return 10*np.log10(1e-9+np.mean(x**2,1))
L=10*np.log10(1e-9+np.mean(10**(H[:,3:11]/10),axis=1))
marks=np.where(sel&(dur<-0)&(dur>-45))[0]
def status(st,end):
 i=st
 for j in list(marks[(marks>=st)&(marks<end)])+[end]:
  print(j,round(p[j]/1000,2),j-i,sum(L[i:j]>-37), ' '.join('%d:%d/%d'%(k,-e[k],-L[k]) for k in range(i,j) if L[k]>-37 or e[k]>-33))
  i=j+1
if __name__=='__main__':
 for st,end in [(0,469),(480,949),(954,1435),(1443,1945)]:status(st,end)
