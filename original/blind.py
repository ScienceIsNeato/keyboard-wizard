from learn import *
sc=np.load('models3.npy').mean(0)
def brief(k1,k2,sc=sc):
 for k in range(k1,k2):
  ii=spans[3][k]
  print(k,seq(sc[ii[P[ii]>0]].argmax(1)))
  for i in ii:
   if P[i]<-2 and e[i]<-35:continue
   print('%d %5d %3d %4.1f %2d %2d '%(i,p[i],p[i]-p[i-1],P[i],-e[i],-L[i]),' '.join('%s%.1f'%(chars[j],sc[i,j]) for j in sc[i].argsort()[:-5:-1]))
if __name__=='__main__':brief(0,17)
