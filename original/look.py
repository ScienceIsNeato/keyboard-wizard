from blind import *
def analyze():
 for k in [0,1,2,3,4,10,11,12,13,14,19,20,21,22,23,25,26,27,30,32,35,37,38,40]:
  print(k)
  for i in spans[3][k]:
   if P[i]<-2.3 and e[i]<-35:continue
   A=T[i].copy(); A[:cut]=0;A[P<-1.7]=0;A[i]=0
   print('%d %s'%(i,seq(sc[i].argsort()[:-4:-1])), ' '.join('%d%s%.1f'%(j,seq(sc[j].argsort()[:-3:-1]),A[j]) for j in A.argsort()[:-4:-1]))
if __name__=='__main__':analyze()
