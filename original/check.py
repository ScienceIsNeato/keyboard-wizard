from train import *
T=np.load('T.npy')
if __name__=='__main__':
 lab,sc=fit([0,1,2],T)
 for u in range(4):
  for k,ii in enumerate(spans[u]):
   if u==3:continue
   if k>0 and k%10!=0:continue
   print(k,[seq(np.array([lab[i] for i in a if i in lab],int)) for a in spans[u][k:k+10]])
 for u in range(4):
  for r in range(4):
   a1,b1=[np.concatenate(spans[i]) for i in (u,r)]
   a1=a1[P[a1]>0];b1=b1[P[b1]>0];st=T[np.ix_(a1,b1)]
   if u==r:np.fill_diagonal(st,0)
   print(u,r,len(a1),np.round(np.percentile(st.max(1),[10,50,90]),2),np.round([e[a1].mean(),low[a1].mean()],2))
