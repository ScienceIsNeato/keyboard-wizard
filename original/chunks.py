from sg import *
import re
texts=[para,para.replace('fox','for'),para.replace('surprisingly simple','surpringly simply')]
words=[re.sub('([A-Z])',r'^\1',t).lower().split() for t in texts]
ends=[marks[:39],marks[39:78],sorted([991,1264,*marks[78:-40],1426]),[*marks[-40:],1944]]
starts=[1,483,963,1443]
spans=[[np.arange(st,en) for st,en in zip([first]+[k+1 for k in bounds],bounds)] for first,bounds in zip(starts,ends)]
spans[2][0]=np.arange(963,969)
X=np.column_stack([H[:,:12],H[:,12:],L,e,F2[:,:13],F[:,:20],np.diff(H[:,:12],axis=1),np.r_[100,np.diff(p)],np.r_[np.diff(p),100]])
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier
def init(sets):
 score=.6*(-L-37)*-1+.18*(e+37)+.28*(H[:,6:9].mean(1)+37)-.2*(H[:,0:2].mean(1)+40)
 for step in range(4):
  train=[];out=[]
  for u in sets:
   for w,ii in zip(words[u],spans[u]):
    ids=sorted(ii,key=lambda j:-score[j])
    best=[]
    for j in ids:
     if len(best)<len(w) and all(abs(p[j]-p[k])>42 for k in best):best.append(j)
    train.extend(ii);out.extend(np.isin(ii,best))
  clf=ExtraTreesClassifier(n_estimators=130,min_samples_leaf=3,random_state=77+step).fit(X[train],out)
  q=clf.predict_proba(X)[:,1]
  score=4.4*(q-.5)+.15*(e+37)+.1*(L+37)
 return score
if __name__=='__main__':
 score=init([0,1])
 for u in range(4):
  for k,ii in enumerate(spans[u]):
   w=words[u][k] if u<3 else '?'
   pp=ii[score[ii]>0]
   if (u==2) or (len(pp)!=len(w) and u<2):print(u,k,w,len(pp),','.join(str(i)+('+' if score[i]>0 else '-') for i in ii if score[i]>-1.5))
 np.save('press',score)
