from check import *
from sklearn.metrics import accuracy_score
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.kernel_ridge import KernelRidge
from scipy.special import softmax
from sklearn.preprocessing import normalize
def spec(st,ln,step,lo=0,hi=500):
 d=z[:,48*(st+12):48*(st+12+ln)]
 k=np.fft.rfft(d*np.hanning(d.shape[1])**.52,2400)
 return 10*np.log10(1e-8+(abs(k[:,lo:hi])**2).reshape(len(d),-1,step).mean(2))
def scale(f,ad=True):
 zf=f.copy()
 if ad:
  for aa in [slice(0,cut),slice(cut,None)]:
   zf[aa]=StandardScaler().fit(zf[aa][P[aa]>0]).transform(zf[aa])
 return StandardScaler().fit_transform(zf).clip(-4,4)
def ft():
 d=[]
 for s1 in [F2[:,:15],spec(-4,34,3,6,81),spec(-5,20,6,12,162),spec(-4,15,12,0,480),spec(-4,10,10,0,420),spec(1,28,20,0,480),spec(-4,34,4,0,400),spec(-4,19,20,0,580)]:
  d.append(scale(s1));d.append(scale(norm(s1)))
 d.append(scale(np.column_stack([e,L,H[:,3:9],H[:,13:18]])))
 return np.column_stack([x/np.sqrt(x.shape[1]) for x in d])
def kern():
 V=ft()
 A=cs(V)
 S=simset()
 M=np.mean([K for K in S[:2]],axis=0)
 return [A,M,S[2],S[3],S[4],S[0],S[1],cs(scale(F2[:,:15]))]
def results(sets,lab,ks):
 ix=np.array(list(lab));y=np.array(list(lab.values()))
 V=ft()
 ksm=np.stack([v[:,ix] for v in ks])
 K=sum((np.exp(x*g)-1)/(np.exp(g)-1)*w for x,g,w in zip(ksm,[1.4,1,1,1,1.5,1,1,1],[.2,.05,.06,.14,.24,.09,.14,.08]))
 yh=np.eye(len(chars))[y]
 m1=K@np.linalg.solve(K[ix]+.25*np.eye(len(ix)),yh)
 clf=LogisticRegression(C=1.4,max_iter=300).fit(V[ix],y)
 m2=clf.decision_function(V)
 clf=LDA(solver='lsqr',shrinkage=.68).fit(V[ix],y)
 m3=clf.decision_function(V)
 clf=ExtraTreesClassifier(n_estimators=300,min_samples_leaf=1,random_state=1).fit(V[ix],y)
 m4=clf.predict_proba(V)
 m5=model(T,lab,sets,3)
 m6=np.stack([logsumexp(12*K[:,y==j],axis=1)-.5*np.log(sum(y==j)) for j in range(len(chars))],1)
 return [m1*17,m2,m3*.12,m4*18,m5,m6*1.6]
def prt(sc,pp,u=3):
 for k,ii in enumerate(spans[u]):
  jj=ii[pp[ii]>0]
  print(k,round(p[ii[-1]]/1000,2),seq(sc[jj].argmax(1)),' '.join(seq(sc[j].argsort()[:-5:-1]) for j in jj))
def assess(sc,u=2,pp=P):
 matches=[];tot=0;ok=[]
 for w,ii in zip(words[u],spans[u]):
  jj=ii[pp[ii]>0]
  res=seq(sc[jj].argmax(1))
  ok.append(w==res)
  if len(w)==len(jj):
   matches.extend([a==b for a,b in zip(w,res)])
   tot+=1
 print(tot,sum(ok),sum(matches),len(matches),round(np.mean(matches),3))
if __name__=='__main__':
 ks=kern()
 for sets in ([0,1],[0,1,2]):
  lab,_=fit(sets,T)
  mm=results(sets,lab,ks)
  np.save('models%d'%len(sets),mm)
  sco=np.mean(mm,0)
  if len(sets)==2:
   for sc in mm+[sco]:assess(sc)
   prt(sco,P,u=2)
  else:prt(sco,P)
