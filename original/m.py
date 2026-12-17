from k import *
def sim(y1,st=-6,end=11,wh=.65):
 t1=(p[:,None]+st)*48+np.arange(48*(end-st))
 z=y1[t1]
 f=np.fft.rfft(z*np.hanning(z.shape[1])**.45,2048)
 f=f/(np.mean(abs(f)**2,axis=0)**(wh/2)+1e-8)
 f[:, :17]=0; f[:,420:]=0
 f=f/np.linalg.norm(f,axis=1)[:,None]
 S=np.zeros((len(p),len(p)))
 for j in range(1,len(p)):
  u=np.fft.irfft(f[:j]*f[j].conj())*1024
  S[j,:j]=np.maximum(u[:,:270].max(1),u[:,-270:].max(1))
 return S+S.T
if __name__=='__main__':
 for k1,z in enumerate([sim(x,-6,10,.8),sim(x,-5,20,.6),sim(x,-5,7,.3)]):
  np.save('m%d'%k1,z)
