from sg import *
import time
def cross(lo,hi,st,end,ds,r,wh=.0):
 q=s.sosfiltfilt(s.butter(3,[lo,hi],fs=48000,btype='bandpass',output='sos'),z)[:,48*(12+st):48*(12+end):ds]
 if wh:
  ff=np.fft.rfft(q)
  q=np.fft.irfft(ff/(np.mean(abs(ff)**2,axis=0)**(wh/2)+1e-4),n=q.shape[1])
 q*=np.hanning(q.shape[1])**.35
 q=np.ascontiguousarray(q/np.linalg.norm(q,axis=1)[:,None],dtype='f')
 W=q@q.T
 for i in range(1,r+1):
  X=np.ascontiguousarray(q[:,i:])@np.ascontiguousarray(q[:,:-i]).T
  np.maximum(W,X,out=W);np.maximum(W,X.T,out=W)
 return W
if __name__=='__main__':
 for i,params in enumerate([(330,1220,-4,18,6,23),(180,720,-3,30,10,15),(60,185,-4,43,16,12),(1120,3900,-4,13,3,48),(390,8200,-6,11,2,96,.52),(3700,8900,-5,11,2,70)]):
  st=time.time();m=cross(*params);np.save('sq%d'%i,m);print(i,time.time()-st,flush=True)
