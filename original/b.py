from a import *
def corr(z,L=20,st=-5,r=7):
 d=np.array([z[48*(t+st):48*(t+st+L)] for t in p])
 d/=np.linalg.norm(d,axis=1)[:,None]
 f=np.fft.rfft(d,n=2*d.shape[1])
 C=np.zeros((len(p),len(p)))
 for i in range(len(p)):
  g=np.fft.irfft(f[:i]*f[i].conj())
  C[i,:i]=np.maximum(g[:,:48*r].max(axis=1),g[:,-48*r:].max(axis=1))
 return C+C.T
if __name__=='__main__':
 for j,z in enumerate((x,y,s.sosfilt(s.butter(3,650,fs=48000,btype='highpass',output='sos'),x))):
  C=corr(z);np.save('c%d'%j,C)
