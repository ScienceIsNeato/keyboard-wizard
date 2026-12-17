from j import *
Z=np.array([x[t*48-384:t*48+1728] for t in p])
def power(z):return 10*np.log10(np.mean(z**2,1)+1e-10)
def freq(f1,f2,st=0,ed=28):
 return power(s.sosfilt(s.butter(2,[f1,f2],fs=48000,btype='bandpass',output='sos'),x)[(p[:,None]+st)*48+np.arange(48*(ed-st))])
A=np.stack([freq(50,170,6,45),freq(200,550,1,26),freq(550,1200,-3,20),freq(1200,2800,-4,16),freq(2800,6400,-5,14),freq(6400,11900,-6,12)],1)
L=A[:,0]
if __name__=='__main__':
 for w,ii in enumerate(np.split(np.arange(len(p)),sp+1)):
  print('%2d'%w,' '.join(('%d'%i+('!' if i in sp else '')+':' + '.'.join(map(str,(-A[i,:2]).round().astype(int)))) for i in ii if L[i]>-38 or A[i,1]>-48))
