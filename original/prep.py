import numpy as np,scipy.signal as s
from scipy.ndimage import gaussian_filter1d as gf
def env(z):
 return 10*np.log10(gf((z[:len(z)//48*48].reshape(-1,48)**2).mean(axis=1),1)+1e-10)
def filt(z,lo,hi):
 return s.sosfilt(s.butter(3,[lo,hi],fs=48000,btype='bandpass',output='sos'),z)
if __name__=='__main__':
 for r in [12,13]:
  x=np.fromfile('r%d'%r,'<f4')
  e=env(filt(x,1800,13000));l=env(filt(x,48,190))
  p=s.find_peaks(e,distance=28,prominence=7,height=-55)[0];p=p[(p>1200)&(p<len(e)-520)]
  print(r,len(p),np.percentile(e[p],[10,30,50,75,90,95,99,99.9]))
  low=np.array([l[t+6:t+52].max() for t in p])
  print(np.percentile(low,[10,30,50,75,90,95,99,99.9]))
  for i,t in enumerate(p):
   if t<6500:print(i,t,round(e[t]),round(low[i]))
  np.savez('pt%d'%r,p=p,e=e,l=l,low=low)
