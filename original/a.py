import numpy as np
import scipy.signal as s
from scipy.ndimage import gaussian_filter1d as gf
x=np.fromfile('raw','<f4').astype('d')
y=s.sosfilt(s.butter(3,1800,fs=48000,btype='highpass',output='sos'),x)
def env(z):
 return 10*np.log10(gf((z[:len(z)//48*48].reshape(-1,48)**2).mean(axis=1),1)+1e-10)
e=env(y)
v=env(x)
p=s.find_peaks(e,distance=27,prominence=8,height=-51)[0]
p=p[(p>2100)&(p<39600)]
if __name__=='__main__':
 print(len(p),np.percentile(e,[10,30,50,75,90,95,99,99.9]))
 for i in list(range(2200,4900,100))+list(range(27300,28800,100)):
  print(i,''.join(' .-+xX#@'[np.clip(round((k+64)/5),0,7)] for k in e[i:i+100:2]),' '.join('%d:%d'%(j-i,e[j]) for j in p[(p>=i)&(p<i+100)]))
