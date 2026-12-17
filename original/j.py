from g import *
low=s.sosfilt(s.butter(4,420,fs=48000,btype='lowpass',output='sos'),x)
l=env(low)
def table():
 for w,ii in enumerate(np.split(np.arange(len(p)),sp+1)):
  print('%2d'%w,' '.join('%3d%s%02d.%02d'%(i,'*' if min(e[t]+10,l[t+10:t+50].max())>-35 and l[t+10:t+50].max()>-34 else ' ', -round(e[t]),-round(l[t+10:t+50].max())) for i,t in zip(ii[:-1],p[ii[:-1]])))
if __name__=='__main__':table()
