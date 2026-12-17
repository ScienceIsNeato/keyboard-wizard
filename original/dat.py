from lab import *
f,g=[np.load('f%d.npz'%r) for r in [12,13]]
cut=len(f['p'])
for k in f.files:globals()[k]=np.concatenate([f[k],g[k]])
B-=B.mean(0)
seed=[11,22,34,cut+10,cut+15,cut+25,cut+33]
for _ in range(3):
 sim=cs(B,B[seed].mean(0,keepdims=True))[:,0]
 seed=np.where((sim>.45)&(e>-30))[0]
sel=(sim>.35)&(e>-31)
dur=H[:,15:19].mean(1)
if __name__=='__main__':
 print(para.split(),len(para),len(para.split()))
 for r in [12,13]:
  print(r)
  for i in range(0,180 if r==12 else 70,10):
   ii=np.where((np.arange(len(p))<cut if r==12 else np.arange(len(p))>=cut)&(p>=i*1000)&(p<(i+10)*1000)&((sim>.29)&(e>-32)|(e>-23)))[0]
   print(i,' '.join('%d%s%.2f/%d/%d/%d'%(j,'*' if sel[j] else '-',p[j]/1000,-e[j],sim[j]*100,-dur[j]) for j in ii))
