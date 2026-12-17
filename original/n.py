from k import *
M=np.mean([np.load('m%d.npy'%i) for i in range(3)],axis=0)
def top(S,i,n=4):
 return ' '.join('%3d/%02d'%(j,100*S[i,j]) for j in S[i].argsort()[:-1-n:-1])
if __name__=='__main__':
 for i in [*range(58),79,97,167,180,213,214,243,245,275,277,284,285,288,290,292,294,295,296]:
  print('%3d %5d'%(i,p[i]),' '.join(map(str,(-A[i]).round().astype(int))),top(M,i,6))
