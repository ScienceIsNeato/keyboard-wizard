from f import *
sp=np.array([5,17,25,29,31,41,49,56,64,78,80,87,91,105,109,128,136,142,154,161,173,185,193,202,211,216,229,241,249,263,273,282,286,296,304,308,318])
def printall():
 for w,ii in enumerate(np.split(np.arange(len(p)),sp+1)):
  if len(ii):print('%2d'%w,' '.join('%s%d(%d,%d)'%('*' if e[p[i]]>-38 else '',i,-e[p[i]],p[i]-p[i-1]) for i in ii))
if __name__=='__main__':printall()
