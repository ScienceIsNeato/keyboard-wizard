from k import *
import matplotlib.pyplot as plt
fig,axs=plt.subplots(5,1,figsize=(19,8))
for ax,u in zip(axs,[27400,30400,33400,36400,38000]):
 t=np.arange(u,u+3000)
 ax.plot(t,low[t*48],lw=1)
 ax.plot(t,(e[t]+53).clip(0)/350,lw=1,color='r')
 for i in np.where((p>u)&(p<u+3000))[0]:ax.text(p[i],.105,str(i),ha='center',fontsize=9,color='r' if i in sp else 'k')
 ax.set(xlim=(u,u+3000),ylim=(-.09,.13),yticks=[],xticks=[])
plt.tight_layout()
plt.savefig('v2.png')
