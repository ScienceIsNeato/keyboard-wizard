from sg import *
def brief(a,b):
 for j in range(a,b): print('%d %d %d %d %d %d %d'%(j,p[j],p[j]-p[j-1],-e[j],-L[j],100*sim[j],-dur[j]))
if __name__=='__main__':
 print(marks)
 for a,b in [(942,970),(1166,1190),(1268,1283),(1380,1432),(1894,1947)]:brief(a,b)
 print('other',[(i,p[i],int(sim[i]*100),round(e[i]),round(dur[i])) for i in range(len(p)) if i not in marks and (sim[i]>.27 or dur[i]>-40.5) and dur[i]>-43.5])
