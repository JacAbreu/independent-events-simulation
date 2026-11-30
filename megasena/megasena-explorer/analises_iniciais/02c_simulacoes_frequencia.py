import numpy as np, pandas as pd
from scipy import stats
df = pd.read_csv("megasena_limpo.csv", parse_dates=["data"])
D = df[[f"d{i}" for i in range(1,7)]].to_numpy(); N=len(D)
rng=np.random.default_rng(7)
def chi(f,n): e=n*0.1; return ((f-e)**2/e).sum()
def null(n, R=5000):
    out=np.empty(R)
    for r in range(R):
        s=np.argsort(rng.random((n,60)),axis=1)[:,:6]
        out[r]=chi(np.bincount(s.ravel(),minlength=60),n)
    return out
for nome,m in [("total",np.ones(N,bool)),("1a metade",df.Concurso.to_numpy()<=1545),("2a metade",df.Concurso.to_numpy()>1545)]:
    f=np.bincount(D[m].ravel(),minlength=61)[1:]; c=chi(f,m.sum()); nd=null(m.sum())
    print(f"{nome}: chi2={c:.1f}  p_simulado={(nd>=c).mean():.4f}  (nulo mediana {np.median(nd):.1f})")
# consistência entre metades: frequências de uma metade predizem a outra?
f1=np.bincount(D[:1545].ravel(),minlength=61)[1:]; f2=np.bincount(D[1545:].ravel(),minlength=61)[1:]
print("Spearman 1a x 2a metade:", stats.spearmanr(f1,f2))
# janelas de 500 concursos: correlação entre janelas consecutivas
w=500; F=[np.bincount(D[i:i+w].ravel(),minlength=61)[1:] for i in range(0,N-w+1,w)]
print("corr janelas consecutivas:", [round(stats.spearmanr(F[i],F[i+1])[0],2) for i in range(len(F)-1)])
# estratégia: apostar nas 6 mais frequentes até o concurso t, medir acertos em t+1..t+100
hits=[];hits_rand=[]
for t in range(500,N-1):
    f=np.bincount(D[:t].ravel(),minlength=61)[1:]
    top=set(np.argsort(-f)[:6]+1)
    hits.append(len(top&set(D[t])))
print("acertos médios por concurso apostando nas 6 'quentes' (desde concurso 501):", np.mean(hits), " esperado ao acaso: 0.6")
print("distribuição acertos:", np.bincount(hits,minlength=7)[:5])
hits=[]
for t in range(500,N-1):
    f=np.bincount(D[:t].ravel(),minlength=61)[1:]
    cold=set(np.argsort(f)[:6]+1); hits.append(len(cold&set(D[t])))
print("apostando nas 6 'frias':", np.mean(hits))
