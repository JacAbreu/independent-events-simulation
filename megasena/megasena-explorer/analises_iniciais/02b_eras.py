import numpy as np, pandas as pd
from scipy import stats
df = pd.read_csv("megasena_limpo.csv", parse_dates=["data"])
D = df[[f"d{i}" for i in range(1,7)]].to_numpy()
def teste(mask, nome):
    f = np.bincount(D[mask].ravel(), minlength=61)[1:]
    c, p = stats.chisquare(f)
    print(f"{nome:28s} n={mask.sum():5d} chi2={c:6.1f} p={p:.4f}  min={f.min()} max={f.max()} esp={mask.sum()*0.1:.1f}")
    return f
ano = df.data.dt.year
for a,b in [(1996,2000),(2001,2005),(2006,2010),(2011,2015),(2016,2020),(2021,2026)]:
    teste(((ano>=a)&(ano<=b)).to_numpy(), f"{a}-{b}")
teste((df.Concurso<=1545).to_numpy(),"1a metade")
teste((df.Concurso>1545).to_numpy(),"2a metade")
# contribuições ao chi2 total
f = np.bincount(D.ravel(), minlength=61)[1:]; e=len(D)*0.1
z=(f-e)/np.sqrt(e*0.9*60/59)
print("z mais extremos:", sorted([(round(z[i],2),i+1) for i in range(60)])[:3], sorted([(round(z[i],2),i+1) for i in range(60)])[-3:])
# dezena 10 e 26 por era
for n in (10,26,53,21):
    s = pd.Series((D==n).any(1)).groupby(((ano-1996)//5).to_numpy()).mean()
    print(n, (s*100).round(1).tolist())
# repetição de 5
rep=[len(set(D[i])&set(D[i-1])) for i in range(1,len(D))]
for i,r in enumerate(rep):
    if r>=4: print("repetiu",r,": concursos",df.Concurso[i],df.Concurso[i+1], D[i], D[i+1])
