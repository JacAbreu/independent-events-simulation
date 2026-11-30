import numpy as np, pandas as pd
from scipy import stats
df = pd.read_csv("megasena_limpo.csv", parse_dates=["data"])
D = df[[f"d{i}" for i in range(1,7)]].to_numpy(); N=len(D)
chi=lambda f,n: (((f-n*0.1)**2)/(n*0.1)).sum()
print("chi2 em janelas de 400 (mediana nula ~53.5, p95 ~ 75):")
for i in range(0,N,400):
    s=D[i:i+400]; f=np.bincount(s.ravel(),minlength=61)[1:]
    print(f"  {df.Concurso[i]}-{df.Concurso[min(i+399,N-1)]} ({df.data[i].year}-{df.data[min(i+399,N-1)].year}): {chi(f,len(s)):.1f}")
q3=D[1545:2318]; q4=D[2318:]
f3=np.bincount(q3.ravel(),minlength=61)[1:]; f4=np.bincount(q4.ravel(),minlength=61)[1:]
print("Spearman 3o x 4o quarto:", stats.spearmanr(f3,f4))
print("quarto 3 chi2", chi(f3,len(q3)), "quarto 4 chi2", chi(f4,len(q4)))
for n in (10,26,53,21,55,5):
    print(n, "q3 %.1f%%  q4 %.1f%%"%(f3[n-1]/len(q3)*100, f4[n-1]/len(q4)*100))
print(df.data[1545].date(), df.data[2318].date())
