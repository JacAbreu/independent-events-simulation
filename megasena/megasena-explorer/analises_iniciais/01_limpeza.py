"""Etapa 1 - validação e limpeza do dataset oficial da Mega-Sena."""
import pandas as pd
import numpy as np

df = pd.read_excel("mega.xlsx")
bolas = [f"Bola{i}" for i in range(1, 7)]

def brl(s):
    if pd.isna(s):
        return np.nan
    return float(str(s).replace("R$", "").replace(".", "").replace(",", ".").strip())

money = ["Rateio 6 acertos", "Rateio 5 acertos", "Rateio 4 acertos",
         "Acumulado 6 acertos", "Arrecadação Total", "Estimativa prêmio",
         "Acumulado Sorteio Especial Mega da Virada"]
for c in money:
    df[c] = df[c].map(brl)
df["data"] = pd.to_datetime(df["Data do Sorteio"], format="%d/%m/%Y")

print("== Validação ==")
print("linhas:", len(df), "| concursos:", df.Concurso.min(), "a", df.Concurso.max())
print("concursos faltando:", sorted(set(range(1, df.Concurso.max() + 1)) - set(df.Concurso)))
print("concursos duplicados:", df.Concurso[df.Concurso.duplicated()].tolist())
B = df[bolas].to_numpy()
print("fora de 1-60:", int(((B < 1) | (B > 60)).sum()))
print("linhas com dezenas repetidas:", int((np.sort(B, 1)[:, 1:] == np.sort(B, 1)[:, :-1]).any(1).sum()))
print("bolas em ordem crescente na planilha?", bool((np.diff(B, axis=1) > 0).all()))
print("datas fora de ordem:", int((df.data.diff().dt.days < 0).sum()))
print("período:", df.data.min().date(), "a", df.data.max().date())
print("combinações repetidas:", int(pd.Series([tuple(sorted(r)) for r in B]).duplicated().sum()))
print("observações:", df["Observação"].dropna().unique()[:10])

# Mega da Virada: sorteios em 31/12 (ou 1/1 quando adiado) com prêmio que não acumula
md = df.data.dt.strftime("%m-%d").isin(["12-31", "01-01"]) & (df.data.dt.year >= 2008)
df["virada"] = md
print("Mega da Virada detectadas:", df.loc[md, ["Concurso", "Data do Sorteio"]].values.tolist())

# dia da semana
df["dia_semana"] = df.data.dt.day_name()
print(df.dia_semana.value_counts().to_string())

S = np.sort(B, 1)
for i in range(6):
    df[f"d{i+1}"] = S[:, i]
df.to_csv("megasena_limpo.csv", index=False)
print("salvo megasena_limpo.csv")
