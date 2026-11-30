# Benchmark: Go × NumPy

Gerado por `python -m megasena.etapa4`. Tarefa: sortear 6 de 60 e contar os acertos de uma aposta simples.

| Implementação | Sorteios | Tempo (s) | Milhões de sorteios/s | Relação ao NumPy |
|---|---|---|---|---|
| NumPy (vetorizado, 1 processo) | 4.000.000 | 2,02 | 1,98 | 1,0× |
| Go, 1 worker | 400.000.000 | 17,42 | 22,96 | 11,6× |
| Go, 8 workers | 400.000.000 | 5,11 | 78,22 | 39,6× |

Máquina:

- CPUs lógicas: 8
- Plataforma: Linux-7.0.0-38-generic-x86_64-with-glibc2.39
- Processador: x86_64
- Python 3.12.3, NumPy 2.4.1
- go version go1.27.4 linux/amd64

Os tempos variam entre execuções e máquinas; a ordem de grandeza é o que importa. O NumPy sorteia por `argpartition` de uniformes (60 números por sorteio); o Go, por rejeição sobre bitmask (≈ 6,3 números por sorteio).
