# Benchmark: Go × NumPy

Gerado por `python -m megasena.etapa4`. Tarefa: sortear 6 de 60 e contar os acertos de uma aposta simples.

| Implementação | Sorteios | Tempo (s) | Milhões de sorteios/s | Relação ao NumPy |
|---|---|---|---|---|
| NumPy (vetorizado, 1 processo) | 4.000.000 | 2,34 | 1,71 | 1,0× |
| Go, 1 worker | 400.000.000 | 15,63 | 25,60 | 15,0× |
| Go, 8 workers | 400.000.000 | 5,02 | 79,71 | 46,6× |

Máquina:

- CPUs lógicas: 8
- Plataforma: Linux-7.0.0-38-generic-x86_64-with-glibc2.39
- Processador: x86_64
- Python 3.12.3, NumPy 2.4.1
- go version go1.27.4 linux/amd64

Os tempos variam entre execuções e máquinas; a ordem de grandeza é o que importa. O NumPy sorteia por `argpartition` de uniformes (60 números por sorteio); o Go, por rejeição sobre bitmask (≈ 6,3 números por sorteio).
