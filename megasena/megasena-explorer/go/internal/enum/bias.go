package enum

import (
	"fmt"
	"math"
	"runtime"
	"sort"
	"sync"
	"sync/atomic"
)

// Cenário com viés (Plackett-Luce): cada extração escolhe uma dezena entre as
// restantes com probabilidade proporcional ao peso. A chance de sair o conjunto S
// é a soma sobre as 720 ordens; aqui ela sai por uma recorrência nos 64
// subconjuntos de S:
//
//	f(∅) = 1,  f(T) = Σ_{x ∈ T} f(T∖x) · w_x / (W − w(T∖x)),  P(S) = f(S)
//
// em que f(T) é a chance de as |T| primeiras extrações serem T, em qualquer ordem.

// FactorBin é a largura das faixas do histograma do fator (P / P_justo).
const FactorBin = 0.0005

// BiasRow: uma combinação (dezenas 1..60) e o seu fator.
type BiasRow struct {
	Numbers [6]int  `json:"numbers"`
	Factor  float64 `json:"factor"`
}

// BiasResult resume o fator de todas as combinações.
type BiasResult struct {
	// Hist[i] = nº de combinações com fator em [i·FactorBin, (i+1)·FactorBin).
	Hist      []int64   `json:"hist"`
	Bin       float64   `json:"bin"`
	SumP      float64   `json:"sum_p"` // Σ P(S) sobre todas: tem de dar 1
	Above1    int64     `json:"above_1"`
	Max       []BiasRow `json:"max"` // as `top` mais favorecidas, da maior para a menor
	Min       []BiasRow `json:"min"` // as `top` menos favorecidas, da menor para a maior
	ElapsedNs int64     `json:"-"`
}

// setProb calcula P(S) para as dezenas x (base 0) com pesos w (soma W).
func setProb(x *[6]int, w []float64, W float64) float64 {
	var ws [6]float64
	for i, v := range x {
		ws[i] = w[v]
	}
	var sum [64]float64 // w(T)
	for t := 1; t < 64; t++ {
		low := t & -t
		sum[t] = sum[t^low] + ws[lowBit[low]]
	}
	var f [64]float64
	f[0] = 1
	for t := 1; t < 64; t++ {
		acc := 0.0
		for r := t; r != 0; r &= r - 1 {
			b := r & -r
			prev := t ^ b
			acc += f[prev] * ws[lowBit[b]] / (W - sum[prev])
		}
		f[t] = acc
	}
	return f[63]
}

var lowBit = func() (m [64]int) {
	for i := 0; i < 6; i++ {
		m[1<<i] = i
	}
	return
}()

// Bias percorre todas as combinações com os pesos dados (60 valores > 0).
func Bias(weights []float64, workers, top int) (*BiasResult, error) {
	if len(weights) != N {
		return nil, fmt.Errorf("são precisos 60 pesos, vieram %d", len(weights))
	}
	W := 0.0
	for i, v := range weights {
		if !(v > 0) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("peso %d inválido: %v", i+1, v)
		}
		W += v
	}
	if workers <= 0 {
		workers = runtime.NumCPU()
	}
	if top <= 0 {
		top = 30
	}
	nbins := int(8/FactorBin) + 1 // fatores acima de 8 vão para a última faixa
	type pair struct{ a, b int }
	var tasks []pair
	for a := 0; a < N; a++ {
		for b := a + 1; b+4 < N; b++ {
			tasks = append(tasks, pair{a, b})
		}
	}
	var next atomic.Int64
	var mu sync.Mutex
	res := &BiasResult{Hist: make([]int64, nbins), Bin: FactorBin}
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			hist := make([]int64, nbins)
			var sumP float64
			var above int64
			var hi, lo []BiasRow
			var x [6]int
			for {
				t := int(next.Add(1) - 1)
				if t >= len(tasks) {
					break
				}
				x[0], x[1] = tasks[t].a, tasks[t].b
				block := 0.0 // soma por bloco, para não perder precisão
				for x[2] = x[1] + 1; x[2] < N; x[2]++ {
					for x[3] = x[2] + 1; x[3] < N; x[3]++ {
						for x[4] = x[3] + 1; x[4] < N; x[4]++ {
							for x[5] = x[4] + 1; x[5] < N; x[5]++ {
								p := setProb(&x, weights, W)
								block += p
								fac := p * Total
								i := int(fac / FactorBin)
								if i >= nbins {
									i = nbins - 1
								}
								hist[i]++
								if fac > 1 {
									above++
								}
								if len(hi) < top || fac > hi[len(hi)-1].Factor {
									hi = insert(hi, row(x, fac), top, func(a, b float64) bool { return a > b })
								}
								if len(lo) < top || fac < lo[len(lo)-1].Factor {
									lo = insert(lo, row(x, fac), top, func(a, b float64) bool { return a < b })
								}
							}
						}
					}
				}
				sumP += block
			}
			mu.Lock()
			for i, v := range hist {
				res.Hist[i] += v
			}
			res.SumP += sumP
			res.Above1 += above
			res.Max = append(res.Max, hi...)
			res.Min = append(res.Min, lo...)
			mu.Unlock()
		}()
	}
	wg.Wait()
	// Empates no fator: desempate pela ordem lexicográfica, para a saída não depender dos workers.
	order := func(rows []BiasRow, desc bool) []BiasRow {
		sort.Slice(rows, func(i, j int) bool {
			if rows[i].Factor != rows[j].Factor {
				return (rows[i].Factor > rows[j].Factor) == desc
			}
			return rankOf(rows[i].Numbers) < rankOf(rows[j].Numbers)
		})
		if len(rows) > top {
			rows = rows[:top]
		}
		return rows
	}
	res.Max = order(res.Max, true)
	res.Min = order(res.Min, false)
	return res, nil
}

func row(x [6]int, fac float64) BiasRow {
	var r BiasRow
	for i, v := range x {
		r.Numbers[i] = v + 1
	}
	r.Factor = fac
	return r
}

func rankOf(n [6]int) int {
	x := make([]int, 6)
	for i, v := range n {
		x[i] = v - 1
	}
	return Rank(x)
}

// insert põe r na lista ordenada por better, mantendo no máximo top itens.
func insert(rows []BiasRow, r BiasRow, top int, better func(a, b float64) bool) []BiasRow {
	i := sort.Search(len(rows), func(i int) bool { return better(r.Factor, rows[i].Factor) })
	rows = append(rows, BiasRow{})
	copy(rows[i+1:], rows[i:])
	rows[i] = r
	if len(rows) > top {
		rows = rows[:top]
	}
	return rows
}
