package enum

import (
	"fmt"
	"runtime"
	"sort"
	"sync"
	"sync/atomic"
)

// P(o sorteio acertar exatamente h das dezenas apostadas) no modelo ponderado
// (Plackett-Luce), por soma exata sobre os conjuntos que acertam h:
//
//	P(h) = Σ_{S : |S ∩ aposta| = h} P(S),   P(S) por setProb (DP nos 64 subconjuntos)
//
// São C(k,h)·C(60−k,6−h) conjuntos por vetor de pesos. Equivale a
// weighted.p_hits do Python, que soma as 720 ordens de cada conjunto.

// HitsSets devolve os conjuntos (dezenas base 0) que acertam exatamente h da aposta.
// Em bytes (6 por conjunto): uma aposta de 20 dezenas tem 3,8 milhões de conjuntos de quadra.
func HitsSets(bet []int, h int) [][6]uint8 {
	in := make([]bool, N)
	for _, b := range bet {
		in[b] = true
	}
	var inside, outside []int
	for i := 0; i < N; i++ {
		if in[i] {
			inside = append(inside, i)
		} else {
			outside = append(outside, i)
		}
	}
	var out [][6]uint8
	var a, b []int
	var pickB func(start int)
	pickB = func(start int) {
		if len(b) == 6-h {
			var s [6]int
			copy(s[:], a)
			copy(s[h:], b)
			sort.Ints(s[:])
			var c [6]uint8
			for i, v := range s {
				c[i] = uint8(v)
			}
			out = append(out, c)
			return
		}
		for i := start; i <= len(outside)-(6-h-len(b)); i++ {
			b = append(b, outside[i])
			pickB(i + 1)
			b = b[:len(b)-1]
		}
	}
	var pickA func(start int)
	pickA = func(start int) {
		if len(a) == h {
			pickB(0)
			return
		}
		for i := start; i <= len(inside)-(h-len(a)); i++ {
			a = append(a, inside[i])
			pickA(i + 1)
			a = a[:len(a)-1]
		}
	}
	if h >= 0 && h <= 6 && h <= len(inside) && 6-h <= len(outside) {
		pickA(0)
	}
	return out
}

// Hits calcula P[i][j] = P(acertar exatamente hits[j]) com os pesos weights[i].
// bet em dezenas 1..60 (6 a 20, distintas); cada vetor de pesos tem 60 valores > 0.
func Hits(bet []int, weights [][]float64, hits []int, workers int) ([][]float64, []int, error) {
	if len(bet) < 6 || len(bet) > 20 {
		return nil, nil, fmt.Errorf("a aposta deve ter de 6 a 20 dezenas, veio %d", len(bet))
	}
	seen := make(map[int]bool)
	b0 := make([]int, len(bet))
	for i, x := range bet {
		if x < 1 || x > N || seen[x] {
			return nil, nil, fmt.Errorf("dezena inválida ou repetida: %d", x)
		}
		seen[x] = true
		b0[i] = x - 1
	}
	W := make([]float64, len(weights))
	for i, w := range weights {
		if len(w) != N {
			return nil, nil, fmt.Errorf("vetor de pesos %d: são precisos 60, vieram %d", i, len(w))
		}
		for _, v := range w {
			if !(v > 0) {
				return nil, nil, fmt.Errorf("vetor de pesos %d: todos têm de ser > 0", i)
			}
			W[i] += v
		}
	}
	sets := make([][][6]uint8, len(hits))
	counts := make([]int, len(hits))
	for j, h := range hits {
		if h < 0 || h > 6 {
			return nil, nil, fmt.Errorf("acertos fora de 0..6: %d", h)
		}
		sets[j] = HitsSets(b0, h)
		counts[j] = len(sets[j])
	}
	out := make([][]float64, len(weights))
	for i := range out {
		out[i] = make([]float64, len(hits))
	}
	if workers <= 0 {
		workers = runtime.NumCPU()
	}
	// Uma tarefa = (vetor de pesos, faixa): cada uma soma na sua própria célula,
	// sempre na mesma ordem, então o resultado não depende do nº de workers.
	var next atomic.Int64
	ntask := int64(len(weights) * len(hits))
	var wg sync.WaitGroup
	for g := 0; g < workers; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				t := next.Add(1) - 1
				if t >= ntask {
					return
				}
				i, j := int(t)/len(hits), int(t)%len(hits)
				acc := 0.0
				var x [6]int
				for _, c := range sets[j] {
					for q, v := range c {
						x[q] = int(v)
					}
					acc += setProb(&x, weights[i], W[i])
				}
				out[i][j] = acc
			}
		}()
	}
	wg.Wait()
	return out, counts, nil
}
