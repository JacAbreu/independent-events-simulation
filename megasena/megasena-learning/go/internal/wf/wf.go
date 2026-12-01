// Pacote wf faz a validação walk-forward de modelos de contagem contra o nulo
// de 10%, por histórico. É a mesma conta de megasena.forecast.walk_forward
// (explorer), testada contra ela no Python.
package wf

import (
	"fmt"
	"math"
	"math/bits"
)

const (
	nBalls = 60
	p0     = 0.1
)

// Spec descreve um modelo e o seu esquema de walk-forward.
type Spec struct {
	Name string `json:"name"`
	// Type: "null" (10% sempre) ou "bayes" (média a posteriori beta-binomial
	// com hiperparâmetro estimado por momentos, como megasena.bayes.fit_counts).
	Type      string `json:"type"`
	Train     int    `json:"train"`
	Test      int    `json:"test"`
	Step      int    `json:"step"`
	Expanding bool   `json:"expanding"`
}

// Validate confere a especificação.
func (s *Spec) Validate() error {
	if s.Name == "" {
		return fmt.Errorf("modelo sem name")
	}
	if s.Type != "null" && s.Type != "bayes" {
		return fmt.Errorf("modelo %s: type %q, use null ou bayes", s.Name, s.Type)
	}
	if s.Train < 1 || s.Test < 1 || s.Step < 1 {
		return fmt.Errorf("modelo %s: train, test e step precisam ser ≥ 1", s.Name)
	}
	return nil
}

// Score é o resultado de um modelo num histórico, por célula (concurso × dezena).
type Score struct {
	DeltaLogLoss float64 `json:"delta_log_loss"` // LL_nulo − LL_modelo (positivo = modelo melhor)
	DeltaBrier   float64 `json:"delta_brier"`
	Cells        int     `json:"cells"`
}

// bayesMean reproduz bayes.fit_counts(counts, n).posterior_mean().
func bayesMean(counts *[nBalls]int32, n int, out *[nBalls]float64) {
	var ss float64
	for i := range nBalls {
		d := float64(counts[i])/float64(n) - p0
		ss += d * d
	}
	tau2 := math.Max(0, ss/nBalls-0.09/float64(n))
	if tau2 == 0 {
		for i := range out {
			out[i] = p0
		}
		return
	}
	kappa := math.Max(0.09/tau2-1, 0)
	for i := range nBalls {
		out[i] = (float64(counts[i]) + p0*kappa) / (float64(n) + kappa)
	}
}

// Run avalia um modelo num histórico de bitmasks.
func Run(s *Spec, h []uint64) Score {
	n := len(h)
	// contagens acumuladas: cum[t][i] = saídas da dezena i nos concursos 0..t-1
	cum := make([][nBalls]int32, n+1)
	for t, m := range h {
		cum[t+1] = cum[t]
		for x := m; x != 0; x &= x - 1 {
			cum[t+1][bits.TrailingZeros64(x)]++
		}
	}
	llNull1, llNull0 := -math.Log(p0), -math.Log(1-p0)
	var dLL, dBr float64
	cells := 0
	var p [nBalls]float64
	var counts [nBalls]int32
	for st := 0; st < n-s.Train; st += s.Step {
		a := st
		if s.Expanding {
			a = 0
		}
		b := st + s.Train
		c := min(b+s.Test, n)
		if s.Type == "null" {
			for i := range p {
				p[i] = p0
			}
		} else {
			for i := range nBalls {
				counts[i] = cum[b][i] - cum[a][i]
			}
			bayesMean(&counts, b-a, &p)
		}
		var l1, l0, b1, b0 [nBalls]float64 // perdas se a dezena sai (1) ou não (0)
		for i := range nBalls {
			l1[i] = llNull1 + math.Log(p[i])
			l0[i] = llNull0 + math.Log(1-p[i])
			b1[i] = (p0-1)*(p0-1) - (p[i]-1)*(p[i]-1)
			b0[i] = p0*p0 - p[i]*p[i]
		}
		for t := b; t < c; t++ {
			m := h[t]
			for i := range nBalls {
				if m>>uint(i)&1 == 1 {
					dLL += l1[i]
					dBr += b1[i]
				} else {
					dLL += l0[i]
					dBr += b0[i]
				}
			}
			cells += nBalls
		}
	}
	if cells == 0 {
		return Score{}
	}
	return Score{dLL / float64(cells), dBr / float64(cells), cells}
}

// Predict devolve as 60 probabilidades do próximo concurso dado o histórico
// inteiro h, com o mesmo modelo de Run: janela expansível = todo o histórico;
// móvel = os últimos Train concursos.
func Predict(s *Spec, h []uint64) [nBalls]float64 {
	var p [nBalls]float64
	if s.Type == "null" || len(h) == 0 {
		for i := range p {
			p[i] = p0
		}
		return p
	}
	a := 0
	if !s.Expanding && len(h) > s.Train {
		a = len(h) - s.Train
	}
	var counts [nBalls]int32
	for _, m := range h[a:] {
		for x := m; x != 0; x &= x - 1 {
			counts[bits.TrailingZeros64(x)]++
		}
	}
	bayesMean(&counts, len(h)-a, &p)
	return p
}
