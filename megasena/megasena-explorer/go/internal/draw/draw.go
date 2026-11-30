// Pacote draw sorteia 6 dezenas entre 60 e representa conjuntos de dezenas
// como bitmask de 64 bits (bit i = dezena i+1).
package draw

import (
	"errors"
	"fmt"
	"math"
	"math/bits"
	"math/rand/v2"
)

const (
	NBalls = 60
	NDrawn = 6
)

// Uniform sorteia 6 dezenas distintas, uniformemente, por rejeição sobre a
// bitmask (≈ 6,26 números aleatórios por sorteio). Uint32N é sem viés.
func Uniform(r *rand.Rand) uint64 {
	return Subset(r, NDrawn)
}

// Subset sorteia k dezenas distintas uniformemente (k ≤ 60).
func Subset(r *rand.Rand, k int) uint64 {
	var m uint64
	for n := 0; n < k; {
		b := uint64(1) << r.Uint32N(NBalls)
		if m&b == 0 {
			m |= b
			n++
		}
	}
	return m
}

// Weighted sorteia 6 dezenas sem reposição, cada extração proporcional ao peso
// entre as restantes (modelo de Plackett-Luce). É a mesma distribuição do
// truque de Gumbel-top-k usado no Python, então pesos calibrados lá valem aqui.
type Weighted struct {
	w     [NBalls]float64
	total float64
}

// NewWeighted valida 60 pesos positivos e finitos.
func NewWeighted(w []float64) (*Weighted, error) {
	if len(w) != NBalls {
		return nil, fmt.Errorf("weights: esperava %d pesos, recebi %d", NBalls, len(w))
	}
	s := &Weighted{}
	for i, x := range w {
		if !(x > 0) || math.IsInf(x, 0) {
			return nil, fmt.Errorf("weights[%d] = %v: precisa ser positivo e finito", i, x)
		}
		s.w[i] = x
		s.total += x
	}
	return s, nil
}

// Draw faz um sorteio ponderado.
func (s *Weighted) Draw(r *rand.Rand) uint64 {
	var m uint64
	rem := s.total
	for k := 0; k < NDrawn; k++ {
		u := r.Float64() * rem
		pick := -1
		for i := 0; i < NBalls; i++ {
			if m>>uint(i)&1 == 1 {
				continue
			}
			pick = i
			u -= s.w[i]
			if u < 0 {
				break
			}
		}
		// se o arredondamento esgotar a soma, pick é a última dezena livre
		m |= 1 << uint(pick)
		rem -= s.w[pick]
	}
	return m
}

// Mask converte dezenas 1..60 em bitmask, rejeitando repetidas ou fora da faixa.
func Mask(balls []int) (uint64, error) {
	var m uint64
	for _, b := range balls {
		if b < 1 || b > NBalls {
			return 0, fmt.Errorf("dezena %d fora de 1..60", b)
		}
		bit := uint64(1) << uint(b-1)
		if m&bit != 0 {
			return 0, fmt.Errorf("dezena %d repetida", b)
		}
		m |= bit
	}
	if m == 0 {
		return 0, errors.New("aposta vazia")
	}
	return m, nil
}

// Hits conta as dezenas em comum.
func Hits(a, b uint64) int { return bits.OnesCount64(a & b) }

// Balls converte a bitmask de volta em dezenas 1..60, em ordem crescente.
func Balls(m uint64) []int {
	out := make([]int, 0, bits.OnesCount64(m))
	for m != 0 {
		i := bits.TrailingZeros64(m)
		out = append(out, i+1)
		m &= m - 1
	}
	return out
}
