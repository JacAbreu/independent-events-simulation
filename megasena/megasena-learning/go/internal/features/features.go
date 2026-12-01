// Pacote features calcula, para cada concurso t e cada dezena, atributos que
// usam só os concursos anteriores a t (sem olhar o futuro). São as crenças mais
// comuns dos apostadores, para o modelo testar.
package features

import (
	"math"
	"math/bits"
)

const (
	NBalls = 60
	// NF é o número de atributos por (concurso, dezena).
	NF = 7
	p0 = 0.1
)

// Names descreve cada coluna, na ordem.
var Names = [NF]string{
	"log1p_atraso",  // log(1 + concursos desde a última saída)
	"taxa_10",       // frequência nos últimos 10 concursos − 0,1
	"taxa_50",       // idem, 50
	"taxa_100",      // idem, 100
	"taxa_500",      // idem, 500
	"taxa_total",    // frequência em todo o histórico anterior − 0,1
	"saiu_anterior", // 1 se saiu no concurso t−1
}

var windows = [4]int{10, 50, 100, 500}

// Row são os atributos das 60 dezenas num concurso.
type Row [NBalls][NF]float64

// Build devolve len(h)+1 linhas: a linha t usa só h[0..t-1]; a última serve
// para prever o próximo concurso, ainda não sorteado.
func Build(h []uint64) []Row {
	n := len(h)
	cum := make([][NBalls]int32, n+1)
	for t, m := range h {
		cum[t+1] = cum[t]
		for x := m; x != 0; x &= x - 1 {
			cum[t+1][bits.TrailingZeros64(x)]++
		}
	}
	out := make([]Row, n+1)
	var last [NBalls]int
	for i := range last {
		last[i] = -1
	}
	for t := 0; t <= n; t++ {
		r := &out[t]
		for i := range NBalls {
			r[i][0] = math.Log1p(float64(t - last[i] - 1))
			for k, w := range windows {
				a := max(0, t-w)
				if t > a {
					r[i][1+k] = float64(cum[t][i]-cum[a][i])/float64(t-a) - p0
				}
			}
			if t > 0 {
				r[i][5] = float64(cum[t][i])/float64(t) - p0
				if h[t-1]>>uint(i)&1 == 1 {
					r[i][6] = 1
				}
			}
		}
		if t < n {
			for x := h[t]; x != 0; x &= x - 1 {
				last[bits.TrailingZeros64(x)] = t
			}
		}
	}
	return out
}
