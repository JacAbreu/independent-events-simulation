package features

import (
	"math"
	"testing"
)

func mask(b ...int) uint64 {
	var m uint64
	for _, x := range b {
		m |= 1 << uint(x-1)
	}
	return m
}

// Atributos conferidos à mão num histórico de 3 concursos.
func TestBuildByHand(t *testing.T) {
	h := []uint64{mask(1, 2, 3, 4, 5, 6), mask(1, 7, 8, 9, 10, 11), mask(2, 3, 12, 13, 14, 15)}
	f := Build(h)
	if len(f) != 4 {
		t.Fatalf("linhas %d", len(f))
	}
	// t=0: nada visto; atraso = 0 concursos → log1p(0)... por convenção t−last−1 = 0
	if f[0][0][0] != 0 || f[0][0][6] != 0 {
		t.Fatalf("t=0: %v", f[0][0])
	}
	// t=3 (previsão): dezena 1 saiu nos concursos 0 e 1 → atraso 1, taxa_total 2/3
	d1 := f[3][0]
	if math.Abs(d1[0]-math.Log1p(1)) > 1e-12 || math.Abs(d1[5]-(2.0/3-0.1)) > 1e-12 || d1[6] != 0 {
		t.Fatalf("dezena 1: %v", d1)
	}
	// dezena 2 saiu no concurso 2 (o anterior): atraso 0, saiu_anterior 1
	if f[3][1][0] != 0 || f[3][1][6] != 1 {
		t.Fatalf("dezena 2: %v", f[3][1])
	}
	// dezena 60 nunca saiu: atraso 3
	if math.Abs(f[3][59][0]-math.Log1p(3)) > 1e-12 || math.Abs(f[3][59][1]+0.1) > 1e-12 {
		t.Fatalf("dezena 60: %v", f[3][59])
	}
}
