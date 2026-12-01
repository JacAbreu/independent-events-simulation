package logit

import (
	"math"
	"math/rand/v2"
	"testing"
)

// Recupera coeficientes conhecidos em dados simulados.
func TestRecoversCoefficients(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	truth := []float64{-2.2, 0.8, -0.5}
	n := 200000
	x := make([][]float64, n)
	y := make([]bool, n)
	for i := range x {
		x[i] = []float64{r.NormFloat64(), r.NormFloat64()}
		y[i] = r.Float64() < Prob(truth, x[i])
	}
	beta := make([]float64, 3)
	if err := Fit(x, y, beta, 0, 50); err != nil {
		t.Fatal(err)
	}
	for j := range beta {
		if math.Abs(beta[j]-truth[j]) > 0.03 {
			t.Errorf("β[%d] = %.3f, esperado %.3f", j, beta[j], truth[j])
		}
	}
}
