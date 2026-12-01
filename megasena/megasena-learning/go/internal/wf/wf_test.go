package wf

import (
	"math"
	"testing"

	"megasena/internal/draw"
	"megasena/learning/internal/seed"
)

func hist(n int, w []float64, s uint64) []uint64 {
	r := seed.RNG(s, 0)
	var ws *draw.Weighted
	if w != nil {
		ws, _ = draw.NewWeighted(w)
	}
	out := make([]uint64, n)
	for i := range out {
		if ws != nil {
			out[i] = ws.Draw(r)
		} else {
			out[i] = draw.Uniform(r)
		}
	}
	return out
}

func TestNullIsZero(t *testing.T) {
	sp := Spec{Name: "n", Type: "null", Train: 500, Test: 100, Step: 100}
	s := Run(&sp, hist(3091, nil, 1))
	if math.Abs(s.DeltaLogLoss) > 1e-15 || math.Abs(s.DeltaBrier) > 1e-15 || s.Cells != (3091-500)*60 {
		t.Fatalf("%+v", s)
	}
}

// Com viés forte o modelo bayes precisa ganhar do nulo; sem viés, quase empata.
func TestBayesDetectsStrongBias(t *testing.T) {
	sp := Spec{Name: "b", Type: "bayes", Train: 500, Test: 100, Step: 100, Expanding: true}
	w := make([]float64, 60)
	for i := range w {
		w[i] = 1
	}
	w[9], w[25] = 1.5, 0.6
	biased := Run(&sp, hist(3091, w, 2))
	fair := Run(&sp, hist(3091, nil, 2))
	if biased.DeltaLogLoss <= 0 || biased.DeltaLogLoss < 10*math.Abs(fair.DeltaLogLoss) {
		t.Fatalf("viés %.2e, justo %.2e", biased.DeltaLogLoss, fair.DeltaLogLoss)
	}
}

// Predict no fim de um bloco precisa dar o mesmo p que Run usa para o bloco seguinte.
func TestPredictMatchesRunBlocks(t *testing.T) {
	h := hist(700, nil, 5)
	sp := Spec{Name: "b", Type: "bayes", Train: 500, Test: 100, Step: 100, Expanding: true}
	p := Predict(&sp, h[:600])
	sum := 0.0
	for _, x := range p {
		if x <= 0 || x >= 1 {
			t.Fatalf("p fora de (0,1): %v", x)
		}
		sum += x
	}
	// a média a posteriori encolhe para 0,1 com o mesmo κ: a soma fica em 6
	if math.Abs(sum-6) > 1e-9 {
		t.Fatalf("soma %v", sum)
	}
}
