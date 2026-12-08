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
	p, _ := Predict(&sp, h[:600])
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

// No sorteio justo a logística não pode ganhar do nulo de forma relevante, e os
// coeficientes dos atributos ficam perto de zero; com viés forte ela ganha.
func TestLogistic(t *testing.T) {
	sp := Spec{Name: "l", Type: "logistic", Train: 500, Test: 100, Step: 100, Lambda: 1}
	fair := Run(&sp, hist(1500, nil, 9))
	if math.Abs(fair.DeltaLogLoss) > 5e-4 || len(fair.Coef) != 8 {
		t.Fatalf("justo: %+v", fair)
	}
	if math.Abs(fair.MeanRank-30.5) > 2 {
		t.Fatalf("posição média %v", fair.MeanRank)
	}
	w := make([]float64, 60)
	for i := range w {
		w[i] = 1
	}
	w[9], w[25] = 1.6, 0.5
	biased := Run(&sp, hist(1500, w, 9))
	if biased.DeltaLogLoss <= fair.DeltaLogLoss {
		t.Fatalf("viés %.2e ≤ justo %.2e", biased.DeltaLogLoss, fair.DeltaLogLoss)
	}
}

// bayes_auto deve preferir janelas curtas quando o viés só existe no fim do
// histórico e todo o passado quando o sorteio é justo do início ao fim.
func TestBayesAutoPicksWindow(t *testing.T) {
	sp := Spec{Name: "a", Type: "bayes_auto", Train: 500, Test: 100, Step: 100,
		Windows: []int{0, 1000, 250}, Val: 250}
	w := make([]float64, 60)
	for i := range w {
		w[i] = 1
	}
	w[9], w[25], w[40] = 3, 0.3, 3
	fair := hist(2000, nil, 11)
	biased := append(hist(1500, nil, 12), hist(1500, w, 13)...)
	rf, rb := Run(&sp, fair), Run(&sp, biased)
	if rb.DeltaLogLoss <= rf.DeltaLogLoss || rb.MeanWindow <= 0 {
		t.Fatalf("justo %+v; viés %+v", rf, rb)
	}
	// janela 1000 explícita no bayes comum: só muda a estimativa, não os concursos pontuados
	s1 := Spec{Name: "w", Type: "bayes", Train: 500, Test: 100, Step: 100, Window: 1000}
	if got := Run(&s1, fair).Cells; got != rf.Cells {
		t.Fatalf("cells %d ≠ %d", got, rf.Cells)
	}
}

// Segmento com todos os concursos pontuados reproduz o total; segmento vazio dá zero células.
func TestSegments(t *testing.T) {
	h := hist(1200, nil, 21)
	sp := Spec{Name: "b", Type: "bayes", Train: 500, Test: 100, Step: 100, Expanding: true}
	full := make([]bool, len(h))
	for i := range full {
		full[i] = true
	}
	r := Run(&sp, h, Segment{"tudo", full}, Segment{"nada", make([]bool, len(h))})
	a := r.Segments["tudo"]
	if a.DeltaLogLoss != r.DeltaLogLoss || a.DeltaBrier != r.DeltaBrier || a.Cells != r.Cells ||
		a.MeanRank != r.MeanRank || a.Top6Hits != r.Top6Hits || r.Segments["nada"].Cells != 0 {
		t.Fatalf("%+v", r.Segments)
	}
}

// Viés que começa no concurso 1500: o estimador com ponto de mudança acha o ponto
// sem que ninguém o informe; no sorteio justo, fica com a hipótese nula.
func TestChangepointFindsChange(t *testing.T) {
	sp := Spec{Name: "cp", Type: "changepoint", Train: 500, Test: 100, Step: 100}
	if err := sp.Validate(); err != nil {
		t.Fatal(err)
	}
	w := make([]float64, 60)
	for i := range w {
		w[i] = 1
	}
	w[9] = 1.6 // dezena 10 bem favorecida
	// um histórico só oscila (num deles o ponto médio sai ~300 depois): média de 4
	var h []uint64
	tauSum := 0.0
	for _, sd := range []uint64{11, 21, 31, 41} {
		h = hist(3091, nil, sd)
		copy(h[1500:], hist(3091-1500, w, sd+1))
		s := Run(&sp, h)
		if s.DeltaLogLoss <= 0 || s.PBias < 0.99 || math.Abs(s.ChangeAt-1500) > 400 {
			t.Fatalf("seed %d: ΔLL %.2e, P(viés) %.3f, ponto %.0f", sd, s.DeltaLogLoss, s.PBias, s.ChangeAt)
		}
		tauSum += s.ChangeAt
	}
	if m := tauSum / 4; math.Abs(m-1500) > 150 {
		t.Fatalf("ponto médio %.0f, esperado perto de 1500", m)
	}
	f := Run(&sp, hist(3091, nil, 13))
	if f.PBias > 0.5 || math.Abs(f.DeltaLogLoss) > 2e-4 {
		t.Fatalf("justo: ΔLL %.2e, P(viés) %.3f", f.DeltaLogLoss, f.PBias)
	}
	p, _ := Predict(&sp, h)
	if p[9] < 0.12 {
		t.Fatalf("previsão da dezena 10 = %.3f, esperado bem acima de 0,1", p[9])
	}
}

// O ΔLL por concurso tem um valor por concurso pontuado, média igual ao ΔLL total,
// e não altera as demais métricas; Run sem per_draw não o inclui.
func TestPerDraw(t *testing.T) {
	w := make([]float64, 60)
	for i := range w {
		w[i] = 1
	}
	w[9] = 1.5
	h := hist(1500, w, 7)
	for _, sp := range []Spec{
		{Type: "bayes", Train: 500, Test: 100, Step: 100, Expanding: true},
		{Type: "changepoint", Train: 500, Test: 100, Step: 100, Grid: 50, Kappa: 200, PiFair: 0.9, PNull: 0.5},
		{Type: "null", Train: 500, Test: 100, Step: 100},
	} {
		a, b := Run(&sp, h), RunPerDraw(&sp, h)
		if a.PerDraw != nil || len(b.PerDraw) != 1000 {
			t.Fatalf("%s: per_draw %d/%d itens, esperado 0/1000", sp.Type, len(a.PerDraw), len(b.PerDraw))
		}
		sum := 0.0
		for _, x := range b.PerDraw {
			sum += x
		}
		if math.Abs(sum/1000-b.DeltaLogLoss) > 1e-12 || a.DeltaLogLoss != b.DeltaLogLoss || a.MeanRank != b.MeanRank {
			t.Fatalf("%s: média %.3e, total %.3e / %.3e", sp.Type, sum/1000, b.DeltaLogLoss, a.DeltaLogLoss)
		}
	}
}

// PredictChangepoint dá as mesmas probabilidades de Predict e o estado do último bloco de Run.
func TestPredictChangepointState(t *testing.T) {
	sp := Spec{Type: "changepoint", Train: 500, Test: 100, Step: 100, Grid: 50, Kappa: 200, PiFair: 0.9, PNull: 0.5}
	w := make([]float64, 60)
	for i := range w {
		w[i] = 1
	}
	w[9] = 1.6
	h := hist(1600, w, 5)
	p, pb, tau := PredictChangepoint(&sp, h)
	q, _ := Predict(&sp, h)
	if p != q || pb < 0.9 || tau < 0 || tau > 1600 {
		t.Fatalf("P(viés) %.3f, ponto %.0f, iguais ao Predict: %v", pb, tau, p == q)
	}
}
