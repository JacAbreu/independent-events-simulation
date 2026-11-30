package draw

import (
	"math"
	"math/bits"
	"math/rand/v2"
	"testing"
)

func TestUniformSixDistinctInRange(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for i := 0; i < 100_000; i++ {
		m := Uniform(r)
		if bits.OnesCount64(m) != 6 || m>>NBalls != 0 {
			t.Fatalf("sorteio inválido: %v", Balls(m))
		}
	}
}

func TestUniformMarginals(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	const n = 1_000_000
	var c [NBalls]int
	for i := 0; i < n; i++ {
		for _, b := range Balls(Uniform(r)) {
			c[b-1]++
		}
	}
	sd := math.Sqrt(n * 0.1 * 0.9)
	for i, x := range c {
		if z := (float64(x) - n*0.1) / sd; math.Abs(z) > 4.5 {
			t.Errorf("dezena %d: z = %.2f", i+1, z)
		}
	}
}

func TestWeightedEqualWeightsIsUniform(t *testing.T) {
	w := make([]float64, NBalls)
	for i := range w {
		w[i] = 2.5
	}
	s, err := NewWeighted(w)
	if err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewPCG(5, 6))
	const n = 600_000
	var c [NBalls]int
	for i := 0; i < n; i++ {
		m := s.Draw(r)
		if bits.OnesCount64(m) != 6 {
			t.Fatal("sorteio ponderado sem 6 dezenas")
		}
		for _, b := range Balls(m) {
			c[b-1]++
		}
	}
	sd := math.Sqrt(n * 0.1 * 0.9)
	for i, x := range c {
		if z := (float64(x) - n*0.1) / sd; math.Abs(z) > 4.5 {
			t.Errorf("dezena %d: z = %.2f", i+1, z)
		}
	}
}

func TestWeightedFavorsHeavierBall(t *testing.T) {
	w := make([]float64, NBalls)
	for i := range w {
		w[i] = 1
	}
	w[9] = 1.5
	s, _ := NewWeighted(w)
	r := rand.New(rand.NewPCG(7, 8))
	const n = 300_000
	c := 0
	for i := 0; i < n; i++ {
		if s.Draw(r)&(1<<9) != 0 {
			c++
		}
	}
	if p := float64(c) / n; p < 0.13 || p > 0.16 {
		t.Errorf("dezena 10 com peso 1,5: inclusão %.4f fora de [0,13; 0,16]", p)
	}
}

func TestNewWeightedRejectsBadInput(t *testing.T) {
	if _, err := NewWeighted(make([]float64, 59)); err == nil {
		t.Error("aceitou 59 pesos")
	}
	w := make([]float64, NBalls)
	if _, err := NewWeighted(w); err == nil {
		t.Error("aceitou pesos zero")
	}
}

func TestMask(t *testing.T) {
	m, err := Mask([]int{1, 60, 10})
	if err != nil || m != 1|1<<59|1<<9 {
		t.Fatalf("Mask = %b, %v", m, err)
	}
	for _, bad := range [][]int{{0}, {61}, {5, 5}, {}} {
		if _, err := Mask(bad); err == nil {
			t.Errorf("Mask(%v) deveria falhar", bad)
		}
	}
	if got := Balls(m); len(got) != 3 || got[0] != 1 || got[1] != 10 || got[2] != 60 {
		t.Errorf("Balls = %v", got)
	}
}
