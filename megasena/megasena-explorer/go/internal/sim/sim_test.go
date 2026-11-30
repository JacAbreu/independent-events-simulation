package sim

import (
	"math"
	"reflect"
	"testing"
)

// pHits: probabilidade exata (hipergeométrica) de acertar h com aposta de k.
func pHits(k, h int) float64 {
	return comb(k, h) * comb(60-k, 6-h) / comb(60, 6)
}

func comb(n, k int) float64 {
	if k < 0 || k > n {
		return 0
	}
	r := 1.0
	for i := 1; i <= k; i++ {
		r = r * float64(n-k+i) / float64(i)
	}
	return r
}

func checkAgainstExact(t *testing.T, hits [7]int64, k int, n int64) {
	t.Helper()
	for h := 0; h <= 6; h++ {
		e := float64(n) * pHits(k, h)
		if e < 20 {
			continue
		}
		if z := (float64(hits[h]) - e) / math.Sqrt(e*(1-pHits(k, h))); math.Abs(z) > 4.5 {
			t.Errorf("k=%d h=%d: obs %d, esperado %.1f (z=%.2f)", k, h, hits[h], e, z)
		}
	}
}

func TestFixedMatchesExact(t *testing.T) {
	cfg := Config{Seed: 1, Draws: 3_000_000, Strategy: Strategy{Type: "fixed",
		Bets: [][]int{{1, 2, 3, 4, 5, 6}, {10, 20, 30, 40, 50, 60, 7, 8, 9, 11}}}}
	res, err := Run(cfg)
	if err != nil {
		t.Fatal(err)
	}
	checkAgainstExact(t, res.Hits[0], 6, cfg.Draws)
	checkAgainstExact(t, res.Hits[1], 10, cfg.Draws)
	if res.DrawsScored != cfg.Draws {
		t.Errorf("draws_scored = %d", res.DrawsScored)
	}
}

func TestRandomStrategyMatchesExact(t *testing.T) {
	res, err := Run(Config{Seed: 2, Draws: 1_000_000, Strategy: Strategy{Type: "random", Size: 8}})
	if err != nil {
		t.Fatal(err)
	}
	checkAgainstExact(t, res.Hits[0], 8, 1_000_000)
}

func TestHotColdUnderUniformIsLikeRandom(t *testing.T) {
	// num sorteio justo, escolher quentes ou frias não muda a distribuição
	for _, typ := range []string{"hot", "cold"} {
		res, err := Run(Config{Seed: 3, Draws: 3091, Runs: 300,
			Strategy: Strategy{Type: typ, Size: 6, Warmup: 500}})
		if err != nil {
			t.Fatal(err)
		}
		n := int64(300 * (3091 - 500))
		if res.DrawsScored != n {
			t.Fatalf("%s: draws_scored = %d, esperado %d", typ, res.DrawsScored, n)
		}
		checkAgainstExact(t, res.Hits[0], 6, n)
	}
}

func TestReproducibleAcrossWorkers(t *testing.T) {
	base := Config{Seed: 42, Draws: 1_500_000, Runs: 3, Model: Model{Type: "weighted",
		Weights: func() []float64 {
			w := make([]float64, 60)
			for i := range w {
				w[i] = 1 + float64(i%7)/10
			}
			return w
		}()},
		Strategy: Strategy{Type: "fixed", Bets: [][]int{{1, 2, 3, 4, 5, 6}}}}
	var ref *Result
	for _, w := range []int{1, 3, 8} {
		cfg := base
		cfg.Workers = w
		res, err := Run(cfg)
		if err != nil {
			t.Fatal(err)
		}
		if ref == nil {
			ref = res
			continue
		}
		if !reflect.DeepEqual(ref.Hits, res.Hits) || !reflect.DeepEqual(ref.PerRun, res.PerRun) {
			t.Fatalf("resultado mudou com %d workers", w)
		}
	}
	other := base
	other.Seed = 43
	res, _ := Run(other)
	if reflect.DeepEqual(ref.Hits, res.Hits) {
		t.Error("seeds diferentes deram o mesmo resultado")
	}
}

func TestValidation(t *testing.T) {
	bad := []Config{
		{Draws: 0, Strategy: Strategy{Type: "random", Size: 6}},
		{Draws: 10, Strategy: Strategy{Type: "fixed"}},
		{Draws: 10, Strategy: Strategy{Type: "fixed", Bets: [][]int{{1, 2, 3, 4, 5}}}},
		{Draws: 10, Strategy: Strategy{Type: "fixed", Bets: [][]int{{1, 2, 3, 4, 5, 61}}}},
		{Draws: 10, Strategy: Strategy{Type: "hot", Size: 6, Warmup: 10}},
		{Draws: 10, Strategy: Strategy{Type: "random", Size: 21}},
		{Draws: 10, Model: Model{Type: "weighted"}, Strategy: Strategy{Type: "random", Size: 6}},
		{Draws: 10, Strategy: Strategy{Type: "magic"}},
	}
	for i, c := range bad {
		if _, err := Run(c); err == nil {
			t.Errorf("config %d deveria falhar", i)
		}
	}
}
