package history

import (
	"math/bits"
	"os"
	"path/filepath"
	"testing"
)

func gen(t *testing.T, c Config) []uint64 {
	t.Helper()
	c.Output = filepath.Join(t.TempDir(), "h.u64")
	if err := Generate(&c); err != nil {
		t.Fatal(err)
	}
	f, _ := os.Open(c.Output)
	defer f.Close()
	var all []uint64
	for h := range c.Histories {
		x, err := ReadAt(f, c.Draws, h)
		if err != nil {
			t.Fatal(err)
		}
		all = append(all, x...)
	}
	return all
}

// O resultado não pode depender do número de workers.
func TestReproducibleAcrossWorkers(t *testing.T) {
	c := Config{Seed: 7, Histories: 13, Draws: 200, Model: Model{Type: "uniform"}}
	c.Workers = 1
	a := gen(t, c)
	c.Workers = 8
	b := gen(t, c)
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("concurso %d difere entre 1 e 8 workers", i)
		}
	}
}

func TestSixBallsAndUniformFrequency(t *testing.T) {
	all := gen(t, Config{Seed: 1, Histories: 20, Draws: 5000, Model: Model{Type: "uniform"}})
	var cnt [60]int
	for _, m := range all {
		if bits.OnesCount64(m) != 6 || m>>60 != 0 {
			t.Fatalf("máscara inválida %x", m)
		}
		for i := range 60 {
			cnt[i] += int(m >> uint(i) & 1)
		}
	}
	n := float64(len(all))
	for i, k := range cnt {
		// DP de p̂ = sqrt(0,09/n) ≈ 0,00095; tolerância de 5 DP
		if p := float64(k) / n; p < 0.1-0.0048 || p > 0.1+0.0048 {
			t.Errorf("dezena %d: p̂ = %.4f", i+1, p)
		}
	}
}

// Com viés a partir de change_at, a dezena 10 (peso 2) só sai mais depois dele.
func TestChangeAt(t *testing.T) {
	w := make([]float64, 60)
	for i := range w {
		w[i] = 1
	}
	w[9] = 2
	c := Config{Seed: 3, Histories: 10, Draws: 4000, Model: Model{Type: "weighted", Weights: w, ChangeAt: 2000}}
	all := gen(t, c)
	var before, after int
	for h := range c.Histories {
		for t, m := range all[h*c.Draws : (h+1)*c.Draws] {
			if m>>9&1 == 1 {
				if t < 2000 {
					before++
				} else {
					after++
				}
			}
		}
	}
	pb, pa := float64(before)/20000, float64(after)/20000
	if pb < 0.09 || pb > 0.11 || pa < 0.17 {
		t.Errorf("antes %.3f (esperado 0,10), depois %.3f (esperado ≈ 0,19)", pb, pa)
	}
}

func TestValidate(t *testing.T) {
	bad := []Config{
		{Histories: 0, Draws: 1, Output: "x", Model: Model{Type: "uniform"}},
		{Histories: 1, Draws: 1, Model: Model{Type: "uniform"}},
		{Histories: 1, Draws: 1, Output: "x", Model: Model{Type: "weighted", Weights: []float64{1}}},
		{Histories: 1, Draws: 1, Output: "x", Model: Model{Type: "outro"}},
	}
	for i, c := range bad {
		if c.Validate() == nil {
			t.Errorf("config %d deveria ser rejeitada", i)
		}
	}
}

// Ponto de mudança aleatório: cada histórico tem o seu, dentro do intervalo.
func TestChangeRange(t *testing.T) {
	w := make([]float64, 60)
	for i := range w {
		w[i] = 1
	}
	w[9] = 3
	c := Config{Seed: 5, Histories: 30, Draws: 1000,
		Model: Model{Type: "weighted", Weights: w, ChangeRange: []int{200, 800}}}
	seen := map[int]bool{}
	for h := range c.Histories {
		at := ChangePoint(&c, h)
		if at < 200 || at >= 800 {
			t.Fatalf("histórico %d: mudança em %d", h, at)
		}
		seen[at] = true
	}
	if len(seen) < 20 {
		t.Fatalf("pontos de mudança pouco variados: %d distintos", len(seen))
	}
}

// Deriva: a dezena com peso maior sai cada vez mais ao longo do histórico.
func TestDrift(t *testing.T) {
	w := make([]float64, 60)
	for i := range w {
		w[i] = 1
	}
	w[9] = 3
	c := Config{Seed: 6, Histories: 20, Draws: 3000, Model: Model{Type: "weighted", Weights: w, Drift: true}}
	all := gen(t, c)
	var first, last int
	for h := range c.Histories {
		for t, m := range all[h*c.Draws : (h+1)*c.Draws] {
			if m>>9&1 == 1 {
				if t < 1000 {
					first++
				} else if t >= 2000 {
					last++
				}
			}
		}
	}
	if pf, pl := float64(first)/20000, float64(last)/20000; !(pf < 0.15 && pl > 0.2) {
		t.Fatalf("terço inicial %.3f, terço final %.3f", pf, pl)
	}
}

// Complementar (First > 0) dá o mesmo arquivo que gerar tudo de uma vez.
func TestComplementMatchesFull(t *testing.T) {
	w := make([]float64, 60)
	for i := range w {
		w[i] = 1
	}
	w[9] = 1.4
	m := Model{Type: "weighted", Weights: w, ChangeRange: []int{20, 150}}
	full := gen(t, Config{Seed: 3, Histories: 9, Draws: 200, Model: m, Workers: 3})

	c := Config{Seed: 3, Histories: 4, Draws: 200, Model: m, Workers: 2,
		Output: filepath.Join(t.TempDir(), "p.u64")}
	if err := Generate(&c); err != nil {
		t.Fatal(err)
	}
	c.First, c.Histories = 4, 9
	if err := Generate(&c); err != nil {
		t.Fatal(err)
	}
	a, _ := os.ReadFile(c.Output)
	if len(a) != len(full)*8 {
		t.Fatalf("tamanho %d, esperado %d", len(a), len(full)*8)
	}
	f, _ := os.Open(c.Output)
	defer f.Close()
	for h := range 9 {
		x, _ := ReadAt(f, 200, h)
		for i, v := range x {
			if v != full[h*200+i] {
				t.Fatalf("histórico %d, concurso %d difere do gerado de uma vez", h, i)
			}
		}
	}
	// complemento sem o arquivo base é erro
	bad := Config{Seed: 3, Histories: 9, First: 4, Draws: 200, Model: m,
		Output: filepath.Join(t.TempDir(), "x.u64")}
	if Generate(&bad) == nil {
		t.Fatal("complemento sem arquivo base deveria falhar")
	}
}
