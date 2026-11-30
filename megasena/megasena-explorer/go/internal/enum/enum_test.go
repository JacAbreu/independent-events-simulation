package enum

import (
	"math"
	"math/bits"
	"math/rand/v2"
	"testing"
)

// A posição r+1 é sempre a combinação seguinte na ordem lexicográfica.
func TestRankIsLexicographic(t *testing.T) {
	if Rank([]int{0, 1, 2, 3, 4, 59}) != 54 || Rank([]int{0, 1, 2, 3, 5, 6}) != 55 {
		t.Fatal("01 02 03 04 05 xx devem ocupar as posições 0..54")
	}
	less := func(a, b [6]int) bool {
		for i := range a {
			if a[i] != b[i] {
				return a[i] < b[i]
			}
		}
		return false
	}
	rng := rand.New(rand.NewPCG(5, 6))
	for i := 0; i < 10000; i++ {
		r := rng.IntN(Total - 1)
		if !less(Unrank(r), Unrank(r+1)) {
			t.Fatalf("posição %d (%v) não vem antes de %v", r, Unrank(r), Unrank(r+1))
		}
	}
}

func TestRankUnrank(t *testing.T) {
	if Rank([]int{0, 1, 2, 3, 4, 5}) != 0 || Rank([]int{54, 55, 56, 57, 58, 59}) != Total-1 {
		t.Fatal("extremos do rank errados")
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for i := 0; i < 10000; i++ {
		r := rng.IntN(Total)
		u := Unrank(r)
		x := make([]int, 6)
		for j, v := range u {
			x[j] = v - 1
		}
		if Rank(x) != r {
			t.Fatalf("unrank(%d) = %v volta para %d", r, u, Rank(x))
		}
	}
}

func randomDraws(n int, rng *rand.Rand) [][6]int {
	out := make([][6]int, n)
	for i := range out {
		p := rng.Perm(N)[:6]
		var m uint64
		for _, v := range p {
			m |= 1 << v
		}
		j := 0
		for v := 0; v < N; v++ {
			if m>>v&1 == 1 {
				out[i][j] = v + 1
				j++
			}
		}
	}
	return out
}

// Confere a identidade contra a força bruta (interseção com cada sorteio).
func TestMatchesBruteForce(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	draws := randomDraws(400, rng)
	f, err := File(t.TempDir() + "/tabela.bin")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	res, err := Run(draws, f, 0, 5)
	if err != nil {
		t.Fatal(err)
	}
	masks := make([]uint64, len(draws))
	for i, d := range draws {
		for _, v := range d {
			masks[i] |= 1 << v
		}
	}
	check := func(r int) {
		u := Unrank(r)
		var m uint64
		for _, v := range u {
			m |= 1 << v
		}
		var q [7]int
		for _, dm := range masks {
			q[bits.OnesCount64(m&dm)]++
		}
		o := make([]byte, Rec)
		if _, err := f.ReadAt(o, int64(r)*Rec); err != nil {
			t.Fatal(err)
		}
		if int(o[0]) != q[3] || int(o[1]) != q[4] || int(o[2]) != q[5] || int(o[3]) != q[6] {
			t.Fatalf("%v: enum %v, força bruta q3..q6 = %v", u, o[:4], q[3:])
		}
	}
	for i := 0; i < 20000; i++ {
		check(rng.IntN(Total))
	}
	for _, d := range draws[:50] { // os próprios sorteios e vizinhos
		x := make([]int, 6)
		for j, v := range d {
			x[j] = v - 1
		}
		check(Rank(x))
	}
	// Σ sobre todas as combinações: cada sorteio contribui C(6,j)·C(54,6−j) para a faixa j.
	n := int64(len(draws))
	want := [4]int64{n * 20 * 24804, n * 15 * 1431, n * 6 * 54, n}
	if res.Sums != want {
		t.Fatalf("somas %v, esperado %v", res.Sums, want)
	}
	for name, ch := range res.Champions {
		if len(ch.Rows) == 0 {
			t.Fatalf("%s: nenhuma campeã", name)
		}
		for _, row := range ch.Rows {
			x := make([]int, 6)
			for j := range x {
				x[j] = row[j] - 1
			}
			check(Rank(x))
		}
	}
}

// P(S) pela recorrência = soma direta sobre as 720 ordens.
func TestSetProbMatchesPermutations(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	w := make([]float64, N)
	W := 0.0
	for i := range w {
		w[i] = 0.5 + rng.Float64()
		W += w[i]
	}
	var perm func(k int, used int, acc, wsum float64, x *[6]int) float64
	perm = func(k int, used int, acc, wsum float64, x *[6]int) float64 {
		if k == 6 {
			return acc
		}
		s := 0.0
		for i := 0; i < 6; i++ {
			if used>>i&1 == 0 {
				v := w[x[i]]
				s += perm(k+1, used|1<<i, acc*v/(W-wsum), wsum+v, x)
			}
		}
		return s
	}
	for i := 0; i < 200; i++ {
		u := Unrank(rng.IntN(Total))
		var x [6]int
		for j, v := range u {
			x[j] = v - 1
		}
		a, b := setProb(&x, w, W), perm(0, 0, 1, 0, &x)
		if math.Abs(a-b) > 1e-12*b {
			t.Fatalf("%v: recorrência %g, ordens %g", u, a, b)
		}
	}
}

// Pesos iguais: todas as combinações com fator 1 e Σ P = 1.
func TestBiasUniform(t *testing.T) {
	w := make([]float64, N)
	for i := range w {
		w[i] = 1
	}
	res, err := Bias(w, 0, 5)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(res.SumP-1) > 1e-9 {
		t.Fatalf("Σ P = %v", res.SumP)
	}
	if math.Abs(res.Max[0].Factor-1) > 1e-9 || math.Abs(res.Min[0].Factor-1) > 1e-9 {
		t.Fatalf("fatores %v .. %v", res.Min[0].Factor, res.Max[0].Factor)
	}
	if res.Max[0].Numbers != [6]int{1, 2, 3, 4, 5, 6} {
		t.Fatalf("desempate não é lexicográfico: %v", res.Max[0].Numbers)
	}
}
