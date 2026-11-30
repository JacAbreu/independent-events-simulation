// Package enum percorre as 50.063.860 combinações de 6 dezenas e, para cada uma,
// conta em quantos sorteios de um histórico ela teria feito terno, quadra, quina
// e sena.
//
// Em vez de comparar cada combinação com cada sorteio (50 milhões × 3 mil), conta
// antes quantas vezes cada grupo de 3, 4 e 5 dezenas saiu e usa a identidade
//
//	Σ_{S ⊂ C, |S|=k} vezes(S) = Σ_sorteios C(|C ∩ sorteio|, k)
//
// que, de k = 5 até k = 3, dá exatamente os acertos de 5, 4 e 3:
//
//	q5 = s5 − 6·q6
//	q4 = s4 − 5·q5 − 15·q6
//	q3 = s3 − 4·q4 − 10·q5 − 20·q6
//
// A posição de cada combinação no arquivo de saída é a sua posição na ordem
// lexicográfica (01 02 03 04 05 06 é a 0; 55 56 57 58 59 60 é a última). Nessa
// ordem, as combinações que começam pelas mesmas duas dezenas ficam juntas, então
// cada tarefa grava um bloco contíguo (no máximo C(58,4) × 4 bytes ≈ 1,7 MB) e a
// tabela inteira nunca precisa estar na memória.
package enum

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"runtime"
	"sort"
	"sync"
	"sync/atomic"
)

const (
	N     = 60
	Total = 50063860 // C(60,6)
	Rec   = 4        // bytes por combinação: q3, q4, q5, q6
)

// binom[n][k] = C(n,k) para n ≤ 60, k ≤ 6.
var binom [N + 1][7]int

func init() {
	for n := 0; n <= N; n++ {
		binom[n][0] = 1
		for k := 1; k <= 6 && k <= n; k++ {
			binom[n][k] = binom[n-1][k-1] + binom[n-1][k]
		}
	}
}

// colex: Σ C(x_i, i+1), para x crescente em base 0 (índice das tabelas de grupos).
func colex(x []int) int {
	r := 0
	for i, v := range x {
		r += binom[v][i+1]
	}
	return r
}

// Rank devolve a posição lexicográfica de 6 dezenas crescentes em base 0.
// Espelhando (y = 59 − x, invertido), a ordem lexicográfica vira a colex ao contrário.
func Rank(x []int) int {
	r := 0
	for i := 0; i < 6; i++ {
		r += binom[N-1-x[5-i]][i+1]
	}
	return Total - 1 - r
}

// Unrank devolve as 6 dezenas (base 1) da posição lexicográfica r.
func Unrank(r int) [6]int {
	c := Total - 1 - r
	var out [6]int
	for i := 6; i >= 1; i-- {
		v := i - 1
		for binom[v+1][i] <= c {
			v++
		}
		c -= binom[v][i]
		out[6-i] = N - v // y_i = v (base 0) ⇒ x = 59 − v, base 1: 60 − v
	}
	return out
}

// Result resume a enumeração.
type Result struct {
	Draws int `json:"draws"`
	// Joint[q6][q5][q4] = nº de combinações com esses acertos no histórico.
	Joint [2][8][32]int64 `json:"joint"`
	// Terno[q3] = nº de combinações que fizeram terno q3 vezes.
	Terno [256]int64 `json:"terno"`
	Sums  [4]int64   `json:"sums"` // Σ q3, Σ q4, Σ q5, Σ q6 (conferência)
	// Champions["quina"|"quadra"]: as combinações com mais acertos na faixa.
	Champions map[string]Champion `json:"champions"`
}

// Champion: o máximo da faixa e as combinações no topo (todas as empatadas no
// máximo, ou mais, até `top`, sem cortar um empate). Cada linha: 6 dezenas, q3..q6.
type Champion struct {
	Max  int       `json:"max"`
	Rows [][10]int `json:"rows"`
}

// Run grava em out (Total×Rec bytes, na ordem lexicográfica) e devolve o resumo,
// com até `top` campeãs por faixa. draws: dezenas 1..60.
func Run(draws [][6]int, out ReadWriterAt, workers, top int) (*Result, error) {
	if workers <= 0 {
		workers = runtime.NumCPU()
	}
	c3 := make([]uint16, binom[N][3])
	c4 := make([]uint16, binom[N][4])
	c5 := make([]uint16, binom[N][5])
	drawn := make(map[int]bool, len(draws))
	var idx [6]int
	for _, d := range draws {
		for i, v := range d {
			if v < 1 || v > N || (i > 0 && v <= d[i-1]) {
				return nil, fmt.Errorf("sorteio inválido (precisa de 6 dezenas crescentes em 1..60): %v", d)
			}
			idx[i] = v - 1
		}
		drawn[Rank(idx[:])] = true
		forSubsets(idx, 3, func(s []int) { c3[colex(s)]++ })
		forSubsets(idx, 4, func(s []int) { c4[colex(s)]++ })
		forSubsets(idx, 5, func(s []int) { c5[colex(s)]++ })
	}

	// Tarefas: cada par (a, b) das duas menores dezenas, para equilibrar a carga.
	type pair struct{ a, b int }
	var tasks []pair
	for a := 0; a < N; a++ {
		for b := a + 1; b+4 < N; b++ { // depois de b ainda cabem 4 dezenas
			tasks = append(tasks, pair{a, b})
		}
	}
	var next atomic.Int64
	var mu sync.Mutex
	var errOnce error
	res := &Result{Draws: len(draws)}
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var loc Result
			var x [6]int
			block := make([]byte, binom[N-2][4]*Rec)
			setErr := func(err error) {
				mu.Lock()
				if errOnce == nil {
					errOnce = err
				}
				mu.Unlock()
			}
			for {
				t := int(next.Add(1) - 1)
				if t >= len(tasks) {
					break
				}
				x[0], x[1] = tasks[t].a, tasks[t].b
				start := Rank([]int{x[0], x[1], x[1] + 1, x[1] + 2, x[1] + 3, x[1] + 4})
				pos := 0
				for x[2] = x[1] + 1; x[2] < N; x[2]++ {
					for x[3] = x[2] + 1; x[3] < N; x[3]++ {
						for x[4] = x[3] + 1; x[4] < N; x[4]++ {
							for x[5] = x[4] + 1; x[5] < N; x[5]++ {
								if err := one(x, c3, c4, c5, drawn, block[pos:pos+Rec], &loc); err != nil {
									setErr(err)
									return
								}
								pos += Rec
							}
						}
					}
				}
				if pos != binom[N-1-x[1]][4]*Rec {
					setErr(fmt.Errorf("bloco (%d,%d) com %d bytes", tasks[t].a, tasks[t].b, pos))
					return
				}
				if _, err := out.WriteAt(block[:pos], int64(start)*Rec); err != nil {
					setErr(err)
					return
				}
			}
			mu.Lock()
			for i := range loc.Joint {
				for j := range loc.Joint[i] {
					for k := range loc.Joint[i][j] {
						res.Joint[i][j][k] += loc.Joint[i][j][k]
					}
				}
			}
			for i := range loc.Terno {
				res.Terno[i] += loc.Terno[i]
			}
			for i := range loc.Sums {
				res.Sums[i] += loc.Sums[i]
			}
			mu.Unlock()
		}()
	}
	wg.Wait()
	if errOnce != nil {
		return nil, errOnce
	}
	res.Champions = map[string]Champion{}
	for name, col := range map[string]int{"quina": 2, "quadra": 1} {
		ch, err := champions(out, res, col, top)
		if err != nil {
			return nil, err
		}
		res.Champions[name] = ch
	}
	return res, nil
}

// ReadWriterAt: um arquivo (ou buffer) que se lê e grava por posição.
type ReadWriterAt interface {
	io.ReaderAt
	io.WriterAt
}

// histogram devolve h[v] = nº de combinações com valor v na coluna col (1 quadra, 2 quina).
func histogram(res *Result, col int) []int64 {
	h := make([]int64, 32)
	for q6 := range res.Joint {
		for q5 := range res.Joint[q6] {
			for q4, n := range res.Joint[q6][q5] {
				if col == 1 {
					h[q4] += n
				} else {
					h[q5] += n
				}
			}
		}
	}
	return h
}

// champions relê a tabela em sequência (pouca memória) e junta as do topo.
func champions(src io.ReaderAt, res *Result, col, top int) (Champion, error) {
	h := histogram(res, col)
	mx := len(h) - 1
	for mx > 0 && h[mx] == 0 {
		mx--
	}
	cut, acc := mx, h[mx]
	for cut > 0 && acc+h[cut-1] <= int64(top) {
		cut--
		acc += h[cut]
	}
	ch := Champion{Max: mx}
	r := bufio.NewReaderSize(io.NewSectionReader(src, 0, Total*Rec), 1<<20)
	var rec [Rec]byte
	for i := 0; i < Total; i++ {
		if _, err := io.ReadFull(r, rec[:]); err != nil {
			return ch, fmt.Errorf("relendo a tabela na posição %d: %w", i, err)
		}
		if int(rec[col]) >= cut {
			u := Unrank(i)
			ch.Rows = append(ch.Rows, [10]int{u[0], u[1], u[2], u[3], u[4], u[5],
				int(rec[0]), int(rec[1]), int(rec[2]), int(rec[3])})
		}
	}
	// mais acertos na faixa primeiro; depois sena, quina, quadra, terno; depois a ordem da tabela
	sort.SliceStable(ch.Rows, func(i, j int) bool {
		a, b := ch.Rows[i], ch.Rows[j]
		if a[6+col] != b[6+col] {
			return a[6+col] > b[6+col]
		}
		for k := 9; k >= 6; k-- {
			if a[k] != b[k] {
				return a[k] > b[k]
			}
		}
		return false
	})
	return ch, nil
}

// File abre (cria) o arquivo da tabela com o tamanho certo.
func File(path string) (*os.File, error) {
	f, err := os.Create(path)
	if err != nil {
		return nil, err
	}
	if err := f.Truncate(Total * Rec); err != nil {
		f.Close()
		return nil, err
	}
	return f, nil
}

// subconjuntos de 6 posições: índices precomputados para k = 3, 4, 5.
var sub = map[int][][]int{}

func init() {
	for _, k := range []int{3, 4, 5} {
		var rec func(start int, cur []int)
		rec = func(start int, cur []int) {
			if len(cur) == k {
				sub[k] = append(sub[k], append([]int(nil), cur...))
				return
			}
			for i := start; i < 6; i++ {
				rec(i+1, append(cur, i))
			}
		}
		rec(0, nil)
	}
}

func forSubsets(x [6]int, k int, f func([]int)) {
	var s [5]int
	for _, ix := range sub[k] {
		for i, p := range ix {
			s[i] = x[p]
		}
		f(s[:k])
	}
}

// rankSub: rank colex do subconjunto de x dado pelas posições ix.
func rankSub(x *[6]int, ix []int) int { // colex
	r := 0
	for i, p := range ix {
		r += binom[x[p]][i+1]
	}
	return r
}

func one(x [6]int, c3, c4, c5 []uint16, drawn map[int]bool, o []byte, loc *Result) error {
	s5 := 0
	for _, ix := range sub[5] {
		s5 += int(c5[rankSub(&x, ix)])
	}
	s4 := 0
	for _, ix := range sub[4] {
		s4 += int(c4[rankSub(&x, ix)])
	}
	s3 := 0
	for _, ix := range sub[3] {
		s3 += int(c3[rankSub(&x, ix)])
	}
	r := Rank(x[:])
	q6 := 0
	if s5 >= 6 && drawn[r] { // só pode ter saído inteira se as 6 quinas dela saíram
		q6 = 1
	}
	q5 := s5 - 6*q6
	q4 := s4 - 5*q5 - 15*q6
	q3 := s3 - 4*q4 - 10*q5 - 20*q6
	if q3 > 255 || q4 > 31 || q5 > 7 {
		return fmt.Errorf("contagem fora do formato na combinação %v: q3=%d q4=%d q5=%d", Unrank(r), q3, q4, q5)
	}
	o[0], o[1], o[2], o[3] = byte(q3), byte(q4), byte(q5), byte(q6)
	loc.Joint[q6][q5][q4]++
	loc.Terno[q3]++
	loc.Sums[0] += int64(q3)
	loc.Sums[1] += int64(q4)
	loc.Sums[2] += int64(q5)
	loc.Sums[3] += int64(q6)
	return nil
}
