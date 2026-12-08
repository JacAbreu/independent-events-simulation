// Pacote wf faz a validação walk-forward de modelos contra o nulo de 10%, por
// histórico. Para os modelos de contagem é a mesma conta de
// megasena.forecast.walk_forward (explorer), testada contra ela no Python.
package wf

import (
	"fmt"
	"math"
	"math/bits"
	"sort"

	"megasena/learning/internal/features"
	"megasena/learning/internal/logit"
)

const (
	nBalls = 60
	p0     = 0.1
	// MinT é o primeiro concurso usado no treino da logística (antes disso os
	// atributos de janela quase não têm informação).
	MinT = 100
)

// Spec descreve um modelo e o seu esquema de walk-forward.
type Spec struct {
	Name string `json:"name"`
	// Type: "null" (10% sempre), "bayes" (média a posteriori beta-binomial, como
	// megasena.bayes.fit_counts) ou "logistic" (regressão logística L2 sobre
	// features.Names, treino em [MinT, início do bloco)).
	Type      string  `json:"type"`
	Train     int     `json:"train"`
	Test      int     `json:"test"`
	Step      int     `json:"step"`
	Expanding bool    `json:"expanding"`
	Lambda    float64 `json:"lambda,omitempty"` // só logistic: penalidade L2, fixada a priori
	// Window: só bayes não expansível: concursos usados na estimativa (0 = Train).
	// Separado de Train para que todos os modelos pontuem os mesmos concursos.
	Window int `json:"window,omitempty"`
	// Windows e Val: só bayes_auto. Em cada bloco, cada janela candidata (0 = todo o
	// passado) é avaliada nos últimos Val concursos antes do bloco, estimando com os
	// concursos anteriores a eles; a de menor log-loss é usada no bloco.
	Windows []int `json:"windows,omitempty"`
	Val     int   `json:"val,omitempty"`
	// Só changepoint (ver changepoint.go); zero = padrão. Grid: espaçamento dos
	// pontos candidatos (50); Kappa: concentração da Beta do viés (200, desvio ≈ 2
	// pontos); PiFair: prob. a priori de cada dezena seguir justa após o ponto (0,9);
	// PNull: prob. a priori de não haver mudança nenhuma (0,5).
	Grid   int     `json:"grid,omitempty"`
	Kappa  float64 `json:"kappa,omitempty"`
	PiFair float64 `json:"pi_fair,omitempty"`
	PNull  float64 `json:"p_null,omitempty"`
}

// Validate confere a especificação.
func (s *Spec) Validate() error {
	if s.Name == "" {
		return fmt.Errorf("modelo sem name")
	}
	switch s.Type {
	case "null", "bayes":
		if s.Window < 0 {
			return fmt.Errorf("modelo %s: window negativo", s.Name)
		}
	case "bayes_auto":
		if len(s.Windows) == 0 || s.Val < 1 || s.Val >= s.Train {
			return fmt.Errorf("modelo %s: bayes_auto exige windows e 1 ≤ val < train", s.Name)
		}
		for _, w := range s.Windows {
			if w < 0 {
				return fmt.Errorf("modelo %s: janela negativa", s.Name)
			}
		}
	case "changepoint":
		if s.Grid < 0 || s.Kappa < 0 || s.PiFair < 0 || s.PiFair >= 1 || s.PNull < 0 || s.PNull >= 1 {
			return fmt.Errorf("modelo %s: changepoint exige grid ≥ 0, kappa ≥ 0, 0 ≤ pi_fair < 1 e 0 ≤ p_null < 1", s.Name)
		}
	case "logistic":
		if s.Train <= MinT {
			return fmt.Errorf("modelo %s: logistic exige train > %d", s.Name, MinT)
		}
		if s.Lambda < 0 {
			return fmt.Errorf("modelo %s: lambda negativo", s.Name)
		}
	default:
		return fmt.Errorf("modelo %s: type %q, use null, bayes, bayes_auto, changepoint ou logistic", s.Name, s.Type)
	}
	if s.Train < 1 || s.Test < 1 || s.Step < 1 {
		return fmt.Errorf("modelo %s: train, test e step precisam ser ≥ 1", s.Name)
	}
	return nil
}

// Score é o resultado de um modelo num histórico.
type Score struct {
	DeltaLogLoss float64   `json:"delta_log_loss"` // por célula: LL_nulo − LL_modelo (positivo = melhor)
	DeltaBrier   float64   `json:"delta_brier"`
	Cells        int       `json:"cells"`
	MeanRank     float64   `json:"mean_rank"` // posição média das sorteadas no ranking (acaso: 30,5)
	Top6Hits     float64   `json:"top6_hits"` // acertos médios das 6 dezenas mais prováveis (acaso: 0,6)
	MeanWindow   float64   `json:"mean_window,omitempty"` // bayes_auto: janela média escolhida (em concursos)
	// changepoint, no último bloco: probabilidade a posteriori de haver viés e o
	// ponto de mudança médio (índice 0-based do concurso), dado que há viés.
	PBias    float64 `json:"p_bias,omitempty"`
	ChangeAt float64 `json:"change_at,omitempty"`
	// Segments: as mesmas métricas restritas a subconjuntos de concursos (ex.: desde 2013, Mega da Virada).
	Segments map[string]Score `json:"segments,omitempty"`
	// PerDraw: ΔLL por célula de cada concurso pontuado, em ordem (só com RunPerDraw);
	// a média é DeltaLogLoss. Serve ao bootstrap sobre concursos.
	PerDraw []float64 `json:"per_draw,omitempty"`
	Coef         []float64 `json:"coef,omitempty"`
}

// bayesMean reproduz bayes.fit_counts(counts, n).posterior_mean().
func bayesMean(counts *[nBalls]int32, n int, out *[nBalls]float64) {
	var ss float64
	for i := range nBalls {
		d := float64(counts[i])/float64(n) - p0
		ss += d * d
	}
	tau2 := math.Max(0, ss/nBalls-0.09/float64(n))
	if tau2 == 0 {
		for i := range out {
			out[i] = p0
		}
		return
	}
	kappa := math.Max(0.09/tau2-1, 0)
	for i := range nBalls {
		out[i] = (float64(counts[i]) + p0*kappa) / (float64(n) + kappa)
	}
}

func cumCounts(h []uint64) [][nBalls]int32 {
	cum := make([][nBalls]int32, len(h)+1)
	for t, m := range h {
		cum[t+1] = cum[t]
		for x := m; x != 0; x &= x - 1 {
			cum[t+1][bits.TrailingZeros64(x)]++
		}
	}
	return cum
}

// design monta, uma vez por histórico, as linhas de treino dos concursos
// [MinT, len(h)); o ajuste até o concurso b usa o prefixo (b−MinT)×60. As
// linhas apontam para f, sem copiar os atributos.
func design(f []features.Row, h []uint64) ([][]float64, []bool) {
	rows := max(0, len(h)-MinT) * nBalls
	x := make([][]float64, 0, rows)
	y := make([]bool, 0, rows)
	for t := MinT; t < len(h); t++ {
		for i := range nBalls {
			x = append(x, f[t][i][:])
			y = append(y, h[t]>>uint(i)&1 == 1)
		}
	}
	return x, y
}

// fitLogistic ajusta nos concursos [MinT, b) a partir de beta (início a quente).
func fitLogistic(x [][]float64, y []bool, b int, lambda float64, beta []float64) error {
	k := (b - MinT) * nBalls
	return logit.Fit(x[:k], y[:k], beta, lambda, 50)
}

func initBeta() []float64 {
	b := make([]float64, features.NF+1)
	b[0] = math.Log(p0 / (1 - p0))
	return b
}

// scorer acumula as métricas de cada concurso pontuado.
type scorer struct {
	dLL, dBr, rankSum, top float64
	cells, draws           int
	order                  [nBalls]int
	keep                   bool      // guardar o ΔLL de cada concurso
	perDraw                []float64
}

func (s *scorer) add(p *[nBalls]float64, m uint64) {
	l1, l0 := -math.Log(p0), -math.Log(1-p0)
	before := s.dLL
	for i := range nBalls {
		if m>>uint(i)&1 == 1 {
			s.dLL += l1 + math.Log(p[i])
			s.dBr += (p0-1)*(p0-1) - (p[i]-1)*(p[i]-1)
		} else {
			s.dLL += l0 + math.Log(1-p[i])
			s.dBr += p0*p0 - p[i]*p[i]
		}
	}
	// ranking: maior p primeiro, empate pela menor dezena (igual ao Python)
	for i := range s.order {
		s.order[i] = i
	}
	sort.SliceStable(s.order[:], func(a, b int) bool { return p[s.order[a]] > p[s.order[b]] })
	for r, i := range s.order {
		if m>>uint(i)&1 == 1 {
			s.rankSum += float64(r + 1)
			if r < 6 {
				s.top++
			}
		}
	}
	if s.keep {
		s.perDraw = append(s.perDraw, (s.dLL-before)/nBalls)
	}
	s.cells += nBalls
	s.draws++
}

func (s *scorer) result() Score {
	if s.cells == 0 {
		return Score{}
	}
	return Score{DeltaLogLoss: s.dLL / float64(s.cells), DeltaBrier: s.dBr / float64(s.cells),
		Cells: s.cells, MeanRank: s.rankSum / float64(6*s.draws), Top6Hits: s.top / float64(s.draws),
		PerDraw: s.perDraw}
}

// start devolve o início da janela de w concursos que termina em b (w = 0: todo o passado).
func start(b, w int) int {
	if w == 0 {
		return 0
	}
	return max(0, b-w)
}

// window é a janela efetiva de um bayes não expansível.
func (s *Spec) window() int {
	if s.Expanding {
		return 0
	}
	if s.Window > 0 {
		return s.Window
	}
	return s.Train
}

// bayesRange preenche p com a média a posteriori estimada nos concursos [a, b).
func bayesRange(cum [][nBalls]int32, a, b int, p *[nBalls]float64) {
	var counts [nBalls]int32
	for i := range nBalls {
		counts[i] = cum[b][i] - cum[a][i]
	}
	bayesMean(&counts, b-a, p)
}

// logLoss é a log-loss média (por célula) de p nos concursos [a, b).
func logLoss(p *[nBalls]float64, h []uint64, a, b int) float64 {
	var l1, l0 [nBalls]float64
	for i := range nBalls {
		l1[i], l0[i] = -math.Log(p[i]), -math.Log(1-p[i])
	}
	s := 0.0
	for t := a; t < b; t++ {
		for i := range nBalls {
			if h[t]>>uint(i)&1 == 1 {
				s += l1[i]
			} else {
				s += l0[i]
			}
		}
	}
	return s
}

// chooseWindow escolhe, com os dados anteriores a b, a janela de menor log-loss nos
// últimos s.Val concursos antes de b. Devolve a janela escolhida.
func chooseWindow(s *Spec, cum [][nBalls]int32, h []uint64, b int) int {
	v := b - s.Val
	best, bestLL := s.Windows[0], math.Inf(1)
	var p [nBalls]float64
	for _, w := range s.Windows {
		a := start(v, w)
		if a >= v {
			continue
		}
		bayesRange(cum, a, v, &p)
		if ll := logLoss(&p, h, v, b); ll < bestLL-1e-12 {
			best, bestLL = w, ll
		}
	}
	return best
}

// Segment é um subconjunto de concursos (Mask[t] = pontuar o concurso t).
type Segment struct {
	Name string
	Mask []bool
}

// multi pontua o histórico inteiro e, em paralelo, cada segmento.
type multi struct {
	all   scorer
	segs  []Segment
	parts []scorer
}

func newMulti(segs []Segment) *multi {
	return &multi{segs: segs, parts: make([]scorer, len(segs))}
}

func (m *multi) add(p *[nBalls]float64, mask uint64, t int) {
	m.all.add(p, mask)
	for k, sg := range m.segs {
		if t < len(sg.Mask) && sg.Mask[t] {
			m.parts[k].add(p, mask)
		}
	}
}

func (m *multi) result() Score {
	r := m.all.result()
	if len(m.segs) > 0 {
		r.Segments = make(map[string]Score, len(m.segs))
		for k, sg := range m.segs {
			r.Segments[sg.Name] = m.parts[k].result()
		}
	}
	return r
}

// Run avalia um modelo num histórico de bitmasks; segs (opcional) restringe a
// pontuação a subconjuntos de concursos, além do total.
func Run(s *Spec, h []uint64, segs ...Segment) Score {
	return run(s, h, false, segs)
}

// RunPerDraw é Run guardando também o ΔLL de cada concurso pontuado (no total, não nos segmentos).
func RunPerDraw(s *Spec, h []uint64, segs ...Segment) Score {
	return run(s, h, true, segs)
}

func run(s *Spec, h []uint64, perDraw bool, segs []Segment) Score {
	n := len(h)
	sc := newMulti(segs)
	sc.all.keep = perDraw
	var p [nBalls]float64
	switch s.Type {
	case "logistic":
		f := features.Build(h)
		x, y := design(f, h)
		beta := initBeta()
		for st := 0; st < n-s.Train; st += s.Step {
			b := st + s.Train
			c := min(b+s.Test, n)
			if err := fitLogistic(x, y, b, s.Lambda, beta); err != nil {
				beta = initBeta() // não deve ocorrer; mantém o nulo no bloco
			}
			for t := b; t < c; t++ {
				for i := range nBalls {
					p[i] = logit.Prob(beta, f[t][i][:])
				}
				sc.add(&p, h[t], t)
			}
		}
		r := sc.result()
		r.Coef = beta
		return r
	case "changepoint":
		cum := cumCounts(h)
		var st cpState
		for b0 := 0; b0 < n-s.Train; b0 += s.Step {
			b := b0 + s.Train
			c := min(b+s.Test, n)
			st = changepointPredict(s, cum, b, &p)
			for t := b; t < c; t++ {
				sc.add(&p, h[t], t)
			}
		}
		r := sc.result()
		r.PBias, r.ChangeAt = st.pBias, st.tauAvg
		return r
	case "bayes_auto":
		cum := cumCounts(h)
		wsum, blocks := 0.0, 0
		for st := 0; st < n-s.Train; st += s.Step {
			b := st + s.Train
			c := min(b+s.Test, n)
			w := chooseWindow(s, cum, h, b)
			a := start(b, w)
			bayesRange(cum, a, b, &p)
			wsum += float64(b - a)
			blocks++
			for t := b; t < c; t++ {
				sc.add(&p, h[t], t)
			}
		}
		r := sc.result()
		if blocks > 0 {
			r.MeanWindow = wsum / float64(blocks)
		}
		return r
	default:
		cum := cumCounts(h)
		for st := 0; st < n-s.Train; st += s.Step {
			b := st + s.Train
			c := min(b+s.Test, n)
			if s.Type == "null" {
				for i := range p {
					p[i] = p0
				}
			} else {
				bayesRange(cum, start(b, s.window()), b, &p)
			}
			for t := b; t < c; t++ {
				sc.add(&p, h[t], t)
			}
		}
		return sc.result()
	}
}

// PredictChangepoint é o Predict do changepoint com o estado aprendido: P(viés) e o ponto
// de mudança médio (índice 0-based do concurso), dado que há viés.
func PredictChangepoint(s *Spec, h []uint64) ([nBalls]float64, float64, float64) {
	var p [nBalls]float64
	st := changepointPredict(s, cumCounts(h), len(h), &p)
	return p, st.pBias, st.tauAvg
}

// Predict devolve as 60 probabilidades do próximo concurso dado o histórico
// inteiro h, com o mesmo modelo de Run (logística: treino em [MinT, len(h))).
func Predict(s *Spec, h []uint64) ([nBalls]float64, []float64) {
	var p [nBalls]float64
	switch {
	case s.Type == "logistic" && len(h) > MinT:
		f := features.Build(h)
		x, y := design(f, h)
		beta := initBeta()
		if err := fitLogistic(x, y, len(h), s.Lambda, beta); err != nil {
			beta = initBeta()
		}
		for i := range nBalls {
			p[i] = logit.Prob(beta, f[len(h)][i][:])
		}
		return p, beta
	case s.Type == "bayes" && len(h) > 0:
		cum := cumCounts(h)
		bayesRange(cum, start(len(h), s.window()), len(h), &p)
		return p, nil
	case s.Type == "changepoint" && len(h) > 0:
		cum := cumCounts(h)
		changepointPredict(s, cum, len(h), &p)
		return p, nil
	case s.Type == "bayes_auto" && len(h) > s.Val:
		cum := cumCounts(h)
		w := chooseWindow(s, cum, h, len(h))
		bayesRange(cum, start(len(h), w), len(h), &p)
		return p, nil
	}
	for i := range p {
		p[i] = p0
	}
	return p, nil
}
