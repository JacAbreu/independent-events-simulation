// Pacote sim executa cenários de Monte Carlo descritos em JSON (ver go/SCHEMA.md).
//
// Reprodutibilidade: o trabalho é dividido em unidades fixas (rodada, bloco),
// e cada unidade tem seu próprio gerador PCG com seed derivada da seed mestre
// e do índice da unidade. Os workers só escolhem a ordem em que processam as
// unidades; como os resultados são somas de inteiros, a saída é idêntica com
// qualquer número de workers.
package sim

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"runtime"
	"sort"
	"sync"
	"time"

	"megasena/internal/draw"
)

// ChunkSize é o número de sorteios por unidade nas estratégias sem estado.
// Faz parte do contrato de reprodutibilidade: mudar este valor muda os números.
const ChunkSize = 1 << 18

// Version identifica o algoritmo; registrada na saída.
const Version = "megasim/1"

type Model struct {
	Type    string    `json:"type"` // "uniform" | "weighted"
	Weights []float64 `json:"weights,omitempty"`
}

type Strategy struct {
	Type   string  `json:"type"` // "fixed" | "random" | "hot" | "cold"
	Bets   [][]int `json:"bets,omitempty"`
	Size   int     `json:"size,omitempty"`
	Warmup int     `json:"warmup,omitempty"`
}

type Config struct {
	Seed     uint64   `json:"seed"`
	Draws    int64    `json:"draws"`
	Runs     int      `json:"runs"`
	Workers  int      `json:"workers"`
	Model    Model    `json:"model"`
	Strategy Strategy `json:"strategy"`
}

// Result: Hits[b][h] = nº de concursos em que a aposta b acertou h dezenas.
// Para random/hot/cold há uma única "aposta" (a da estratégia).
// PerRun[r][h] soma as apostas dentro da rodada r.
type Result struct {
	Version        string     `json:"version"`
	Config         Config     `json:"config"`
	DrawsScored    int64      `json:"draws_scored"`
	Hits           [][7]int64 `json:"hits"`
	PerRun         [][7]int64 `json:"per_run"`
	Workers        int        `json:"workers"`
	ElapsedSeconds float64    `json:"elapsed_seconds"`
}

type unit struct {
	run, chunk int
	n          int64
}

type plan struct {
	cfg     Config
	bets    []uint64
	sampler func(*rand.Rand) uint64
	units   []unit
}

func (c *Config) validate() (*plan, error) {
	if c.Draws <= 0 {
		return nil, errors.New("draws deve ser > 0")
	}
	if c.Runs == 0 {
		c.Runs = 1
	}
	if c.Runs < 0 {
		return nil, errors.New("runs deve ser ≥ 1")
	}
	p := &plan{cfg: *c}
	switch c.Model.Type {
	case "", "uniform":
		p.cfg.Model.Type = "uniform"
		p.sampler = draw.Uniform
	case "weighted":
		w, err := draw.NewWeighted(c.Model.Weights)
		if err != nil {
			return nil, err
		}
		p.sampler = w.Draw
	default:
		return nil, fmt.Errorf("model.type desconhecido: %q", c.Model.Type)
	}
	s := c.Strategy
	switch s.Type {
	case "fixed":
		if len(s.Bets) == 0 {
			return nil, errors.New("strategy fixed precisa de bets")
		}
		for i, b := range s.Bets {
			if len(b) < 6 || len(b) > 20 {
				return nil, fmt.Errorf("bets[%d]: de 6 a 20 dezenas", i)
			}
			m, err := draw.Mask(b)
			if err != nil {
				return nil, fmt.Errorf("bets[%d]: %w", i, err)
			}
			p.bets = append(p.bets, m)
		}
	case "random", "hot", "cold":
		if s.Size < 6 || s.Size > 20 {
			return nil, errors.New("strategy.size: de 6 a 20 dezenas")
		}
		if s.Type != "random" && (s.Warmup < 1 || int64(s.Warmup) >= c.Draws) {
			return nil, errors.New("strategy.warmup: entre 1 e draws−1")
		}
		p.bets = []uint64{0}
	default:
		return nil, fmt.Errorf("strategy.type desconhecido: %q", s.Type)
	}
	stateful := s.Type == "hot" || s.Type == "cold"
	for r := 0; r < c.Runs; r++ {
		if stateful {
			p.units = append(p.units, unit{r, 0, c.Draws})
			continue
		}
		for ch, left := 0, c.Draws; left > 0; ch++ {
			n := min(left, ChunkSize)
			p.units = append(p.units, unit{r, ch, n})
			left -= n
		}
	}
	return p, nil
}

func splitmix64(x uint64) uint64 {
	x += 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}

// unitRNG deriva o gerador da unidade (rodada, bloco) a partir da seed mestre.
func unitRNG(master uint64, run, chunk int) *rand.Rand {
	id := uint64(run)<<32 | uint64(chunk)
	s1 := splitmix64(master ^ splitmix64(id))
	s2 := splitmix64(s1 ^ 0xd1b54a32d192ed03)
	return rand.New(rand.NewPCG(s1, s2))
}

// pickExtreme escolhe as k dezenas mais (hot) ou menos (cold) frequentes,
// desempatando ao acaso (sem favorecer dezenas baixas).
func pickExtreme(r *rand.Rand, counts *[draw.NBalls]int64, k int, hot bool) uint64 {
	idx := r.Perm(draw.NBalls)
	sort.SliceStable(idx, func(a, b int) bool {
		if hot {
			return counts[idx[a]] > counts[idx[b]]
		}
		return counts[idx[a]] < counts[idx[b]]
	})
	var m uint64
	for _, i := range idx[:k] {
		m |= 1 << uint(i)
	}
	return m
}

func (p *plan) runUnit(u unit) [][7]int64 {
	r := unitRNG(p.cfg.Seed, u.run, u.chunk)
	out := make([][7]int64, len(p.bets))
	s := p.cfg.Strategy
	switch s.Type {
	case "fixed":
		for t := int64(0); t < u.n; t++ {
			d := p.sampler(r)
			for b, m := range p.bets {
				out[b][draw.Hits(d, m)]++
			}
		}
	case "random":
		for t := int64(0); t < u.n; t++ {
			bet := draw.Subset(r, s.Size)
			out[0][draw.Hits(p.sampler(r), bet)]++
		}
	case "hot", "cold":
		var counts [draw.NBalls]int64
		for t := int64(0); t < u.n; t++ {
			var bet uint64
			if t >= int64(s.Warmup) {
				bet = pickExtreme(r, &counts, s.Size, s.Type == "hot")
			}
			d := p.sampler(r)
			if t >= int64(s.Warmup) {
				out[0][draw.Hits(d, bet)]++
			}
			for _, b := range draw.Balls(d) {
				counts[b-1]++
			}
		}
	}
	return out
}

// Run executa o cenário.
func Run(cfg Config) (*Result, error) {
	p, err := cfg.validate()
	if err != nil {
		return nil, err
	}
	workers := cfg.Workers
	if workers <= 0 {
		workers = runtime.NumCPU()
	}
	start := time.Now()
	results := make([][][7]int64, len(p.units))
	jobs := make(chan int)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				results[i] = p.runUnit(p.units[i])
			}
		}()
	}
	for i := range p.units {
		jobs <- i
	}
	close(jobs)
	wg.Wait()

	res := &Result{
		Version: Version, Config: p.cfg, Workers: workers,
		Hits:   make([][7]int64, len(p.bets)),
		PerRun: make([][7]int64, p.cfg.Runs),
	}
	for i, u := range p.units {
		for b := range p.bets {
			for h := 0; h < 7; h++ {
				res.Hits[b][h] += results[i][b][h]
				res.PerRun[u.run][h] += results[i][b][h]
			}
		}
	}
	for h := 0; h < 7; h++ {
		res.DrawsScored += res.Hits[0][h]
	}
	res.ElapsedSeconds = time.Since(start).Seconds()
	return res, nil
}
