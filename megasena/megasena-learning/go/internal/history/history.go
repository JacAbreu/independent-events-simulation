// Pacote history gera históricos sintéticos de concursos (trilha S): justos
// (controle negativo) ou com viés plantado a partir de um concurso (controle
// positivo). Cada concurso é uma bitmask de 64 bits (bit i = dezena i+1).
package history

import (
	"encoding/binary"
	"fmt"
	"io"
	"math/rand/v2"
	"os"
	"runtime"
	"sync"

	"megasena/internal/draw"
	"megasena/learning/internal/seed"
)

// Model descreve como os concursos de um histórico são sorteados.
type Model struct {
	// Type é "uniform" ou "weighted".
	Type string `json:"type"`
	// Weights são 60 pesos de Plackett-Luce (só em "weighted"). Não são
	// probabilidades de inclusão: calibre no Python (megalearn.synth).
	Weights []float64 `json:"weights,omitempty"`
	// ChangeAt é o índice (0-based) do primeiro concurso com viés; antes dele
	// o sorteio é justo. 0 = viés desde o início.
	ChangeAt int `json:"change_at,omitempty"`
	// ChangeRange [a, b): se presente, cada histórico sorteia o seu ponto de
	// mudança uniformemente em [a, b) (no lugar de ChangeAt), com o próprio gerador.
	ChangeRange []int `json:"change_range,omitempty"`
	// Drift: o viés cresce linearmente do ponto de mudança até o último concurso
	// (peso_t = 1 + (peso − 1)·fração), em vez de entrar de uma vez.
	Drift bool `json:"drift,omitempty"`
}

// Config é a entrada de `megalearn gen`.
type Config struct {
	Seed      uint64 `json:"seed"`
	Histories int    `json:"histories"`
	// First: gera só os históricos First..Histories-1, mantendo os anteriores do
	// arquivo (complemento). Como o histórico h depende só de (Seed, h), o arquivo
	// final é idêntico ao gerado de uma vez.
	First   int    `json:"first,omitempty"`
	Draws   int    `json:"draws"`
	Model   Model  `json:"model"`
	Workers int    `json:"workers,omitempty"`
	Output  string `json:"output"`
}

// Validate confere a configuração e preenche os padrões.
func (c *Config) Validate() error {
	if c.Histories < 1 || c.Draws < 1 {
		return fmt.Errorf("histories e draws precisam ser ≥ 1")
	}
	if c.First < 0 || c.First >= c.Histories {
		return fmt.Errorf("first precisa estar em 0..histories-1")
	}
	if c.Output == "" {
		return fmt.Errorf("output é obrigatório")
	}
	if c.Workers <= 0 {
		c.Workers = runtime.NumCPU()
	}
	switch c.Model.Type {
	case "uniform":
		if c.Model.Weights != nil || c.Model.ChangeRange != nil || c.Model.Drift {
			return fmt.Errorf("uniform não aceita weights, change_range nem drift")
		}
	case "weighted":
		if _, err := draw.NewWeighted(c.Model.Weights); err != nil {
			return err
		}
		if c.Model.ChangeAt < 0 || c.Model.ChangeAt >= c.Draws {
			return fmt.Errorf("change_at fora de 0..draws-1")
		}
		if r := c.Model.ChangeRange; r != nil {
			if len(r) != 2 || r[0] < 0 || r[1] <= r[0] || r[1] > c.Draws {
				return fmt.Errorf("change_range precisa ser [a, b) com 0 ≤ a < b ≤ draws")
			}
		}
	default:
		return fmt.Errorf("model.type %q: use uniform ou weighted", c.Model.Type)
	}
	return nil
}

// ChangePoint devolve o ponto de mudança do histórico h (o mesmo que One usa).
func ChangePoint(c *Config, h int) int {
	if r := c.Model.ChangeRange; r != nil {
		return r[0] + seed.RNG(c.Seed, uint64(h)+1<<32).IntN(r[1]-r[0])
	}
	return c.Model.ChangeAt
}

// drawDrift faz um sorteio Plackett-Luce com pesos 1 + (w−1)·frac.
func drawDrift(r *rand.Rand, w []float64, frac float64) uint64 {
	var cur [draw.NBalls]float64
	rem := 0.0
	for i, x := range w {
		cur[i] = 1 + (x-1)*frac
		rem += cur[i]
	}
	var m uint64
	for k := 0; k < draw.NDrawn; k++ {
		u := r.Float64() * rem
		pick := -1
		for i := range draw.NBalls {
			if m>>uint(i)&1 == 1 {
				continue
			}
			pick = i
			u -= cur[i]
			if u < 0 {
				break
			}
		}
		m |= 1 << uint(pick)
		rem -= cur[pick]
	}
	return m
}

// One gera o histórico h. Depende só de (Seed, h, Draws, Model). O ponto de
// mudança aleatório usa um gerador próprio, então não altera a sequência dos sorteios.
func One(c *Config, w *draw.Weighted, h int) []uint64 {
	r := seed.RNG(c.Seed, uint64(h))
	at := ChangePoint(c, h)
	out := make([]uint64, c.Draws)
	for t := range out {
		switch {
		case w == nil || t < at:
			out[t] = draw.Uniform(r)
		case c.Model.Drift:
			out[t] = drawDrift(r, c.Model.Weights, float64(t-at+1)/float64(c.Draws-at))
		default:
			out[t] = w.Draw(r)
		}
	}
	return out
}

// Generate grava os históricos em c.Output: uint64 little-endian, um histórico
// após o outro (histories × draws). Cada worker grava seu histórico na posição
// fixa do arquivo, então a RAM fica em ~draws × 8 bytes por worker.
func Generate(c *Config) error {
	if err := c.Validate(); err != nil {
		return err
	}
	var w *draw.Weighted
	if c.Model.Type == "weighted" {
		w, _ = draw.NewWeighted(c.Model.Weights)
	}
	flag := os.O_WRONLY | os.O_CREATE | os.O_TRUNC
	if c.First > 0 {
		flag = os.O_WRONLY // complemento: o arquivo precisa existir com os First primeiros
		st, err := os.Stat(c.Output)
		if err != nil {
			return err
		}
		if want := int64(c.First) * int64(c.Draws) * 8; st.Size() < want {
			return fmt.Errorf("%s tem %d bytes, menos que os %d históricos de first", c.Output, st.Size(), c.First)
		}
	}
	f, err := os.OpenFile(c.Output, flag, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	if c.First > 0 { // descarta o que houver depois de Histories (não deve haver)
		if err := f.Truncate(int64(c.Histories) * int64(c.Draws) * 8); err != nil {
			return err
		}
	}
	jobs := make(chan int)
	errs := make(chan error, c.Workers)
	var wg sync.WaitGroup
	for range c.Workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			buf := make([]byte, 8*c.Draws)
			for h := range jobs {
				for i, m := range One(c, w, h) {
					binary.LittleEndian.PutUint64(buf[8*i:], m)
				}
				if _, err := f.WriteAt(buf, int64(h)*int64(len(buf))); err != nil {
					errs <- err
					return
				}
			}
		}()
	}
	for h := c.First; h < c.Histories; h++ {
		jobs <- h
	}
	close(jobs)
	wg.Wait()
	close(errs)
	if err := <-errs; err != nil {
		return err
	}
	return f.Close()
}

// ReadAt lê o histórico h (com `draws` concursos) de um arquivo gerado por Generate.
func ReadAt(r io.ReaderAt, draws, h int) ([]uint64, error) {
	buf := make([]byte, 8*draws)
	if _, err := r.ReadAt(buf, int64(h)*int64(len(buf))); err != nil {
		return nil, err
	}
	out := make([]uint64, draws)
	for i := range out {
		out[i] = binary.LittleEndian.Uint64(buf[8*i:])
	}
	return out, nil
}
