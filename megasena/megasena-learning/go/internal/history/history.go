// Pacote history gera históricos sintéticos de concursos (trilha S): justos
// (controle negativo) ou com viés plantado a partir de um concurso (controle
// positivo). Cada concurso é uma bitmask de 64 bits (bit i = dezena i+1).
package history

import (
	"encoding/binary"
	"fmt"
	"io"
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
}

// Config é a entrada de `megalearn gen`.
type Config struct {
	Seed      uint64 `json:"seed"`
	Histories int    `json:"histories"`
	Draws     int    `json:"draws"`
	Model     Model  `json:"model"`
	Workers   int    `json:"workers,omitempty"`
	Output    string `json:"output"`
}

// Validate confere a configuração e preenche os padrões.
func (c *Config) Validate() error {
	if c.Histories < 1 || c.Draws < 1 {
		return fmt.Errorf("histories e draws precisam ser ≥ 1")
	}
	if c.Output == "" {
		return fmt.Errorf("output é obrigatório")
	}
	if c.Workers <= 0 {
		c.Workers = runtime.NumCPU()
	}
	switch c.Model.Type {
	case "uniform":
		if c.Model.Weights != nil {
			return fmt.Errorf("uniform não aceita weights")
		}
	case "weighted":
		if _, err := draw.NewWeighted(c.Model.Weights); err != nil {
			return err
		}
		if c.Model.ChangeAt < 0 || c.Model.ChangeAt >= c.Draws {
			return fmt.Errorf("change_at fora de 0..draws-1")
		}
	default:
		return fmt.Errorf("model.type %q: use uniform ou weighted", c.Model.Type)
	}
	return nil
}

// One gera o histórico h. Depende só de (Seed, h, Draws, Model).
func One(c *Config, w *draw.Weighted, h int) []uint64 {
	r := seed.RNG(c.Seed, uint64(h))
	out := make([]uint64, c.Draws)
	for t := range out {
		if w != nil && t >= c.Model.ChangeAt {
			out[t] = w.Draw(r)
		} else {
			out[t] = draw.Uniform(r)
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
	f, err := os.Create(c.Output)
	if err != nil {
		return err
	}
	defer f.Close()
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
	for h := range c.Histories {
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
