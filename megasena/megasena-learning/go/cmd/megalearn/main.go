// megalearn: motor da trilha de aprendizado (ver ../../SCHEMA.md).
//
//	megalearn gen  config.json   gera históricos sintéticos em arquivo binário
//	megalearn eval config.json   walk-forward dos modelos de contagem, por histórico
//	megalearn predict config.json probabilidades do próximo concurso (histórico único)
//	megalearn features config.json atributos em float32 para os modelos do Python
package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"runtime"
	"sync"

	"megasena/learning/internal/features"
	"megasena/learning/internal/history"
	"megasena/learning/internal/wf"
)

const version = "megalearn/1"

type evalConfig struct {
	Input     string `json:"input"`
	Draws     int    `json:"draws"`
	Histories int    `json:"histories"`
	// First: avalia só os históricos First..Histories-1 (complemento de um cache).
	First   int       `json:"first,omitempty"`
	Models  []wf.Spec `json:"models"`
	Workers int       `json:"workers,omitempty"`
	// Segments: nome → índices 0-based dos concursos a pontuar à parte (os mesmos em todo histórico).
	Segments map[string][]int `json:"segments,omitempty"`
	// PerDraw: inclui em cada pontuação o ΔLL de cada concurso (per_draw); para o bootstrap.
	PerDraw bool `json:"per_draw,omitempty"`
}

type evalOutput struct {
	Version string                `json:"version"`
	Config  evalConfig            `json:"config"`
	Scores  map[string][]wf.Score `json:"scores"` // por modelo, um por histórico
}

func readConfig(path string, v any) error {
	var r io.Reader = os.Stdin
	if path != "-" {
		f, err := os.Open(path)
		if err != nil {
			return err
		}
		defer f.Close()
		r = f
	}
	raw, err := io.ReadAll(r)
	if err != nil {
		return err
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	return dec.Decode(v)
}

func gen(path string) error {
	var c history.Config
	if err := readConfig(path, &c); err != nil {
		return err
	}
	if err := history.Generate(&c); err != nil {
		return err
	}
	return json.NewEncoder(os.Stdout).Encode(map[string]any{"version": version, "config": c})
}

func eval(path string) error {
	var c evalConfig
	if err := readConfig(path, &c); err != nil {
		return err
	}
	if c.Input == "" || c.Draws < 1 || c.Histories < 1 || len(c.Models) == 0 {
		return fmt.Errorf("eval: input, draws, histories e models são obrigatórios")
	}
	if c.First < 0 || c.First >= c.Histories {
		return fmt.Errorf("eval: first precisa estar em 0..histories-1")
	}
	for i := range c.Models {
		if err := c.Models[i].Validate(); err != nil {
			return err
		}
	}
	if c.Workers <= 0 {
		c.Workers = runtime.NumCPU()
	}
	var segs []wf.Segment
	for name, idx := range c.Segments {
		mask := make([]bool, c.Draws)
		for _, t := range idx {
			if t < 0 || t >= c.Draws {
				return fmt.Errorf("eval: segmento %s: índice %d fora de 0..draws-1", name, t)
			}
			mask[t] = true
		}
		segs = append(segs, wf.Segment{Name: name, Mask: mask})
	}
	f, err := os.Open(c.Input)
	if err != nil {
		return err
	}
	defer f.Close()
	// avalia os `histories` primeiros históricos; o arquivo pode ter mais
	if st, err := f.Stat(); err == nil {
		per := int64(c.Draws) * 8
		if st.Size()%per != 0 || st.Size()/per < int64(c.Histories) {
			return fmt.Errorf("eval: %s tem %d bytes: não é múltiplo de draws×8 = %d ou tem menos de %d históricos",
				c.Input, st.Size(), per, c.Histories)
		}
	}
	out := evalOutput{Version: version, Config: c, Scores: map[string][]wf.Score{}}
	for _, m := range c.Models {
		out.Scores[m.Name] = make([]wf.Score, c.Histories-c.First)
	}
	jobs := make(chan int)
	errs := make(chan error, c.Workers)
	var wg sync.WaitGroup
	for range c.Workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for h := range jobs {
				hist, err := history.ReadAt(f, c.Draws, h)
				if err != nil {
					errs <- err
					return
				}
				for i := range c.Models {
					run := wf.Run
					if c.PerDraw {
						run = wf.RunPerDraw
					}
					out.Scores[c.Models[i].Name][h-c.First] = run(&c.Models[i], hist, segs...)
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
	return json.NewEncoder(os.Stdout).Encode(out)
}

type predictConfig struct {
	Input string  `json:"input"`
	Draws int     `json:"draws"`
	Model wf.Spec `json:"model"`
}

func predict(path string) error {
	var c predictConfig
	if err := readConfig(path, &c); err != nil {
		return err
	}
	if c.Input == "" || c.Draws < 1 {
		return fmt.Errorf("predict: input e draws são obrigatórios")
	}
	if err := c.Model.Validate(); err != nil {
		return err
	}
	f, err := os.Open(c.Input)
	if err != nil {
		return err
	}
	defer f.Close()
	h, err := history.ReadAt(f, c.Draws, 0)
	if err != nil {
		return err
	}
	if c.Model.Type == "changepoint" && len(h) > 0 {
		p, pBias, tau := wf.PredictChangepoint(&c.Model, h)
		return json.NewEncoder(os.Stdout).Encode(map[string]any{
			"version": version, "config": c, "probabilities": p[:], "p_bias": pBias, "change_at": tau})
	}
	p, coef := wf.Predict(&c.Model, h)
	return json.NewEncoder(os.Stdout).Encode(map[string]any{
		"version": version, "config": c, "probabilities": p[:], "coef": coef})
}

type featuresConfig struct {
	Input     string `json:"input"`
	Draws     int    `json:"draws"`
	Histories int    `json:"histories"`
	Output    string `json:"output"`
}

// features grava, por histórico, (draws+1) × 60 × NF float32 little-endian:
// a linha t usa só os concursos anteriores a t.
func featuresCmd(path string) error {
	var c featuresConfig
	if err := readConfig(path, &c); err != nil {
		return err
	}
	if c.Input == "" || c.Output == "" || c.Draws < 1 || c.Histories < 1 {
		return fmt.Errorf("features: input, output, draws e histories são obrigatórios")
	}
	in, err := os.Open(c.Input)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.Create(c.Output)
	if err != nil {
		return err
	}
	defer out.Close()
	buf := make([]byte, (c.Draws+1)*60*features.NF*4)
	for h := range c.Histories {
		hist, err := history.ReadAt(in, c.Draws, h)
		if err != nil {
			return err
		}
		k := 0
		for _, row := range features.Build(hist) {
			for i := range row {
				for _, v := range row[i] {
					binary.LittleEndian.PutUint32(buf[k:], math.Float32bits(float32(v)))
					k += 4
				}
			}
		}
		if _, err := out.Write(buf); err != nil {
			return err
		}
	}
	return json.NewEncoder(os.Stdout).Encode(map[string]any{
		"version": version, "config": c, "names": features.Names})
}

func main() {
	cmds := map[string]func(string) error{"gen": gen, "eval": eval, "predict": predict, "features": featuresCmd}
	run, ok := cmds[os.Args[min(1, len(os.Args)-1)]]
	if len(os.Args) != 3 || !ok {
		fmt.Fprintln(os.Stderr, "uso: megalearn gen|eval|predict|features config.json (ou - para stdin)")
		os.Exit(2)
	}
	if err := run(os.Args[2]); err != nil {
		fmt.Fprintln(os.Stderr, "erro:", err)
		os.Exit(1)
	}
}
