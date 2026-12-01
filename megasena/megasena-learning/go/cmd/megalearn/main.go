// megalearn: motor da trilha de aprendizado (ver ../../SCHEMA.md).
//
//	megalearn gen  config.json   gera históricos sintéticos em arquivo binário
//	megalearn eval config.json   walk-forward dos modelos de contagem, por histórico
//	megalearn predict config.json probabilidades do próximo concurso (histórico único)
package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"runtime"
	"sync"

	"megasena/learning/internal/history"
	"megasena/learning/internal/wf"
)

const version = "megalearn/1"

type evalConfig struct {
	Input     string    `json:"input"`
	Draws     int       `json:"draws"`
	Histories int       `json:"histories"`
	Models    []wf.Spec `json:"models"`
	Workers   int       `json:"workers,omitempty"`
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
	for i := range c.Models {
		if err := c.Models[i].Validate(); err != nil {
			return err
		}
	}
	if c.Workers <= 0 {
		c.Workers = runtime.NumCPU()
	}
	f, err := os.Open(c.Input)
	if err != nil {
		return err
	}
	defer f.Close()
	if st, err := f.Stat(); err == nil && st.Size() != int64(c.Histories)*int64(c.Draws)*8 {
		return fmt.Errorf("eval: %s tem %d bytes, esperava histories×draws×8 = %d",
			c.Input, st.Size(), int64(c.Histories)*int64(c.Draws)*8)
	}
	out := evalOutput{Version: version, Config: c, Scores: map[string][]wf.Score{}}
	for _, m := range c.Models {
		out.Scores[m.Name] = make([]wf.Score, c.Histories)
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
					out.Scores[c.Models[i].Name][h] = wf.Run(&c.Models[i], hist)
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
	p := wf.Predict(&c.Model, h)
	return json.NewEncoder(os.Stdout).Encode(map[string]any{
		"version": version, "config": c, "probabilities": p[:]})
}

func main() {
	cmds := map[string]func(string) error{"gen": gen, "eval": eval, "predict": predict}
	run, ok := cmds[os.Args[min(1, len(os.Args)-1)]]
	if len(os.Args) != 3 || !ok {
		fmt.Fprintln(os.Stderr, "uso: megalearn gen|eval|predict config.json (ou - para stdin)")
		os.Exit(2)
	}
	if err := run(os.Args[2]); err != nil {
		fmt.Fprintln(os.Stderr, "erro:", err)
		os.Exit(1)
	}
}
