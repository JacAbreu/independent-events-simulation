// megaenum: confere as 50.063.860 combinações contra um histórico de sorteios.
//
// Uso: megaenum saida.bin < entrada.json
//
//	megaenum -vies < pesos.json     ({"weights": [60 pesos], "top": 30})
//	megaenum -acertos < aposta.json ({"bet": [...], "weights": [[60 pesos], ...], "hits": [6, 5, 4]})
//
// Entrada: {"draws": [[d1..d6], ...], "workers": 0, "top": 30}, dezenas crescentes em 1..60.
// Grava em saida.bin 4 bytes por combinação (q3, q4, q5, q6), na ordem
// lexicográfica, e escreve o resumo em JSON na saída padrão. Esquema em go/SCHEMA.md.
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"time"

	"megasena/internal/enum"
)

type input struct {
	Draws   [][6]int `json:"draws"`
	Workers int      `json:"workers"`
	Top     int      `json:"top"` // campeãs por faixa (padrão 30)
}

func main() {
	if len(os.Args) != 2 {
		fmt.Fprintln(os.Stderr, "uso: megaenum saida.bin < entrada.json  |  megaenum -vies < pesos.json  |  megaenum -acertos < aposta.json")
		os.Exit(2)
	}
	switch os.Args[1] {
	case "-vies":
		bias()
		return
	case "-acertos":
		hits()
		return
	}
	dec := json.NewDecoder(os.Stdin)
	dec.DisallowUnknownFields()
	var in input
	if err := dec.Decode(&in); err != nil {
		fail(fmt.Errorf("entrada inválida: %w", err))
	}
	if in.Top <= 0 {
		in.Top = 30
	}
	t0 := time.Now()
	// Grava num arquivo temporário e só renomeia no fim: um cálculo interrompido
	// nunca deixa uma tabela pela metade com o nome definitivo.
	tmp := os.Args[1] + ".tmp"
	f, err := enum.File(tmp)
	if err != nil {
		fail(err)
	}
	res, err := enum.Run(in.Draws, f, in.Workers, in.Top)
	if err == nil {
		err = f.Close()
	}
	if err != nil {
		os.Remove(tmp)
		fail(err)
	}
	elapsed := time.Since(t0).Seconds()
	if err := os.Rename(tmp, os.Args[1]); err != nil {
		fail(err)
	}
	out := struct {
		Version string  `json:"version"`
		Total   int     `json:"total"`
		Elapsed float64 `json:"elapsed_seconds"`
		*enum.Result
	}{"megaenum/1", enum.Total, elapsed, res}
	if err := json.NewEncoder(os.Stdout).Encode(out); err != nil {
		fail(err)
	}
}

// bias: fator (P com viés ÷ P justo) de todas as combinações; só o resumo, nada em disco.
func bias() {
	var in struct {
		Weights []float64 `json:"weights"`
		Workers int       `json:"workers"`
		Top     int       `json:"top"`
	}
	dec := json.NewDecoder(os.Stdin)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&in); err != nil {
		fail(fmt.Errorf("entrada inválida: %w", err))
	}
	t0 := time.Now()
	res, err := enum.Bias(in.Weights, in.Workers, in.Top)
	if err != nil {
		fail(err)
	}
	out := struct {
		Version string  `json:"version"`
		Total   int     `json:"total"`
		Elapsed float64 `json:"elapsed_seconds"`
		*enum.BiasResult
	}{"megaenum-vies/1", enum.Total, time.Since(t0).Seconds(), res}
	if err := json.NewEncoder(os.Stdout).Encode(out); err != nil {
		fail(err)
	}
}

// hits: P(acertar exatamente h) de uma aposta, para cada vetor de pesos (Plackett-Luce exato).
func hits() {
	var in struct {
		Bet     []int       `json:"bet"`
		Weights [][]float64 `json:"weights"`
		Hits    []int       `json:"hits"`
		Workers int         `json:"workers"`
	}
	dec := json.NewDecoder(os.Stdin)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&in); err != nil {
		fail(fmt.Errorf("entrada inválida: %w", err))
	}
	t0 := time.Now()
	p, sets, err := enum.Hits(in.Bet, in.Weights, in.Hits, in.Workers)
	if err != nil {
		fail(err)
	}
	out := struct {
		Version string      `json:"version"`
		Elapsed float64     `json:"elapsed_seconds"`
		Sets    []int       `json:"sets"`
		P       [][]float64 `json:"p"`
	}{"megaenum-acertos/1", time.Since(t0).Seconds(), sets, p}
	if err := json.NewEncoder(os.Stdout).Encode(out); err != nil {
		fail(err)
	}
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "megaenum:", err)
	os.Exit(1)
}
