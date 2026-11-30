// megasim: motor de simulação Monte Carlo da Mega-Sena.
//
// Uso: megasim cenario.json   (ou "-" para ler da entrada padrão)
// Escreve o resultado em JSON na saída padrão. Esquema em go/SCHEMA.md.
package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"

	"megasena/internal/sim"
)

func main() {
	if len(os.Args) != 2 {
		fmt.Fprintln(os.Stderr, "uso: megasim cenario.json  (ou - para stdin)")
		os.Exit(2)
	}
	var in io.Reader = os.Stdin
	if os.Args[1] != "-" {
		f, err := os.Open(os.Args[1])
		if err != nil {
			fail(err)
		}
		defer f.Close()
		in = f
	}
	dec := json.NewDecoder(in)
	dec.DisallowUnknownFields()
	var cfg sim.Config
	if err := dec.Decode(&cfg); err != nil {
		fail(fmt.Errorf("configuração inválida: %w", err))
	}
	res, err := sim.Run(cfg)
	if err != nil {
		fail(err)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", " ")
	if err := enc.Encode(res); err != nil {
		fail(err)
	}
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "megasim:", err)
	os.Exit(1)
}
