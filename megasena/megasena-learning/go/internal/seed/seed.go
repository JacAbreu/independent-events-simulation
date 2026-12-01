// Pacote seed deriva seeds independentes a partir de uma seed mestre, para que
// cada unidade de trabalho (um histórico) tenha seu próprio gerador e o
// resultado não dependa do número de workers.
package seed

import "math/rand/v2"

// SplitMix64 é o finalizador do splitmix64 (Steele, Lea e Flood, 2014).
func SplitMix64(x uint64) uint64 {
	x += 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}

// RNG devolve o gerador PCG da unidade `unit` derivado da seed mestre.
func RNG(master, unit uint64) *rand.Rand {
	a := SplitMix64(master ^ SplitMix64(unit))
	b := SplitMix64(a ^ 0x6a09e667f3bcc909)
	return rand.New(rand.NewPCG(a, b))
}
