// Pacote logit ajusta regressão logística com penalidade L2 (fora do
// intercepto) por Newton-Raphson (IRLS). Com poucos atributos e muitas linhas,
// o passo de Newton custa só uma passada pelos dados e um sistema pequeno.
package logit

import (
	"errors"
	"math"
)

// Fit ajusta β (β[0] = intercepto) para P(y=1) = σ(β₀ + Σ βⱼ xⱼ).
// x tem d colunas por linha (sem o 1 do intercepto). beta é o ponto de partida
// e é sobrescrito. Para quando a maior variação de β fica abaixo de tol.
func Fit(x [][]float64, y []bool, beta []float64, lambda float64, maxIter int) error {
	p := len(beta)
	g := make([]float64, p)
	H := make([]float64, p*p)
	z := make([]float64, p)
	for it := 0; it < maxIter; it++ {
		for j := range g {
			g[j] = 0
		}
		for j := range H {
			H[j] = 0
		}
		for r, row := range x {
			z[0] = 1
			copy(z[1:], row)
			eta := 0.0
			for j := range p {
				eta += beta[j] * z[j]
			}
			mu := 1 / (1 + math.Exp(-eta))
			res := mu
			if y[r] {
				res = mu - 1
			}
			w := mu * (1 - mu)
			for j := range p {
				g[j] += res * z[j]
				wz := w * z[j]
				for k := 0; k <= j; k++ {
					H[j*p+k] += wz * z[k]
				}
			}
		}
		for j := 1; j < p; j++ {
			g[j] += lambda * beta[j]
			H[j*p+j] += lambda
		}
		step, err := solveSym(H, g, p)
		if err != nil {
			return err
		}
		maxd := 0.0
		for j := range p {
			beta[j] -= step[j]
			maxd = math.Max(maxd, math.Abs(step[j]))
		}
		if maxd < 1e-7 {
			return nil
		}
	}
	return nil
}

// solveSym resolve H s = g por Cholesky; H simétrica com o triângulo inferior preenchido.
func solveSym(H, g []float64, p int) ([]float64, error) {
	L := make([]float64, p*p)
	for i := range p {
		for j := 0; j <= i; j++ {
			s := H[i*p+j]
			for k := range j {
				s -= L[i*p+k] * L[j*p+k]
			}
			if i == j {
				if s <= 0 {
					return nil, errors.New("logit: hessiana não positiva definida")
				}
				L[i*p+i] = math.Sqrt(s)
			} else {
				L[i*p+j] = s / L[j*p+j]
			}
		}
	}
	y := make([]float64, p)
	for i := range p {
		s := g[i]
		for k := range i {
			s -= L[i*p+k] * y[k]
		}
		y[i] = s / L[i*p+i]
	}
	out := make([]float64, p)
	for i := p - 1; i >= 0; i-- {
		s := y[i]
		for k := i + 1; k < p; k++ {
			s -= L[k*p+i] * out[k]
		}
		out[i] = s / L[i*p+i]
	}
	return out, nil
}

// Prob devolve σ(β₀ + Σ βⱼ xⱼ).
func Prob(beta, x []float64) float64 {
	eta := beta[0]
	for j, v := range x {
		eta += beta[j+1] * v
	}
	return 1 / (1 + math.Exp(-eta))
}
