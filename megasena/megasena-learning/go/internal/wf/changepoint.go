package wf

import "math"

// Variante de estimação com ponto de mudança: média bayesiana sobre os pontos
// possíveis (como o run-length posterior de Adams e MacKay, 2007, restrito a uma
// única mudança). Em cada bloco que começa em b:
//
//   - hipótese "nula": o sorteio foi justo em [0, b), probabilidade a priori PNull;
//   - hipótese τ (τ = 0, Grid, 2·Grid, …, com pelo menos Grid concursos depois):
//     justo em [0, τ); a partir de τ cada dezena, independentemente, é justa com
//     probabilidade PiFair ou tem p ~ Beta(0,1·Kappa, 0,9·Kappa). O prior esparso
//     (spike-and-slab) evita pagar por 60 desvios livres quando só uma dezena desvia.
//
// O peso de cada hipótese é a verossimilhança marginal (células tratadas como
// independentes, a mesma aproximação do bayes) vezes o prior; a previsão é a média
// ponderada. Tudo fixado a priori, nada ajustado nos dados reais.

// cpParams são os hiperparâmetros com os padrões.
func (s *Spec) cpParams() (grid int, kappa, piFair, pNull float64) {
	grid, kappa, piFair, pNull = s.Grid, s.Kappa, s.PiFair, s.PNull
	if grid == 0 {
		grid = 50
	}
	if kappa == 0 {
		kappa = 200
	}
	if piFair == 0 {
		piFair = 0.9
	}
	if pNull == 0 {
		pNull = 0.5
	}
	return
}

// logAddExp devolve log(e^a + e^b) sem estourar.
func logAddExp(a, b float64) float64 {
	if a < b {
		a, b = b, a
	}
	if math.IsInf(b, -1) {
		return a
	}
	return a + math.Log1p(math.Exp(b-a))
}

func lbeta(a, b float64) float64 {
	x, _ := math.Lgamma(a)
	y, _ := math.Lgamma(b)
	z, _ := math.Lgamma(a + b)
	return x + y - z
}

// cpState é o resultado de um bloco: previsão, peso da hipótese nula e τ médio.
type cpState struct {
	pBias  float64 // probabilidade a posteriori de haver viés (1 − peso da nula)
	tauAvg float64 // média a posteriori de τ, dado que há viés
}

// changepointPredict preenche p com a previsão para o concurso b.
func changepointPredict(s *Spec, cum [][nBalls]int32, b int, p *[nBalls]float64) cpState {
	grid, kappa, piFair, pNull := s.cpParams()
	alpha, beta := p0*kappa, (1-p0)*kappa
	lb0 := lbeta(alpha, beta)
	lp, lq := math.Log(p0), math.Log(1-p0)
	lPi, l1Pi := math.Log(piFair), math.Log(1-piFair)

	var taus []int
	for tau := 0; b-tau >= grid; tau += grid {
		taus = append(taus, tau)
	}
	var mix [nBalls]float64 // Σ_τ w_τ · p_i|τ (não normalizado, escala exp(-ref))
	logW := make([]float64, len(taus))
	cond := make([][nBalls]float64, len(taus))
	lPriorTau := math.Log(1-pNull) - math.Log(float64(max(1, len(taus))))
	for k, tau := range taus {
		n := float64(b - tau)
		score := 0.0
		for i := range nBalls {
			c := float64(cum[b][i] - cum[tau][i])
			// log BF da dezena: beta-binomial contra justa
			lbf := lbeta(alpha+c, beta+n-c) - lb0 - (c*lp + (n-c)*lq)
			lm := logAddExp(lPi, l1Pi+lbf) // log(π + (1−π)·BF)
			score += lm
			q := math.Exp(l1Pi + lbf - lm) // P(dezena com viés | τ)
			cond[k][i] = (1-q)*p0 + q*(alpha+c)/(kappa+n)
		}
		logW[k] = lPriorTau + score
	}
	// normaliza com a nula (score 0)
	lNull := math.Log(pNull)
	total := lNull
	for _, w := range logW {
		total = logAddExp(total, w)
	}
	wNull := math.Exp(lNull - total)
	for i := range nBalls {
		mix[i] = wNull * p0
	}
	tauSum, biasW := 0.0, 0.0
	for k, w := range logW {
		wk := math.Exp(w - total)
		for i := range nBalls {
			mix[i] += wk * cond[k][i]
		}
		tauSum += wk * float64(taus[k])
		biasW += wk
	}
	*p = mix
	st := cpState{pBias: biasW}
	if biasW > 0 {
		st.tauAvg = tauSum / biasW
	}
	return st
}
