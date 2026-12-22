package main

import (
	"errors"
	"fmt"
	"math"
	"sort"
)

// Qwen2SamplingOptions configures deterministic native Qwen2 token sampling.
// Explicit defaults:
//   - Temperature: 0 (greedy decoding)
//   - TopK:        0 (disabled)
//   - TopP:        1.0 (disabled)
//   - Seed:        nil (defaults to 0 when deterministic sampling is requested)
type Qwen2SamplingOptions struct {
	Temperature float64 `json:"temperature"`
	TopK        int     `json:"top_k"`
	TopP        float64 `json:"top_p"`
	Seed        *uint64 `json:"seed,omitempty"`
}

// DefaultQwen2SamplingOptions returns the explicit default sampling config.
func DefaultQwen2SamplingOptions() Qwen2SamplingOptions {
	return Qwen2SamplingOptions{
		Temperature: 0,
		TopK:        0,
		TopP:        1.0,
	}
}

// SplitMix64 is a deterministic, cross-language-reproducible 64-bit PRNG
// matching UAI_SPEC.md section 6.
type SplitMix64 struct {
	state uint64
}

func NewSplitMix64(seed uint64) *SplitMix64 {
	return &SplitMix64{state: seed}
}

func (r *SplitMix64) NextU64() uint64 {
	r.state += 0x9e3779b97f4a7c15
	z := r.state
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

// Float64 returns a deterministic uniform float64 in [0.0, 1.0).
func (r *SplitMix64) Float64() float64 {
	// Use top 53 bits for exact IEEE-754 float64 precision in [0, 1).
	return float64(r.NextU64()>>11) * (1.0 / (1 << 53))
}

type logitCandidate struct {
	id    int
	logit float64
	prob  float64
}

// SampleNextToken selects the next token ID from logits using a strict,
// numerically stable, deterministic pipeline:
//  1. sanitize logits (drop NaN/-Inf; deterministically handle +Inf)
//  2. greedy path if temperature <= 0
//  3. temperature scaling
//  4. top_k filtering
//  5. top_p filtering
//  6. numerically stable softmax
//  7. seeded selection
func SampleNextToken(logits []float32, opts Qwen2SamplingOptions, rng *SplitMix64) (int, error) {
	if len(logits) == 0 {
		return -1, errors.New("empty logit vector")
	}
	if math.IsNaN(opts.Temperature) || math.IsInf(opts.Temperature, 0) {
		return -1, fmt.Errorf("invalid temperature %v", opts.Temperature)
	}
	if opts.TopK < 0 {
		return -1, fmt.Errorf("invalid top_k %d (must be >= 0)", opts.TopK)
	}
	topP := opts.TopP
	if topP == 0 && opts.Temperature <= 0 {
		topP = 1.0
	}
	if math.IsNaN(topP) || math.IsInf(topP, 0) || topP <= 0 || topP > 1.0 {
		return -1, fmt.Errorf("invalid top_p %v (must be in (0, 1])", opts.TopP)
	}

	// Step 1: Sanitize logits.
	// If any +Inf exists, deterministically select the lowest token ID with +Inf.
	firstPosInf := -1
	cands := make([]logitCandidate, 0, len(logits))
	for i, raw := range logits {
		v := float64(raw)
		if math.IsNaN(v) || math.IsInf(v, -1) {
			continue
		}
		if math.IsInf(v, 1) {
			if firstPosInf == -1 {
				firstPosInf = i
			}
			continue
		}
		cands = append(cands, logitCandidate{id: i, logit: v})
	}
	if firstPosInf >= 0 {
		return firstPosInf, nil
	}
	if len(cands) == 0 {
		return -1, errors.New("no valid finite logits in candidate set")
	}
	if len(cands) == 1 {
		return cands[0].id, nil
	}

	// Step 2: Greedy path if temperature <= 0 (ties broken by lowest token ID).
	if opts.Temperature <= 0 {
		best := cands[0]
		for _, c := range cands[1:] {
			if c.logit > best.logit || (c.logit == best.logit && c.id < best.id) {
				best = c
			}
		}
		return best.id, nil
	}

	// Step 3: Temperature scaling.
	invTemp := 1.0 / opts.Temperature
	for i := range cands {
		scaled := cands[i].logit * invTemp
		if math.IsInf(scaled, 1) {
			// Extreme temperature scaling overflowed to +Inf -> deterministic argmax.
			best := cands[0]
			for _, c := range cands[1:] {
				if c.logit > best.logit || (c.logit == best.logit && c.id < best.id) {
					best = c
				}
			}
			return best.id, nil
		}
		cands[i].logit = scaled
	}

	// Deterministic sort by descending scaled logit, ascending token ID on ties.
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].logit != cands[j].logit {
			return cands[i].logit > cands[j].logit
		}
		return cands[i].id < cands[j].id
	})

	// Step 4: top_k filtering.
	if opts.TopK > 0 && opts.TopK < len(cands) {
		cands = cands[:opts.TopK]
	}
	if len(cands) == 1 {
		return cands[0].id, nil
	}

	// Step 5 & 6: Numerically stable softmax, then top_p nucleus filtering + renorm.
	computeSoftmax := func(slice []logitCandidate) float64 {
		maxLogit := slice[0].logit
		for _, c := range slice[1:] {
			if c.logit > maxLogit {
				maxLogit = c.logit
			}
		}
		sum := 0.0
		for i := range slice {
			p := math.Exp(slice[i].logit - maxLogit)
			if math.IsNaN(p) || math.IsInf(p, 0) {
				p = 0
			}
			slice[i].prob = p
			sum += p
		}
		if sum <= 0 || math.IsNaN(sum) || math.IsInf(sum, 0) {
			return 0
		}
		for i := range slice {
			slice[i].prob /= sum
		}
		return sum
	}

	if computeSoftmax(cands) <= 0 {
		return -1, errors.New("softmax produced invalid probability distribution")
	}

	if topP < 1.0 {
		cum := 0.0
		cutoff := len(cands)
		for i, c := range cands {
			cum += c.prob
			if cum >= topP {
				cutoff = i + 1
				break
			}
		}
		if cutoff < 1 {
			cutoff = 1
		}
		cands = cands[:cutoff]
		if len(cands) == 1 {
			return cands[0].id, nil
		}
		if computeSoftmax(cands) <= 0 {
			return -1, errors.New("top_p renormalization produced invalid probability distribution")
		}
	}

	// Step 7: Seeded deterministic selection.
	if rng == nil {
		var seed uint64
		if opts.Seed != nil {
			seed = *opts.Seed
		}
		rng = NewSplitMix64(seed)
	}
	u := rng.Float64()
	cum := 0.0
	for _, c := range cands {
		cum += c.prob
		if u < cum {
			return c.id, nil
		}
	}
	return cands[len(cands)-1].id, nil
}
