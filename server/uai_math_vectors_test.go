package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func splitMix64Next(state *uint64) uint64 {
	*state += 0x9E3779B97F4A7C15
	z := *state
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

func uaiSubseedGo(master uint64, domain string, index int) uint64 {
	raw, _ := json.Marshal([]any{master, domain, index})
	sum := sha256.Sum256(raw)
	return binary.LittleEndian.Uint64(sum[:8])
}

func TestUAIMathVectorsParityGo(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "docs", "uai_math_vectors.json"))
	if err != nil {
		t.Fatalf("read uai_math_vectors.json: %v", err)
	}
	var vec struct {
		TwelveTET struct {
			Tol   float64 `json:"tol"`
			Cases []struct {
				MIDI int     `json:"midi"`
				Hz   float64 `json:"hz"`
			} `json:"cases"`
		} `json:"twelve_tet"`
		SplitMix64 struct {
			Seed0U64 []uint64 `json:"seed_0_u64"`
			Seed7U64 []uint64 `json:"seed_7_u64"`
			Subseeds []struct {
				Master uint64 `json:"master"`
				Domain string `json:"domain"`
				Index  int    `json:"index"`
				U64    uint64 `json:"u64"`
			} `json:"subseeds"`
		} `json:"splitmix64"`
		TransformerParams []struct {
			Name   string `json:"name"`
			D      int64  `json:"d"`
			L      int64  `json:"L"`
			H      int64  `json:"h"`
			NKV    int64  `json:"n_kv"`
			DFF    int64  `json:"d_ff"`
			V      int64  `json:"V"`
			Tied   bool   `json:"tied"`
			Params int64  `json:"params"`
		} `json:"transformer_params"`
		KVCache []struct {
			L     int64 `json:"L"`
			NKV   int64 `json:"n_kv"`
			DHead int64 `json:"d_head"`
			BKV   int64 `json:"b_kv"`
			Bytes int64 `json:"bytes"`
		} `json:"kv_cache_bytes_per_token"`
		StableSoftmax struct {
			Tol   float64 `json:"tol"`
			Cases []struct {
				Logits []float64 `json:"logits"`
				T      float64   `json:"T"`
				Probs  []float64 `json:"probs"`
			} `json:"cases"`
		} `json:"stable_softmax"`
		Wilson []struct {
			S      int        `json:"s"`
			N      int        `json:"n"`
			Result []*float64 `json:"result"`
		} `json:"wilson_z196"`
		OutcomeID []struct {
			TraceID   string `json:"trace_id"`
			TaskID    string `json:"task_id"`
			AttemptID int    `json:"attempt_id"`
			OutcomeID string `json:"outcome_id"`
		} `json:"outcome_id"`
	}
	if err := json.Unmarshal(raw, &vec); err != nil {
		t.Fatalf("parse vectors: %v", err)
	}

	// 1. 12-TET
	for _, c := range vec.TwelveTET.Cases {
		hz := 440.0 * math.Pow(2.0, float64(c.MIDI-69)/12.0)
		if math.Abs(hz-c.Hz) > vec.TwelveTET.Tol {
			t.Fatalf("12-TET mismatch for %d: got %f want %f", c.MIDI, hz, c.Hz)
		}
	}

	// 2. SplitMix64 + subseed
	var s0 uint64 = 0
	for i, want := range vec.SplitMix64.Seed0U64 {
		if got := splitMix64Next(&s0); got != want {
			t.Fatalf("SplitMix64(0)[%d]: got %x want %x", i, got, want)
		}
	}
	var s7 uint64 = 7
	for i, want := range vec.SplitMix64.Seed7U64 {
		if got := splitMix64Next(&s7); got != want {
			t.Fatalf("SplitMix64(7)[%d]: got %x want %x", i, got, want)
		}
	}
	for _, ss := range vec.SplitMix64.Subseeds {
		if got := uaiSubseedGo(ss.Master, ss.Domain, ss.Index); got != ss.U64 {
			t.Fatalf("subseed(%d,%s,%d): got %d want %d", ss.Master, ss.Domain, ss.Index, got, ss.U64)
		}
	}

	// 3. Exact Transformer params + GQA KV bytes
	for _, c := range vec.TransformerParams {
		dHead := c.D / c.H
		perLayer := c.D*c.H*dHead + 2*c.D*c.NKV*dHead + c.H*dHead*c.D + 3*c.D*c.DFF + 2*c.D
		emb := 2 * c.V * c.D
		if c.Tied {
			emb = c.V * c.D
		}
		got := emb + c.L*perLayer + c.D
		if got != c.Params {
			t.Fatalf("params %s: got %d want %d", c.Name, got, c.Params)
		}
	}
	for _, c := range vec.KVCache {
		if got := 2 * c.L * c.NKV * c.DHead * c.BKV; got != c.Bytes {
			t.Fatalf("kv bytes: got %d want %d", got, c.Bytes)
		}
	}

	// 4. Stable Softmax (m = max_k(z_k / T))
	for _, c := range vec.StableSoftmax.Cases {
		m := math.Inf(-1)
		scaled := make([]float64, len(c.Logits))
		for i, z := range c.Logits {
			scaled[i] = z / c.T
			if scaled[i] > m {
				m = scaled[i]
			}
		}
		sum := 0.0
		exps := make([]float64, len(scaled))
		for i, x := range scaled {
			exps[i] = math.Exp(x - m)
			sum += exps[i]
		}
		for i, want := range c.Probs {
			if got := exps[i] / sum; math.Abs(got-want) > vec.StableSoftmax.Tol {
				t.Fatalf("softmax[%d]: got %.15f want %.15f", i, got, want)
			}
		}
	}

	// 5. Wilson z=1.96 (using production WilsonInterval from outcomes.go)
	for _, c := range vec.Wilson {
		pr, lo, hi := WilsonInterval(c.S, c.N)
		got := []*float64{pr, lo, hi}
		for i := 0; i < 3; i++ {
			if (got[i] == nil) != (c.Result[i] == nil) {
				t.Fatalf("wilson(%d,%d)[%d] nil mismatch", c.S, c.N, i)
			}
			if got[i] != nil && *got[i] != *c.Result[i] {
				t.Fatalf("wilson(%d,%d)[%d]: got %.3f want %.3f", c.S, c.N, i, *got[i], *c.Result[i])
			}
		}
	}

	// 6. Outcome ID (using production DeriveOutcomeID from outcomes.go)
	for _, c := range vec.OutcomeID {
		if got := DeriveOutcomeID(c.TraceID, c.TaskID, c.AttemptID); got != c.OutcomeID {
			t.Fatalf("outcome_id(%s,%s,%d): got %s want %s", c.TraceID, c.TaskID, c.AttemptID, got, c.OutcomeID)
		}
	}
}
