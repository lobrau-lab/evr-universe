package main

import (
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"os"
	"os/exec"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

// NumOpsSnapshot is the authoritative operational & cost snapshot served by EVR-Universe
// to Nova-Claw HUD, /monitor, web dashboards, and CLI tools.
// Unavailable hardware/rate fields are pointers so JSON encodes `null` (never fabricated 0).
type NumOpsSnapshot struct {
	SchemaVersion string                    `json:"schema_version"`
	GeneratedAt   string                    `json:"generated_at"`
	NodeID        string                    `json:"node_id"`
	Window        string                    `json:"window"`
	Inference     InferenceMetrics          `json:"inference"`
	Agent         AgentMetrics              `json:"agent"`
	Hardware      HardwareMetrics           `json:"hardware"`
	Cost          CostMetrics               `json:"cost"`
	Scores        *ScoreSummary             `json:"scores,omitempty"`
	Reliability   *ReliabilityDecomposition `json:"reliability,omitempty"`
}

type ModelPerfMetrics struct {
	Requests          int      `json:"requests"`
	Errors            int      `json:"errors"`
	TotalInputTokens  int      `json:"total_input_tokens"`
	TotalOutputTokens int      `json:"total_output_tokens"`
	TokensPerSec      *float64 `json:"tokens_per_sec"`
	AvgLatencyMS      *float64 `json:"avg_latency_ms"`
	AvgTTFTMS         *float64 `json:"avg_ttft_ms"`
	AvgITLMS          *float64 `json:"avg_itl_ms"`
}

type PathwayMetrics struct {
	Requests     int      `json:"requests"`
	Errors       int      `json:"errors"`
	AvgLatencyMS *float64 `json:"avg_latency_ms"`
}

type InferenceMetrics struct {
	Requests          int                         `json:"requests"`
	Errors            int                         `json:"errors"`
	ErrorRate         *float64                    `json:"error_rate"`
	AvoidedRequests   int                         `json:"avoided_requests"`
	NeuralRequests    int                         `json:"neural_requests"`
	NIARate           *float64                    `json:"nia_rate"`
	TotalInputTokens  int                         `json:"total_input_tokens"`
	TotalOutputTokens int                         `json:"total_output_tokens"`
	TotalCachedTokens int                         `json:"total_cached_tokens"`
	TokensPerSec      *float64                    `json:"tokens_per_sec"`
	AvgLatencyMS      *float64                    `json:"avg_latency_ms"`
	P50LatencyMS      *float64                    `json:"p50_latency_ms"`
	P95LatencyMS      *float64                    `json:"p95_latency_ms"`
	P99LatencyMS      *float64                    `json:"p99_latency_ms"`
	AvgTTFTMS         *float64                    `json:"avg_ttft_ms"`
	AvgITLMS          *float64                    `json:"avg_itl_ms"`
	ByModel           map[string]ModelPerfMetrics `json:"by_model"`
	ByPathway         map[string]PathwayMetrics   `json:"by_pathway,omitempty"`
}

type AgentMetrics struct {
	State              string         `json:"state"`
	ActiveTool         string         `json:"active_tool,omitempty"`
	LastActivityAt     string         `json:"last_activity_at,omitempty"`
	TasksCompleted     int            `json:"tasks_completed"`
	TasksFailed        int            `json:"tasks_failed"`
	TaskCompletionRate *float64       `json:"task_completion_rate"`
	ToolInvocations    int            `json:"tool_invocations"`
	ToolSuccesses      int            `json:"tool_successes"`
	ToolFailures       int            `json:"tool_failures"`
	ToolSuccessRate    *float64       `json:"tool_success_rate"`
	RetryCount         int            `json:"retry_count"`
	RetryRate          *float64       `json:"retry_rate"`
	FailureCount       int            `json:"failure_count"`
	ToolCounts         map[string]int `json:"tool_counts,omitempty"`
}

type HardwareMetrics struct {
	CPUPercent           *float64 `json:"cpu_percent"`
	RAMPercent           *float64 `json:"ram_percent"`
	RAMUsedMB            *float64 `json:"ram_used_mb"`
	RAMTotalMB           *float64 `json:"ram_total_mb"`
	GPUPercent           *float64 `json:"gpu_percent"`
	VRAMPercent          *float64 `json:"vram_percent"`
	PowerDrawWatts       *float64 `json:"power_draw_watts"`
	PowerMeasurementMode string   `json:"power_measurement_mode"`
	FreeStoragePercent   *float64 `json:"free_storage_percent"`
	FreeStorageGB        *float64 `json:"free_storage_gb"`
	ActiveWorkers        int      `json:"active_workers"`
	ResidencyUsedMB      int      `json:"residency_used_mb"`
	ResidencyBudgetMB    int      `json:"residency_budget_mb"`
}

type HardwareTCOMetrics struct {
	Provenance                    string   `json:"provenance"`
	HardwarePurchaseUSD           float64  `json:"hardware_purchase_usd"`
	SalvageUSD                    float64  `json:"salvage_usd"`
	LifespanYears                 float64  `json:"lifespan_years"`
	DailyActiveHours              float64  `json:"daily_active_hours"`
	DepreciationHourlyUSD         float64  `json:"depreciation_hourly_usd"`
	WindowDepreciationUSD         float64  `json:"window_depreciation_usd"`
	CombinedHourlyUSD             float64  `json:"combined_hourly_usd"`
	CombinedWindowUSD             float64  `json:"combined_window_usd"`
	CombinedCostPerCompletedOpUSD *float64 `json:"combined_cost_per_completed_op_usd"`
}

type CostMetrics struct {
	ElectricityRateUSDPerKWh float64             `json:"electricity_rate_usd_per_kwh"`
	MeasurementMode          string              `json:"measurement_mode"`
	ActiveWattsAssumed       float64             `json:"active_watts_assumed"`
	IdleWattsAssumed         float64             `json:"idle_watts_assumed"`
	CurrentHourlyUSD         float64             `json:"current_hourly_usd"`
	TotalEnergyKWh           float64             `json:"total_energy_kwh"`
	TotalElectricityUSD      float64             `json:"total_electricity_usd"`
	CostPerCompletedOpUSD    *float64            `json:"cost_per_completed_op_usd"`
	WastedFailedUSD          float64             `json:"wasted_failed_usd"`
	HardwareTCO              *HardwareTCOMetrics `json:"hardware_tco,omitempty"`
}

type hardwareCache struct {
	mu      sync.Mutex
	sampled time.Time
	metrics HardwareMetrics
}

var globalHardwareCache hardwareCache

func floatPtr(v float64) *float64 {
	r := math.Round(v*10000) / 10000
	return &r
}

func envFloat(key string, fallback float64) float64 {
	if raw := strings.TrimSpace(os.Getenv(key)); raw != "" {
		if v, err := strconv.ParseFloat(raw, 64); err == nil && v >= 0 {
			return v
		}
	}
	return fallback
}

func percentile(sorted []float64, p float64) *float64 {
	if len(sorted) == 0 {
		return nil
	}
	idx := int(math.Ceil(p*float64(len(sorted)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return floatPtr(sorted[idx])
}

func sampleHardware(residency ResidencySnapshot, agentActive bool) HardwareMetrics {
	globalHardwareCache.mu.Lock()
	defer globalHardwareCache.mu.Unlock()

	if time.Since(globalHardwareCache.sampled) < 2*time.Second && globalHardwareCache.sampled != (time.Time{}) {
		m := globalHardwareCache.metrics
		m.ActiveWorkers = len(residency.ActiveWorkers)
		m.ResidencyUsedMB = residency.UsedMB
		m.ResidencyBudgetMB = residency.BudgetMB
		return m
	}

	m := HardwareMetrics{
		PowerMeasurementMode: "estimated",
		ActiveWorkers:        len(residency.ActiveWorkers),
		ResidencyUsedMB:      residency.UsedMB,
		ResidencyBudgetMB:    residency.BudgetMB,
	}

	// 1. Free storage via POSIX Statfs (zero subprocess cost).
	var st syscall.Statfs_t
	if err := syscall.Statfs("/", &st); err == nil && st.Blocks > 0 {
		freeBytes := float64(st.Bavail) * float64(st.Bsize)
		totalBytes := float64(st.Blocks) * float64(st.Bsize)
		m.FreeStorageGB = floatPtr(freeBytes / (1024 * 1024 * 1024))
		m.FreeStoragePercent = floatPtr((freeBytes / totalBytes) * 100.0)
	}

	// 2. macOS memory + load-average CPU estimate (GPU/VRAM stay nil when unprivileged).
	if runtime.GOOS == "darwin" {
		if out, err := exec.Command("sysctl", "-n", "hw.memsize").Output(); err == nil {
			if totalBytes, err := strconv.ParseFloat(strings.TrimSpace(string(out)), 64); err == nil && totalBytes > 0 {
				totalMB := totalBytes / (1024 * 1024)
				m.RAMTotalMB = floatPtr(totalMB)
				if vmOut, err := exec.Command("vm_stat").Output(); err == nil {
					pageSize := 16384.0
					lines := strings.Split(string(vmOut), "\n")
					var active, wired, compressed float64
					for _, ln := range lines {
						if strings.Contains(ln, "page size of") {
							fields := strings.Fields(ln)
							for i, f := range fields {
								if f == "of" && i+1 < len(fields) {
									if ps, err := strconv.ParseFloat(fields[i+1], 64); err == nil && ps > 0 {
										pageSize = ps
									}
								}
							}
						}
						parsePages := func(prefix string) float64 {
							if !strings.HasPrefix(ln, prefix) {
								return 0
							}
							val := strings.TrimSpace(strings.TrimSuffix(strings.TrimPrefix(ln, prefix), "."))
							n, _ := strconv.ParseFloat(val, 64)
							return n
						}
						active += parsePages("Pages active:")
						wired += parsePages("Pages wired down:")
						compressed += parsePages("Pages occupied by compressor:")
					}
					usedMB := ((active + wired + compressed) * pageSize) / (1024 * 1024)
					if usedMB > 0 && usedMB <= totalMB {
						m.RAMUsedMB = floatPtr(usedMB)
						m.RAMPercent = floatPtr((usedMB / totalMB) * 100.0)
					}
				}
			}
		}
		if out, err := exec.Command("sysctl", "-n", "vm.loadavg").Output(); err == nil {
			fields := strings.Fields(strings.Trim(string(out), "{ }\n"))
			if len(fields) > 0 {
				if load1, err := strconv.ParseFloat(fields[0], 64); err == nil {
					cpus := float64(max(1, runtime.NumCPU()))
					pct := math.Min(100.0, (load1/cpus)*100.0)
					m.CPUPercent = floatPtr(pct)
				}
			}
		}
	}

	// 3. Power draw: measured override if wall-meter adapter sets EVR_POWER_MEASURED_WATTS, else estimated.
	if raw := strings.TrimSpace(os.Getenv("EVR_POWER_MEASURED_WATTS")); raw != "" {
		if w, err := strconv.ParseFloat(raw, 64); err == nil && w >= 0 {
			m.PowerDrawWatts = floatPtr(w)
			m.PowerMeasurementMode = "measured"
		}
	} else {
		activeW := envFloat("EVR_NODE_WATTS_ACTIVE", 28.0)
		idleW := envFloat("EVR_NODE_WATTS_IDLE", 6.0)
		if agentActive || len(residency.ActiveWorkers) > 0 {
			m.PowerDrawWatts = floatPtr(activeW)
		} else {
			m.PowerDrawWatts = floatPtr(idleW)
		}
		m.PowerMeasurementMode = "estimated"
	}

	globalHardwareCache.metrics = m
	globalHardwareCache.sampled = time.Now()
	return m
}

func computeNumOpsSnapshot(events []UnifiedEvent, residency ResidencySnapshot, window, modelFilter, agentFilter string) NumOpsSnapshot {
	now := time.Now().UTC()
	var cutoff time.Time
	switch strings.ToLower(strings.TrimSpace(window)) {
	case "1h":
		cutoff = now.Add(-1 * time.Hour)
		window = "1h"
	case "24h":
		cutoff = now.Add(-24 * time.Hour)
		window = "24h"
	default:
		window = "all"
	}

	inf := InferenceMetrics{ByModel: make(map[string]ModelPerfMetrics)}
	ag := AgentMetrics{State: "idle", ToolCounts: make(map[string]int)}

	var latencies []float64
	var totalInfLatMS float64
	var ttftSum float64
	var ttftCount int
	var itlSum float64
	var itlCount int

	type modelAcc struct {
		reqs, errs, inTok, outTok int
		latMS                     float64
		ttftSum                   float64
		ttftCount                 int
		itlSum                    float64
		itlCount                  int
	}
	modelMap := make(map[string]*modelAcc)
	type pathwayAcc struct {
		reqs, errs int
		latMS      float64
	}
	pathwayMap := make(map[string]*pathwayAcc)

	rateUSD := envFloat("EVR_ELECTRICITY_USD_PER_KWH", 0.15)
	activeWatts := envFloat("EVR_NODE_WATTS_ACTIVE", 28.0)
	idleWatts := envFloat("EVR_NODE_WATTS_IDLE", 6.0)
	costMode := "estimated"
	if strings.TrimSpace(os.Getenv("EVR_POWER_MEASURED_WATTS")) != "" {
		activeWatts = envFloat("EVR_POWER_MEASURED_WATTS", activeWatts)
		costMode = "measured"
	}

	var totalActiveMS float64
	var failedActiveMS float64
	var completedOps int

	for _, ev := range events {
		if !cutoff.IsZero() {
			if ts, err := time.Parse(time.RFC3339, ev.Timestamp); err == nil && ts.Before(cutoff) {
				continue
			}
		}
		if modelFilter != "" && ev.Model != modelFilter {
			continue
		}
		if agentFilter != "" && ev.Agent != agentFilter {
			continue
		}

		if ev.Timestamp != "" {
			ag.LastActivityAt = ev.Timestamp
		}
		if ev.AgentState != "" {
			ag.State = ev.AgentState
		}

		isFailed := ev.Status == "error" || ev.Status == "denied" || ev.Status == "timeout"
		if isFailed {
			ag.FailureCount++
			failedActiveMS += ev.LatencyMS
		}
		totalActiveMS += ev.LatencyMS

		switch ev.EventType {
		case "inference.response", "inference.error":
			inf.Requests++
			inf.TotalInputTokens += ev.InputTokens
			inf.TotalOutputTokens += ev.OutputTokens
			inf.TotalCachedTokens += ev.CachedTokens
			if ev.LatencyMS > 0 {
				latencies = append(latencies, ev.LatencyMS)
				totalInfLatMS += ev.LatencyMS
			}
			if ev.TTFTMS > 0 {
				ttftSum += ev.TTFTMS
				ttftCount++
			}
			evITL := ev.ITLMS
			if evITL <= 0 && ev.TTFTMS > 0 && ev.LatencyMS > ev.TTFTMS && ev.OutputTokens > 1 {
				evITL = (ev.LatencyMS - ev.TTFTMS) / float64(ev.OutputTokens-1)
			}
			if evITL > 0 {
				itlSum += evITL
				itlCount++
			}
			if isFailed {
				inf.Errors++
			} else {
				completedOps++
			}
			mName := ev.Model
			if mName == "" {
				mName = "unknown"
			}
			ma, ok := modelMap[mName]
			if !ok {
				ma = &modelAcc{}
				modelMap[mName] = ma
			}
			ma.reqs++
			if isFailed {
				ma.errs++
			}
			ma.inTok += ev.InputTokens
			ma.outTok += ev.OutputTokens
			ma.latMS += ev.LatencyMS
			if ev.TTFTMS > 0 {
				ma.ttftSum += ev.TTFTMS
				ma.ttftCount++
			}
			if evITL > 0 {
				ma.itlSum += evITL
				ma.itlCount++
			}
			pathway := eventPathway(ev)
			pa, pok := pathwayMap[pathway]
			if !pok {
				pa = &pathwayAcc{}
				pathwayMap[pathway] = pa
			}
			pa.reqs++
			pa.latMS += ev.LatencyMS
			if isFailed {
				pa.errs++
			}
			if isAvoidedPathway(pathway) {
				inf.AvoidedRequests++
			} else {
				inf.NeuralRequests++
			}

		case "task.completed", "agent.decision":
			if isFailed {
				ag.TasksFailed++
			} else {
				ag.TasksCompleted++
				completedOps++
				ag.State = "idle"
				ag.ActiveTool = ""
			}
		case "task.failed":
			ag.TasksFailed++
			ag.State = "idle"
		case "task.started":
			if ag.State == "idle" {
				ag.State = "thinking"
			}
		case "tool.invoked", "terminal.command.started":
			ag.ToolInvocations++
			tname := ev.ToolName
			if tname == "" {
				tname = ev.Operation
			}
			ag.ActiveTool = tname
			ag.State = "working"
			ag.ToolCounts[tname]++
		case "tool.completed", "filesystem.read", "filesystem.write", "terminal.command.completed":
			if ev.EventType == "filesystem.write" {
				ag.State = "writing"
			}
			if isFailed {
				ag.ToolFailures++
			} else {
				ag.ToolSuccesses++
			}
			if ev.EventType == "tool.completed" || ev.EventType == "terminal.command.completed" {
				ag.ActiveTool = ""
			}
		case "tool.failed":
			ag.ToolFailures++
			ag.ActiveTool = ""
		case "retry.initiated":
			ag.RetryCount++
		}
	}

	// Inference aggregates
	if inf.Requests > 0 {
		inf.ErrorRate = floatPtr(float64(inf.Errors) / float64(inf.Requests))
		if totalPath := inf.AvoidedRequests + inf.NeuralRequests; totalPath > 0 {
			inf.NIARate = floatPtr(float64(inf.AvoidedRequests) / float64(totalPath))
		}
	}
	if len(pathwayMap) > 0 {
		inf.ByPathway = make(map[string]PathwayMetrics, len(pathwayMap))
		for pName, pa := range pathwayMap {
			pm := PathwayMetrics{
				Requests: pa.reqs,
				Errors:   pa.errs,
			}
			if pa.reqs > 0 {
				pm.AvgLatencyMS = floatPtr(pa.latMS / float64(pa.reqs))
			}
			inf.ByPathway[pName] = pm
		}
	}
	if len(latencies) > 0 {
		sort.Float64s(latencies)
		inf.AvgLatencyMS = floatPtr(totalInfLatMS / float64(len(latencies)))
		inf.P50LatencyMS = percentile(latencies, 0.50)
		inf.P95LatencyMS = percentile(latencies, 0.95)
		inf.P99LatencyMS = percentile(latencies, 0.99)
	}
	if totalInfLatMS > 0 && inf.TotalOutputTokens > 0 {
		inf.TokensPerSec = floatPtr(float64(inf.TotalOutputTokens) / (totalInfLatMS / 1000.0))
	}
	if ttftCount > 0 {
		inf.AvgTTFTMS = floatPtr(ttftSum / float64(ttftCount))
	}
	if itlCount > 0 {
		inf.AvgITLMS = floatPtr(itlSum / float64(itlCount))
	}
	for name, ma := range modelMap {
		mp := ModelPerfMetrics{
			Requests:          ma.reqs,
			Errors:            ma.errs,
			TotalInputTokens:  ma.inTok,
			TotalOutputTokens: ma.outTok,
		}
		if ma.reqs > 0 && ma.latMS > 0 {
			mp.AvgLatencyMS = floatPtr(ma.latMS / float64(ma.reqs))
			if ma.outTok > 0 {
				mp.TokensPerSec = floatPtr(float64(ma.outTok) / (ma.latMS / 1000.0))
			}
		}
		if ma.ttftCount > 0 {
			mp.AvgTTFTMS = floatPtr(ma.ttftSum / float64(ma.ttftCount))
		}
		if ma.itlCount > 0 {
			mp.AvgITLMS = floatPtr(ma.itlSum / float64(ma.itlCount))
		}
		inf.ByModel[name] = mp
	}

	// Agent aggregates (nil when denominator is 0 — never fabricated)
	if totalTasks := ag.TasksCompleted + ag.TasksFailed; totalTasks > 0 {
		ag.TaskCompletionRate = floatPtr(float64(ag.TasksCompleted) / float64(totalTasks))
	}
	if totalToolOutcomes := ag.ToolSuccesses + ag.ToolFailures; totalToolOutcomes > 0 {
		ag.ToolSuccessRate = floatPtr(float64(ag.ToolSuccesses) / float64(totalToolOutcomes))
	}
	if totalOps := inf.Requests + ag.ToolInvocations; totalOps > 0 {
		ag.RetryRate = floatPtr(float64(ag.RetryCount) / float64(totalOps))
	}

	hw := sampleHardware(residency, ag.State != "idle")

	// EVR Cost Operations (EVR-CO)
	totalKWh := (activeWatts / 1000.0) * (totalActiveMS / 3_600_000.0)
	totalUSD := totalKWh * rateUSD
	wastedKWh := (activeWatts / 1000.0) * (failedActiveMS / 3_600_000.0)
	wastedUSD := wastedKWh * rateUSD
	curWatts := idleWatts
	if hw.PowerDrawWatts != nil {
		curWatts = *hw.PowerDrawWatts
	}
	cost := CostMetrics{
		ElectricityRateUSDPerKWh: rateUSD,
		MeasurementMode:          costMode,
		ActiveWattsAssumed:       activeWatts,
		IdleWattsAssumed:         idleWatts,
		CurrentHourlyUSD:         math.Round(((curWatts/1000.0)*rateUSD)*100000) / 100000,
		TotalEnergyKWh:           math.Round(totalKWh*1e8) / 1e8,
		TotalElectricityUSD:      math.Round(totalUSD*1e8) / 1e8,
		WastedFailedUSD:          math.Round(wastedUSD*1e8) / 1e8,
	}
	if completedOps > 0 {
		v := math.Round((totalUSD/float64(completedOps))*1e8) / 1e8
		cost.CostPerCompletedOpUSD = &v
	}

	// Optional Hardware Depreciation / TCO accounting block (kept strictly separate from electricity cost).
	if purchaseUSD := envFloat("EVR_HARDWARE_PURCHASE_USD", 0); purchaseUSD > 0 {
		salvageUSD := envFloat("EVR_HARDWARE_SALVAGE_USD", 0)
		if salvageUSD > purchaseUSD {
			salvageUSD = purchaseUSD
		}
		lifespanYears := envFloat("EVR_HARDWARE_LIFESPAN_YEARS", 4.0)
		if lifespanYears <= 0 {
			lifespanYears = 4.0
		}
		dailyHours := envFloat("EVR_HARDWARE_DAILY_ACTIVE_HOURS", 8.0)
		if dailyHours <= 0 || dailyHours > 24.0 {
			dailyHours = 8.0
		}
		totalAmortizedHours := lifespanYears * 365.25 * dailyHours
		depHourly := (purchaseUSD - salvageUSD) / totalAmortizedHours
		activeHours := totalActiveMS / 3_600_000.0
		windowDep := depHourly * activeHours
		combinedHourly := ((curWatts / 1000.0) * rateUSD) + depHourly
		combinedWindow := totalUSD + windowDep
		tco := &HardwareTCOMetrics{
			Provenance:            "configured_tco",
			HardwarePurchaseUSD:   math.Round(purchaseUSD*100) / 100,
			SalvageUSD:            math.Round(salvageUSD*100) / 100,
			LifespanYears:         lifespanYears,
			DailyActiveHours:      dailyHours,
			DepreciationHourlyUSD: math.Round(depHourly*100000) / 100000,
			WindowDepreciationUSD: math.Round(windowDep*1e8) / 1e8,
			CombinedHourlyUSD:     math.Round(combinedHourly*100000) / 100000,
			CombinedWindowUSD:     math.Round(combinedWindow*1e8) / 1e8,
		}
		if completedOps > 0 {
			v := math.Round((combinedWindow/float64(completedOps))*1e8) / 1e8
			tco.CombinedCostPerCompletedOpUSD = &v
		}
		cost.HardwareTCO = tco
	}

	nodeID := strings.TrimSpace(os.Getenv("EVR_NODE_ID"))
	if nodeID == "" {
		nodeID = runtime.GOOS + "_" + runtime.GOARCH
	}

	return NumOpsSnapshot{
		SchemaVersion: "1.0.0",
		GeneratedAt:   now.Format(time.RFC3339),
		NodeID:        nodeID,
		Window:        window,
		Inference:     inf,
		Agent:         ag,
		Hardware:      hw,
		Cost:          cost,
	}
}

func (r *Router) buildNumOpsSnapshot(req *http.Request) NumOpsSnapshot {
	q := req.URL.Query()
	snap := computeNumOpsSnapshot(
		r.events.SnapshotEvents(),
		r.registry.ResidencyStats(),
		q.Get("window"),
		q.Get("model"),
		q.Get("agent"),
	)
	if r.scores != nil {
		s := r.scores.Summary()
		snap.Scores = &s
	}
	if r.outcomes != nil {
		if agg := r.outcomes.Aggregate(); agg != nil {
			if pt, ok := agg["per_task"].(AggregateBucket); ok && pt.Reliability != nil {
				snap.Reliability = pt.Reliability
			}
		}
	}
	return snap
}

func eventPathway(ev UnifiedEvent) string {
	if ev.Metadata != nil {
		if p, ok := ev.Metadata["pathway"].(string); ok && strings.TrimSpace(p) != "" {
			return strings.TrimSpace(p)
		}
		if rule, ok := ev.Metadata["fastpath_rule"].(string); ok && strings.TrimSpace(rule) != "" {
			if rule == "locked_fact" || rule == "promoted_rule" {
				return "L0_rule"
			}
			return "L1_deterministic"
		}
		if hit, ok := ev.Metadata["cache_hit"].(bool); ok && hit {
			return "L0_cache"
		}
	}
	return "L5_neural"
}

func isAvoidedPathway(pathway string) bool {
	return strings.HasPrefix(pathway, "L0_") || strings.HasPrefix(pathway, "L1_")
}

func (r *Router) numOpsSnapshot(w http.ResponseWriter, req *http.Request) {
	writeJSON(w, http.StatusOK, r.buildNumOpsSnapshot(req))
}

func computeHealthState(snap NumOpsSnapshot, draining bool) string {
	if draining {
		return "draining"
	}
	if snap.Inference.Requests >= 5 && float64(snap.Agent.FailureCount)/float64(snap.Inference.Requests) >= 0.25 {
		return "degraded"
	}
	if snap.Hardware.RAMPercent != nil && *snap.Hardware.RAMPercent >= 85.0 {
		return "constrained"
	}
	return "normal"
}

func (r *Router) telemetrySummary(w http.ResponseWriter, req *http.Request) {
	snap := r.buildNumOpsSnapshot(req)
	total := snap.Inference.AvoidedRequests + snap.Inference.NeuralRequests
	writeJSON(w, http.StatusOK, map[string]any{
		"schema_version": "1.0",
		"generated_at":   snap.GeneratedAt,
		"window":         snap.Window,
		"agent":          strings.TrimSpace(req.URL.Query().Get("agent")),
		"health_state":   computeHealthState(snap, os.Getenv("EVR_DRAINING") == "1"),
		"nia": map[string]any{
			"avoided_requests": snap.Inference.AvoidedRequests,
			"neural_requests":  snap.Inference.NeuralRequests,
			"total_requests":   total,
			"nia_rate":         snap.Inference.NIARate,
			"by_pathway":       snap.Inference.ByPathway,
		},
		"avg_ttft_ms": snap.Inference.AvgTTFTMS,
		"avg_itl_ms":  snap.Inference.AvgITLMS,
		"by_model":    snap.Inference.ByModel,
		"reliability": snap.Reliability,
		"scores":      snap.Scores,
	})
}

// numOpsStream streams live NumOpsSnapshot frames over Server-Sent Events (SSE)
// so claw and spark floating HUDs stay auto-connected and continuously updated.
func (r *Router) numOpsStream(w http.ResponseWriter, req *http.Request) {
	intervalMS := 1500
	if raw := strings.TrimSpace(req.URL.Query().Get("interval_ms")); raw != "" {
		if v, err := strconv.Atoi(raw); err == nil {
			if v < 500 {
				v = 500
			}
			if v > 10000 {
				v = 10000
			}
			intervalMS = v
		}
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)
	flusher, _ := w.(http.Flusher)

	emit := func() bool {
		snap := r.buildNumOpsSnapshot(req)
		data, err := json.Marshal(snap)
		if err != nil {
			return false
		}
		if _, err := fmt.Fprintf(w, "event: numops\ndata: %s\n\n", data); err != nil {
			return false
		}
		if flusher != nil {
			flusher.Flush()
		}
		return true
	}

	if !emit() {
		return
	}
	ticker := time.NewTicker(time.Duration(intervalMS) * time.Millisecond)
	defer ticker.Stop()
	for {
		select {
		case <-req.Context().Done():
			return
		case <-ticker.C:
			if !emit() {
				return
			}
		}
	}
}
