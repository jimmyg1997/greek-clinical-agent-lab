# Greek Clinical Audio — Framework Comparison (Fair Run)

**Session:** `ba92ac8a1f6d` · **Audio:** `1_2021-06-14_21_26_23.wav` (~13 min)  
**Clip ID:** `local_1_2021-06-14_21_26_23` · **Gold:** human-reviewed reference  
**Date:** 2026-06-12

---

## 1. Experimental design (what makes this valid)

Earlier runs were **not** comparable: each framework called Whisper separately (~7–11 min each), produced different transcript lengths, and AutoGen ran NER twice.

This run uses **ASR-first + frozen transcript**:

```
upload → Whisper large-v2 ONCE → frozen_transcript.json → AutoGen → LangGraph → CrewAI
                                              ↑
                                    same 9,723 chars for all
```

Evidence in logs: frameworks 2 and 3 log **`Cache hit — frozen transcript`**.

**Conclusion:** Timing differences below measure **orchestration + NER only**, not ASR.

---

## 2. ASR (shared layer, not per-framework)

| Metric | Value |
|--------|-------|
| Model | `large-v2` (CPU) |
| Wall time | ~1,238 s (~20.6 min) |
| Transcript | 9,723 chars · 1,685–1,694 words |
| **WER vs human gold** | **9.8%** (166 errors / 1,694 ref words) |

WER is good for spontaneous Greek helpline speech on CPU. Remaining errors are mostly homophones, inflection, and domain terms (e.g. opening line, drug names).

**Learning:** Upgrading Whisper helps all three frameworks equally. Parallelizing frameworks does **not** reduce ASR cost — one shared ASR stage does.

---

## 3. Orchestration results (fair)

| Framework | Elapsed | Success | Validation errors | Fix / retries |
|-----------|---------|---------|-------------------|---------------|
| **LangGraph** | **4.95 s** | ✓ | 0 | 0 |
| **AutoGen** | 10.52 s | ✓ | 0 | 0 |
| **CrewAI** | 15.15 s | ✓ | 0 | — |

**Total pipeline wall time:** ~22m 37s (dominated by Whisper) + ~31 s orchestration.

### Winners (automated UI scoring)

| Axis | Winner | Note |
|------|--------|------|
| Speed | LangGraph | ~2× faster than AutoGen, ~3× faster than CrewAI |
| Reliability | AutoGen | Tied on errors; wins tie-break |
| Adaptability | AutoGen | Misleading here — all had 0 fix attempts |

---

## 4. What each framework does well

### LangGraph — best for production guardrails

- **Pattern:** Deterministic graph `transcribe → extract → validate → format` with explicit retry on schema failure.
- **Pros:** Fastest, clearest flow in logs, single NER pass, validate node is easy to audit.
- **Cons:** Less “agent autonomy” — good for clinical pipelines where autonomy is a risk.
- **When to use:** Regulated paths, retry loops, observable state machines.

### AutoGen — best for learning actor messaging

- **Pattern:** Orchestrator → DataEngineer (audio) → ClinicalReviewer (NER); message trace (`m001`…`m004`).
- **Pros:** Teaches pub/sub actors, fault isolation, extensibility (add DLQ, more agents).
- **Cons:** Actor trace appears **after** NER in UI (batched emit); slightly slower than LangGraph.
- **When to use:** Multi-agent labs, async handoffs, custom recovery policies.

### CrewAI — best for role decomposition, watch hallucinations

- **Pattern:** 3-role “medical board” (translator → informatician → editor), ~15 s.
- **Pros:** Readable roles for non-engineers; sequential specialist narrative.
- **Cons:** On an **earlier unfair run** (separate ASR), CrewAI invented vitals, meds, and ICD codes not in the transcript. This fair run passed validation — still treat outputs as **untrusted until schema + source grounding**.
- **When to use:** Demos and prototyping; add strict validators before any clinical use.

---

## 5. Clinical NER (AutoGen example, frozen transcript)

Shared input → similar themes across frameworks:

| Field | AutoGen extraction |
|-------|-------------------|
| Symptoms | σκέψεις αυτοκτονίας, κατάθλιψη, περιθωριοποίηση, έλλειψη ευτυχίας, οικογενειακά, σύντροφος |
| Diagnoses | Κατάθλιψη |
| Medications | *(empty — correct)* |
| Vitals | *(empty — correct)* |

**Soft entity F1** (keyword overlap vs gold transcript): **F1 = 0.80** (P=1.0, R=0.67)  
Matched: `αυτοκτον`, `σκέψεις` · Gold also mentions `φαρμακ` (φαρμακευτική αγωγή) — NER did not surface as structured medication (correct: patient denied meds).

---

## 6. Architecture diagram

```mermaid
flowchart TB
  subgraph once [Once per upload]
    A[Audio WAV] --> B[Whisper large-v2]
    B --> C[frozen_transcript.json]
  end
  C --> D[AutoGen actors]
  C --> E[LangGraph graph]
  C --> F[CrewAI crew]
  D --> G[GPT NER]
  E --> G
  F --> G
  G --> H[Schema validate]
  H --> I[Markdown report]
```

---

## 7. Recommendations

| Goal | Choice |
|------|--------|
| Fastest, auditable clinical pipeline | **LangGraph** |
| Teaching multi-agent design | **AutoGen** |
| Role-based demos with human-readable steps | **CrewAI** + hard validation |
| Fair benchmarking | Always **freeze transcript** first |
| Greek helpline ASR | **large-v2** local; expect ~1.5× realtime on CPU |

---

## 8. Reproduce

```bash
cd phases/14-agent-engineering/14-autogen-actor-model/webapp
source .venv/bin/activate
python app.py
# → http://127.0.0.1:8765
# Upload 1_2021-06-14_21_26_23.wav, select large-v2, run all three
```

Gold reference:  
`suicide-prevention-meeting-transcipts-analysis/quality_analysis/data/references/local_1_2021-06-14_21_26_23.txt`

---

## 9. One-paragraph takeaway

**Whisper is the bottleneck; orchestration is cheap.** On identical Greek crisis-line audio with human gold (WER 9.8%), LangGraph delivered the same clinical JSON in **~5 seconds** with the cleanest control flow, AutoGen in **~11 seconds** with the best trace for learning actors, and CrewAI in **~15 seconds** with the richest role story but the highest hallucination risk without validators. For a real ΚΛΙΜΑΚΑ-style pipeline: **one local ASR stage, frozen transcript, LangGraph or AutoGen for NER, never trust CrewAI output without schema grounding.**
