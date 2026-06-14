# Sample final report (sanitized)

**Session:** `26707ba881e0` · **Audio:** `1_2021-06-14_21_26_23.wav` (~13 min)  
**Whisper:** `large-v2` · **Gold:** `local_1_2021-06-14_21_26_23` (human reviewed)

> Metrics-only example for GitHub. Full transcript omitted. Run the webapp locally to reproduce.

---

## Takeaway

Cached transcript (large-v2) — original ASR ~1,238s, **this session ~31s** (orchestration 26s).  
**LangGraph** was fastest. ASR WER vs gold: **9.8%**.

---

## Timing

| Phase | Duration |
|-------|----------|
| ASR (original, cached) | 20m 38s |
| ASR this session | ~0.1s (cache load) |
| Orchestration (all 3) | 26.34s |
| **Session wall** | **30.73s** |

Whisper dominated the **first** run; re-runs compare agents in ~30 seconds.

---

## ASR & gold

| Field | Value |
|-------|-------|
| Transcript | 9,723 chars · `file_cache` |
| WER vs gold | **9.8%** (166 / 1,694 ref words) |
| Entity F1 (best) | 100% · AutoGen |

---

## Framework comparison

| Metric | AutoGen | LangGraph | CrewAI |
|--------|---------|-----------|--------|
| Status | OK | OK | OK |
| Time (orchestration) | 4.21s | **2.65s** | 19.48s |
| Validation errors | 0 | 0 | 0 |
| Symptoms | 4 | 4 | 4 |
| Entity F1 | 100% | 100% | 80% |
| Evidence linked | 4/4 | 4/4 | 3/4 |
| Supervisor review | REQUIRED | REQUIRED | REQUIRED |
| Safety check | PASS | PASS | PASS |

**Winners:** speed → LangGraph · reliability/adaptability/extraction → AutoGen

---

## Risk assessment (all three agreed)

- **Ideation:** active  
- **Plan:** yes · **Intent:** no · **Means:** yes  
- **Supervisor review:** required  

Example evidence span (AutoGen/LangGraph):

> σκέψεις αυτοκτονίας → *"Θα ήθελα να φύγω από αυτή τη ζωή…"*

---

## Clinical differences worth noting

| Field | AutoGen / LangGraph | CrewAI |
|-------|---------------------|--------|
| Diagnoses | — | F32.9 (verify — may not be in transcript) |
| Extra symptom | — | κοινωνικός περίγυρος (no evidence match) |

This is why the side-by-side report + rule-based safety layer matter.

---

## Reproduce

```bash
python app.py
# Upload 1_2021-06-14_21_26_23.wav · run all frameworks · Report tab
```

See [session-demo-metrics.json](./session-demo-metrics.json) for machine-readable numbers.

---

**DRAFT CHART — HUMAN REVIEW ONLY** · Not for clinical deployment.
