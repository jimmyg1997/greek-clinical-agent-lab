# AGENTS.md — Greek Clinical Agent Lab

Agent roles, orchestration patterns, and when to pick each framework.

---

## Shared pipeline contract

Every framework receives the **same frozen transcript** (ASR-first). No framework runs its own Whisper in fair-compare mode.

```
ensure_frozen_transcript() → transcript text
    → framework-specific extraction
    → finalize_clinical_report()  (shared enrichment)
    → validate + markdown export
```

Shared modules: `utils.py`, `clinical_enrichment.py`, `schemas.py`, `transcript_store.py`.

---

## AutoGen — Actor model

**File:** `pipelines/autogen_pipeline.py`  
**Runtime:** `runtime/actor_runtime.py` (stdlib, AutoGen v0.4-style)

### Agents

| Agent | Role |
|-------|------|
| **Orchestrator** | Starts pipeline, collects results |
| **DataEngineerAgent** | Audio preprocess + transcript (uses frozen text in fair mode) |
| **ClinicalReviewerAgent** | GPT JSON extraction → symptoms, notes |
| **RiskAssessorAgent** | Rule-based only — no LLM for risk scores |

### Message flow

```
orchestrator → process_audio → data_engineer
data_engineer → transcript_ready → clinical_reviewer
clinical_reviewer → review_done → risk_assessor
risk_assessor → pipeline_complete → orchestrator
```

### When to use

- Learning **actor isolation** and message traces  
- Adding custom recovery / DLQ policies  
- Extending with more specialized actors  

### Trade-offs

- Actor trace can feel “after the fact” in UI  
- ~2× LangGraph latency in our benchmark  

---

## LangGraph — State machine

**File:** `pipelines/langgraph_pipeline.py`

### Nodes

```
transcribe → linguistics_qa → extract → enrich_validate → format
```

| Node | Purpose |
|------|---------|
| `transcribe` | Load frozen transcript path |
| `linguistics_qa` | ASR quality warnings (Greek) |
| `extract` | GPT structured extraction |
| `enrich_validate` | Risk + evidence + safety rules |
| `format` | Markdown + JSON report |

### When to use

- **Production guardrails** — explicit retry on schema failure  
- Fastest orchestration in our tests (~2–5s)  
- Observable state for compliance audits  

### Trade-offs

- Less role-play readability than CrewAI  
- Graph must be maintained as requirements grow  

---

## CrewAI — Medical board

**File:** `pipelines/crewai_pipeline.py`

### Agents (4 roles, sequential)

| Agent | Role |
|-------|------|
| **Greek Medical Translator** | Terminology fidelity |
| **Clinical Informatician** | Structured JSON extraction |
| **Risk Documentation Officer** | Draft risk narrative (validated by rules after) |
| **Chief Medical Editor** | Final report polish |

### Process

`Process.sequential` — each agent completes before the next. Explains **~7× slower** than LangGraph on the same transcript.

### When to use

- Demos where **human-readable roles** matter  
- Teaching multi-agent product design  
- Prototyping “committee” workflows  

### Trade-offs

- Highest hallucination risk (e.g. ICD codes) — always run `validate_clinical`  
- Slowest; evidence linking may miss symptoms (3/4 vs 4/4 in sample run)  

---

## Clinical enrichment (not an LLM agent)

**File:** `clinical_enrichment.py`

Rule-based layer applied to **all** frameworks:

- `assess_risk()` — ideation tier, plan/intent/means, protective factors  
- `link_symptom_evidence()` — transcript substring match  
- `run_safety_check()` — hallucination flags for meds/vitals/diagnoses  
- `sanitize_report_against_transcript()` — strip unsupported fields  
- `deidentify_text()` — export-safe redaction  

**Principle:** LLM proposes structure; **rules decide escalation**.

---

## Adding a fourth framework

1. Implement `run_<name>_pipeline(audio_path, work_dir) -> PipelineResult` in `pipelines/`  
2. Register in `app.py` → `RUNNERS`, `FRAMEWORK_STEPS`  
3. Add flow nodes in `static/js/flows.js`  
4. Call `finalize_clinical_report()` before return  
5. Document agent roles in this file  

---

## Related docs

- [COMPARISON.md](COMPARISON.md) — benchmark methodology  
- [examples/sample-final-report.md](examples/sample-final-report.md) — sample output  
- [docs/ETHICS.md](docs/ETHICS.md) — limitations and crisis resources  
