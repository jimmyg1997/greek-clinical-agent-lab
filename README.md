# Greek Clinical Agent Lab

**Fair comparison of AutoGen, LangGraph, and CrewAI on Greek mental-health helpline audio** — with local Whisper, rule-based clinical safety, and a live web dashboard.

> Educational research prototype. **Not for clinical deployment.** No auto-dial, no auto-alert, no HIPAA/GDPR hardening.

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](requirements-webapp.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Why this repo exists

Most “agent framework” demos compare apples to oranges: different prompts, different ASR runs, no gold benchmark, no safety layer. This project is a **controlled lab**:

1. **ASR-first** — one local Whisper run → frozen transcript shared by all frameworks  
2. **Same Greek clip** — helpline-style dialogue (ΚΛΙΜΑΚΑ domain)  
3. **Measured** — WER vs human-reviewed gold, entity F1, orchestration time  
4. **Clinical guardrails** — rule-based risk flags, evidence spans, hallucination checks (not LLM “gut feel”)

Explore **agent orchestration patterns** where mistakes matter — without pretending this is a medical device.

---

## Architecture

```
upload audio
    │
    ▼
┌─────────────────────────────────────┐
│  Local Whisper (faster-whisper)     │  ← once per clip, cached
│  Greek ASR · CPU/GPU auto           │
└─────────────────────────────────────┘
    │ frozen_transcript.json
    ├──────────────┬──────────────┐
    ▼              ▼              ▼
 AutoGen       LangGraph        CrewAI
 (actors)      (state graph)    (4-role crew)
    │              │              │
    └──────────────┴──────────────┘
                   ▼
        clinical_enrichment (rules)
        risk · evidence · de-id · safety
                   ▼
           Final report (web + JSON/MD)
```

See **[AGENTS.md](AGENTS.md)** for per-framework agent roles and design trade-offs.

---

## Example results

Session on `1_2021-06-14_21_26_23.wav` (~13 min Greek helpline audio):

| Metric | Value |
|--------|-------|
| Whisper | `large-v2` · WER **9.8%** vs human gold |
| LangGraph orchestration | **~2.7s** (fastest) |
| AutoGen orchestration | ~4.2s · best extraction |
| CrewAI orchestration | ~19s · 4 sequential agent roles |
| Risk flags | Active ideation + plan → supervisor review (all 3 agree) |

Full write-up: [`examples/sample-final-report.md`](examples/sample-final-report.md) · metrics JSON: [`examples/session-demo-metrics.json`](examples/session-demo-metrics.json)

---

## Quick start

```bash
git clone https://github.com/jimmyg1997/greek-clinical-agent-lab.git
cd greek-clinical-agent-lab

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-webapp.txt

cp .env.example .env
# OPENAI_API_KEY=sk-...   (text extraction only; audio stays local)

brew install ffmpeg   # optional, for odd audio formats

python app.py
# → http://127.0.0.1:8765
```

1. Upload audio on **Overview**  
2. Pick Whisper model (default `large-v2` for Greek)  
3. Run all three frameworks → open **Report** tab  

First Whisper run downloads weights (~3 GB for `large-v2`). Re-runs hit **transcript cache** (~30s for full comparison).

---

## Agent frameworks compared

| Framework | Pattern | Strengths | Watch-outs |
|-----------|---------|-----------|------------|
| **LangGraph** | Deterministic graph + validate/retry | Fastest, auditable state machine | Less “autonomous” agent feel |
| **AutoGen** | Actor runtime + message trace | Fault isolation, extensible | Slightly slower; trace UX |
| **CrewAI** | Role-based crew (4 agents) | Readable roles, good for demos | Slowest; verify ICD/diagnosis hallucinations |

Details: [AGENTS.md](AGENTS.md) · methodology: [COMPARISON.md](COMPARISON.md)

---

## Clinical safety layer (rule-based)

Not a replacement for clinicians. Adds **draft** documentation aids:

- **Risk assessment** — ideation / plan / intent / means (C-SSRS-style simplified)
- **Symptom evidence spans** — quote linked to transcript offset
- **Hallucination guard** — strip meds/vitals/diagnoses not in transcript
- **De-identification** on exports (phones, emails, names)

See `clinical_enrichment.py` and [docs/ETHICS.md](docs/ETHICS.md).

---

## Optional: Grafana + Prometheus

```bash
docker compose -f docker-compose.observability.yml up -d
```

Dashboard: **Greek Clinical Pipeline** — pipeline duration, Loguru logs via Loki.

---

## Gold benchmark (optional)

Point `GOLD_DATASET_ROOT` at a folder with human-reviewed references to compute WER. This repo ships **metrics-only examples**; full gold corpus lives in a separate research project.

---

## Project structure

```
app.py                  FastAPI + NDJSON streaming UI
pipelines/              autogen · langgraph · crewai
clinical_enrichment.py  Rule-based safety + risk
local_whisper.py        faster-whisper + GPU/CPU auto
final_report_builder.py Report tables for UI/export
static/                 Dashboard (flowcharts, report tab)
examples/               Sample metrics + report (no raw PHI)
runtime/                Vendored AutoGen-style actor runtime
tests/
```

---

## Contributing

Issues and PRs welcome — especially: new agent frameworks, better Greek ASR, safer clinical schemas, Colab/demo mode.

---

## Disclaimer

**DRAFT CHART — HUMAN REVIEW ONLY.** Built for AI engineering education and agent-framework research on anonymized/simulated helpline-style audio. Not FDA/CE marked. Not for emergency use. If you or someone you know is in crisis, contact local emergency services or [ΚΛΙΜΑΚΑ 1018](https://www.klimaka.org.gr/) (Greece).

---

## Author

**Dimitrios Georgiou** — ML engineer · Greek NLP · mental-health tech research  

---

## License

MIT — see [LICENSE](LICENSE).
