# Ethics & limitations

## Purpose

This repository is an **AI engineering lab** for comparing agent orchestration frameworks on Greek mental-health **helpline-style** audio. It is designed for:

- Researchers and engineers learning AutoGen / LangGraph / CrewAI  
- Discussions about **safe patterns** for clinical NLP (evidence spans, rule-based escalation)  
- Benchmarking ASR + extraction on anonymized or simulated training material  

It is **not** a medical device, diagnostic tool, or crisis intervention system.

---

## What this system does NOT do

- **No auto-dial** — never calls 1018, 112, or any helpline  
- **No auto-alert** — no supervisor paging, no SMS to contacts  
- **No clinical decision** — risk flags are rule-based drafts for human review  
- **No PHI storage hardening** — no HIPAA/GDPR certification, no audit trail for production  
- **No emergency routing** — if someone is in crisis, they must use real services  

---

## Data handling

- **Default:** audio transcribed locally (faster-whisper); only **text** sent to OpenAI for extraction  
- **Uploads** stay in `work/` (gitignored) — delete after experiments  
- **Public examples** in `examples/` contain **metrics only**, not full transcripts  
- Do not commit real patient recordings or identifiable content  

---

## Human review requirement

All outputs are marked **DRAFT CHART — HUMAN REVIEW ONLY**. A qualified counselor or clinician must verify every field against source audio before any downstream use.

---

## Crisis resources (Greece)

- **ΚΛΙΜΑΚΑ:** 1018 (24/7 suicide prevention)  
- **ΕΚΑΒ:** 112  

---

## Responsible publication

If you fork this repo:

1. Keep the disclaimer visible in README and UI  
2. Do not claim clinical accuracy without independent validation  
3. Cite the fair-benchmark design (shared ASR, frozen transcript) when comparing frameworks  
4. Separate **research gold data** from the public repo if it contains sensitive material  

---

## Contact

For collaboration on safe clinical NLP research, open a GitHub issue or reach out via your portfolio/research page.
