# Examples

Sanitized outputs safe to commit publicly (no full transcripts, no local paths).

| File | Description |
|------|-------------|
| [session-demo-metrics.json](./session-demo-metrics.json) | Machine-readable benchmark from session `26707ba881e0` |
| [sample-final-report.md](./sample-final-report.md) | Human-readable report summary (same session) |

## Audio file

The demo clip `1_2021-06-14_21_26_23.wav` is **not** bundled in this repo (research / training material). To reproduce:

1. Use your own Greek clinical or helpline-style audio, **or**  
2. Link gold corpus separately via `GOLD_DATASET_ROOT` in `.env`  

## Screenshots (add before launch)

Place PNGs in `docs/screenshots/`:

- `overview-upload.png` — ASR model picker + upload  
- `report-comparison.png` — Framework comparison table  
- `report-risk.png` — Risk + evidence spans  

Then add to README:

```markdown
![Report tab](docs/screenshots/report-comparison.png)
```
