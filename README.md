# Campus Fingerprints: group-level early-warning API

RK2 project, Machine Learning II (variant 8). Thesis: *labelling a student as at-risk can create the risk it predicts.*
Everything is reproducible from `notebook/campus_fingerprints.ipynb` (seed 42).

## Run locally
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload          # http://localhost:8000/docs
pytest -q                              # 10+ tests
```
## Run with Docker
```bash
docker build -t campus-fingerprints:1.0.0 .
docker run -p 8000:8000 campus-fingerprints:1.0.0
```
## API
* `GET /health` -> status, model version, minimum group size.
* `POST /predict` -> body `{"group_name": "...", "students": [ ...>= 10 activity profiles... ]}`; returns cluster distribution,
  mean risk, share above threshold. **Groups < 10 are refused (422). No individual output exists.**

## CI (GitHub Actions)
lint (ruff) -> tests (pytest) -> docker build -> container smoke test on `/health`.
*What CI does not check:* model quality, fairness and drift on new data (done by the monitoring job below).

## Monitoring runbook
| Signal | Threshold | Meaning | First action |
|---|---|---|---|
| PSI per feature | > 0.1 warn, > 0.2 alert | data drift | check logging/pipeline change first (e.g. new LMS), then data |
| KS test p-value | < 0.01 on several features | data drift (sensitive for big n) | read together with PSI, not alone |
| predicted vs observed at-risk rate | gap > 5 pp on a labelled cohort | concept drift | recalibrate / retrain, review fairness |
| fairness FPR gap (deprived vs rest) | CI excludes 0 and gap > 5 pp | bias regression | block release, apply group thresholds |

## Rollback plan
1. Every release is an immutable Docker image tagged with the model version (`campus-fingerprints:X.Y.Z`) and an MLflow run.
2. Models live in `models/<version>/`; the container reads `MODEL_DIR`.
3. **Trigger:** failed health check, PSI alert on ≥ 3 features caused by a bad model release, calibration gap > 5 pp, or fairness gate failure.
4. **Action (< 5 min):** redeploy the previous image tag (`docker run ... campus-fingerprints:<previous>`) or set
   `MODEL_DIR=models/<previous>` and restart. Verify `/health` shows the old version, then run the smoke tests.
5. Open an incident note: what drifted, which cohort was affected, whether any group-level report must be withdrawn.
6. Fix forward only after retraining passes tests, the fairness gate and a shadow run on the latest cohort.

## Ethics
See `MODEL_CARD.md`. Intended for **group-level resource planning only**.
