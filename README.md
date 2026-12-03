# PropVal Analytics — MLOps Assignment 03

End-to-end ML pipeline orchestration (Apache Airflow + Astro), local model serving
(FastAPI + Streamlit), and AWS Free Tier deployment (SageMaker AI, EC2, Lambda) for
California median house value estimation.

* **Dataset:** `sklearn.datasets.fetch_california_housing` (20,640 rows, 8 numeric
  features, target `MedHouseVal` in $100k units)
* **Reproducibility:** `random_state=42` everywhere (splits, model init, SageMaker)
* **Champion v1.0:** Ridge baseline · **Promoted champion v2.0.0:** HistGradientBoostingRegressor

---

## 1. Repository layout

```
propval-mlops-a03/
├── dags/
│   ├── retrain_and_promote_pipeline.py   # DAG 1 — daily retrain + champion/challenger promotion
│   └── batch_scoring_pipeline.py         # DAG 2 — six-hourly batch scoring + monitoring stats
├── include/ml/
│   ├── __init__.py
│   ├── load_data.py                      # deterministic 60/20/10/10 CSV partitioning
│   ├── preprocess.py                     # schema + null + domain-range validation, preprocessor
│   ├── train.py                          # ridge / random_forest / hist_gb pipelines
│   └── evaluate.py                        # RMSE / MAE / R² + metrics.json
├── app/
│   ├── main.py                           # FastAPI service (6 endpoints, lifespan, reload)
│   ├── schemas.py                        # Pydantic v2 request/response models
│   └── config.py                         # environment-variable configuration
├── frontend/app.py                       # Streamlit slim card (HTTP only, port 8501)
├── client/test_client.py                 # automated endpoint verification client
├── aws/
│   ├── sagemaker_train.py                # SageMaker entry point + model_fn/input_fn/predict_fn/output_fn
│   ├── deploy_sagemaker.py               # managed training job + serverless endpoint deploy
│   ├── invoke_endpoint.py                # boto3 invocation + mandatory teardown
│   └── lambda_function.py                # stdlib-only Lambda validation/proxy layer
├── airflow/                              # Astro CLI project (Dockerfile, requirements, mounts)
├── scripts/                              # prerequisite + EC2 bootstrap helpers
├── data/.gitkeep                          # CSVs are generated, never committed
├── artifacts/.gitkeep                     # models/metrics/logs are generated, never committed
├── Dockerfile                            # lean non-root FastAPI image (python:3.11.9-slim)
├── requirements.txt                      # full dev/local pinned dependencies
├── requirements-api.txt                  # serving-only pinned dependencies (Docker image)
├── .dockerignore / .env.example / .gitignore
└── README.md
```

---

## 2. Local setup (fresh clone)

Requires **Python 3.11+**, **Docker Desktop (WSL 2 backend)** and the **Astro CLI**.

```bash
git clone <YOUR_PUBLIC_REPO_URL> propval-mlops-a03
cd propval-mlops-a03

python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env            # Windows: Copy-Item .env.example .env
```

### Milestone 0 — prerequisites (data + Champion v1.0)

```bash
python include/ml/load_data.py --output-dir data --seed 42

python include/ml/train.py \
    --data-path data/baseline_train.csv \
    --model-name ridge \
    --output-path artifacts/champion/model.joblib \
    --seed 42

python include/ml/evaluate.py \
    --model-path artifacts/champion/model.joblib \
    --eval-path data/eval_holdout.csv \
    --metrics-path artifacts/champion/metrics.json \
    --model-version 1.0.0 \
    --model-family Ridge \
    --seed 42
```

One-shot helpers: `bash scripts/run_prerequisites.sh` or
`powershell -File scripts/run_prerequisites.ps1`.

Expected output (deterministic with seed 42):

| Split                  | Rows   |
|------------------------|--------|
| `baseline_train.csv`   | 12,384 |
| `new_batch.csv`        | 4,128  |
| `eval_holdout.csv`     | 2,064  |
| `incoming_scoring.csv` | 2,064 (features only) |

`Evaluation [Ridge v1.0.0] -> RMSE: 0.7222 | MAE: 0.5281 | R2: 0.6165`

---

## 3. Milestone 1 — Airflow orchestration with Astro

The Astro project lives in `airflow/` and bind-mounts the repository root, so
`dags/`, `include/`, `data/` and `artifacts/` stay in one place.

```bash
cd airflow
astro dev init          # only on a fresh clone; keeps the provided Dockerfile/requirements
astro dev start         # builds the image and starts the local Airflow stack
```

Airflow UI: <http://localhost:8080> (default Astro login `admin` / `admin`) — confirm
**zero DAG import errors**. Stop later with `astro dev stop` (or `astro dev kill`).

> On the machine this was built on, port 8080 is occupied by Oracle XML DB, so the
> project is configured with `astro config set webserver.port 8081` and the UI is at
> <http://localhost:8081>. Remove `webserver.port` from `airflow/.astro/config.yaml`
> to go back to the default 8080.

> If you prefer Astro at the repository root instead, run `astro dev init` in the root
> and rename this backend image to `Dockerfile.api` — the FastAPI image is built with
> `docker build -f Dockerfile .` either way.

### DAG 1 — `retrain_and_promote_pipeline` (`@daily`, `retries=2`, `catchup=False`)

```
ingest_and_validate_data
  ├─ train_model_a (RandomForestRegressor) → evaluate_model_a ┐
  └─ train_model_b (HistGradientBoosting)  → evaluate_model_b ┤
                                       decide_promotion (@task.branch)
                                   promote_challenger / keep_current_champion
                                       → log_pipeline_summary
                                         (TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
```

* merges `baseline_train.csv` + `new_batch.csv` (16,512 rows), asserts the 8 features
  and `MedHouseVal` are present with zero nulls, plus domain-range checks
* trains both candidates in parallel with `random_state=42` (≈6 s and ≈3 s on a laptop CPU)
* XComs carry only small dicts (metrics + artifact paths) — never DataFrames or models
* promotion gate: **held-out R² ≥ 0.78 AND ΔR² ≥ 0.005** over the current champion
* on promotion: archives the old champion to `artifacts/archive/v<old_version>/`, copies the
  winner to `artifacts/champion/model.joblib`, and writes `metrics.json` with a bumped
  semantic version (`1.0.0 → 2.0.0`)

Trigger it from the UI, or:

```bash
cd airflow
astro dev run dags trigger retrain_and_promote_pipeline
```

### DAG 2 — `batch_scoring_pipeline` (`0 */6 * * *`, `retries=2`, `catchup=False`)

```
check_inputs_and_model → run_batch_inference ─┬→ save_batch_predictions
                                              └→ compute_monitoring_stats   (fan-out)
```

* pre-flight guard: champion model, champion metadata and `data/incoming_scoring.csv`
  must all exist and pass schema/range checks
* scores all 2,064 incoming records with the active champion
* `save_batch_predictions` → `artifacts/predictions/batch_<run_id>.csv`
* `compute_monitoring_stats` → `artifacts/batch_stats.json` (`record_count`,
  `mean_prediction`, `min_prediction`, `max_prediction`, `extreme_prediction_count`
  for predictions `< 0.5` or `> 5.0`, `model_version`, `generated_at`) — consumed by `GET /stats`

```bash
cd airflow
astro dev run dags trigger batch_scoring_pipeline
```

### Failure and retry recovery (report evidence (d))

```bash
# 1. break the input so the pre-flight guard fails
mv data/incoming_scoring.csv data/incoming_scoring.csv.bak

# 2. trigger the DAG and watch check_inputs_and_model fail and use its 2 retries
cd airflow && astro dev run dags trigger batch_scoring_pipeline
#    (Airflow UI → batch_scoring_pipeline → failed task → Logs:
#     "FileNotFoundError: Pre-flight check failed, missing required file(s): [...]")

# 3. restore the file and run a clean recovery
cd .. && mv data/incoming_scoring.csv.bak data/incoming_scoring.csv
cd airflow && astro dev run dags trigger batch_scoring_pipeline
```

---

## 4. Milestone 2 — FastAPI serving, frontend, client, container

### Start the backend

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Swagger UI: <http://127.0.0.1:8000/docs>

| Endpoint          | Method | Purpose |
|-------------------|--------|---------|
| `/health`         | GET    | `{"status":"ok","model_loaded":true,"model_version":"..."}` |
| `/predict`        | POST   | single record → `predicted_median_value`, `model_version`, `latency_ms`, `inference_source` |
| `/predict/batch`  | POST   | `{"records":[...]}` (1–50) → predictions + `count/mean/min/max` summary |
| `/model/info`     | GET    | champion version, family, feature names, RMSE/MAE/R², promotion timestamp |
| `/stats`          | GET    | predictions served + mean latency (from the audit log) and latest Airflow batch summary |
| `/model/reload`   | POST   | hot-swaps `artifacts/champion/*` in memory, returns previous → new version |

Implementation notes: model + metadata are loaded once in the FastAPI **lifespan**
context (fail fast with a clear error when the artifact is missing); Pydantic v2 enforces
realistic bounds (`MedInc > 0`, `HouseAge ≥ 0`, `AveRooms > 0`, `Population > 0`,
`Latitude ∈ [32.0, 42.5]`, `Longitude ∈ [-125.0, -114.0]`, `extra="forbid"`) so malformed
input returns **HTTP 422**; `/predict` and `/predict/batch` append an audit line to
`artifacts/prediction_log.jsonl` through **BackgroundTasks**, off the response path.

Single prediction example:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"MedInc":8.3252,"HouseAge":41.0,"AveRooms":6.9841,"AveBedrms":1.0238,"Population":322.0,"AveOccup":2.5556,"Latitude":37.88,"Longitude":-122.23}'
# {"predicted_median_value":4.4332,"model_version":"2.0.0","latency_ms":17.4,"inference_source":"local"}
```

Sample payload generator:

```bash
python -c "from sklearn.datasets import fetch_california_housing; import json; d=fetch_california_housing(); print(json.dumps(dict(zip(d.feature_names, map(float, d.data[0])))))"
```

### Start the slim frontend (separate terminal)

```bash
streamlit run frontend/app.py --server.port 8501
```

<http://localhost:8501> — 8 numeric inputs + **Predict**, a live **Model & Batch Stats**
card (`GET /model/info` + `GET /stats`), and a **Reload Champion Model** button
(`POST /model/reload`). The frontend talks to `API_BASE_URL` over HTTP only and never
imports `joblib`.

Four manual tests to capture: (a) valid prediction, (b) out-of-range input → 422,
(c) stats card showing the request counter and Airflow batch summary updating,
(d) reload confirmation.

### Automated client verification

```bash
python client/test_client.py                                   # local
python client/test_client.py --base-url http://<EC2_PUBLIC_IP>:8000   # cloud
python client/test_client.py --verbose                         # full JSON bodies
```

Verified locally — 9/9 checks pass (`/health`, `/model/info`, 3 valid `/predict`,
1 invalid `/predict` → 422, `/predict/batch` with 3 records, `/stats`, `/model/reload`).

### Docker image (lean, non-root, pinned base)

```bash
docker build -t propval-api:latest .
docker run --rm -p 8000:8000 --name propval-api propval-api:latest

curl -s http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"MedInc":8.3252,"HouseAge":41.0,"AveRooms":6.9841,"AveBedrms":1.0238,"Population":322.0,"AveOccup":2.5556,"Latitude":37.88,"Longitude":-122.23}'
```

Base image `python:3.11.9-slim`, runs as UID 10001 (`propval`), installs only
`requirements-api.txt`, and ships `app/`, `include/` and `artifacts/champion/`.

Verified locally — image size **185 MB**, `id` inside the container reports
`uid=10001(propval)`, and the container served:

```
{"status":"ok","model_loaded":true,"model_version":"2.0.0"}
{"predicted_median_value":4.4332,"model_version":"2.0.0","latency_ms":83.9658,"inference_source":"local"}
```

---

## 5. Milestone 3 — AWS Free Tier deployment

### 5.1 SageMaker AI — managed training + serverless inference

`aws/sagemaker_train.py` doubles as the training entry point and the inference handler
set (`model_fn`, `input_fn`, `predict_fn`, `output_fn`).

```bash
# from a SageMaker Studio/Notebook terminal (ml.t3.medium Free Tier instance)
pip install -r requirements.txt
python aws/deploy_sagemaker.py --endpoint-name propval-serverless \
    --model-name hist_gb --memory 2048 --max-concurrency 2

# verify with boto3 (cold + warm latencies for Table 3)
python aws/invoke_endpoint.py --endpoint-name propval-serverless --region us-east-1
```

The deploy script uploads the CSV channels to the default session bucket, runs a short
managed Training Job to produce `model.tar.gz`, then deploys a **Serverless Inference
Endpoint** (2048 MB, max concurrency 2 → scales to zero when idle).

### 5.2 EC2 — containerized FastAPI

1. Launch a **Free Tier Ubuntu 24.04 LTS `t3.micro`** instance and create a key pair.
2. Security group inbound rules: **TCP 22** restricted to your IP, **TCP 8000** for the API.
3. Attach an IAM role with `sagemaker:InvokeEndpoint` (never hardcode keys).

```bash
ssh -i propval-key.pem ubuntu@<EC2_PUBLIC_IP>
git clone <YOUR_PUBLIC_REPO_URL> propval-mlops-a03 && cd propval-mlops-a03

# train the champion artifact on the instance (or scp artifacts/champion/ up)
pip install -r requirements-api.txt
bash scripts/run_prerequisites.sh

chmod +x scripts/ec2_bootstrap.sh && ./scripts/ec2_bootstrap.sh
```

Switch `/predict` to the SageMaker endpoint (keeping local mode as a fallback):

```bash
docker rm -f propval-api
docker run -d --name propval-api -p 8000:8000 \
  -e INFERENCE_MODE=sagemaker \
  -e SAGEMAKER_ENDPOINT_NAME=propval-serverless \
  -e AWS_REGION=us-east-1 \
  propval-api:latest
```

Responses then report `"inference_source": "sagemaker"`. Verify from your laptop:

```bash
# browser: http://<EC2_PUBLIC_IP>:8000/docs
python client/test_client.py --base-url http://<EC2_PUBLIC_IP>:8000
```

### 5.3 Lambda — serverless validation proxy

`aws/lambda_function.py` uses only the standard library (`urllib.request`, `json`, `time`),
so no dependency layer is needed. Runtime: **Python 3.12/3.13**.

```bash
cd aws && zip lambda_function.zip lambda_function.py && cd ..

aws lambda create-function --function-name propval-proxy \
  --runtime python3.12 --handler lambda_function.lambda_handler \
  --role <LAMBDA_EXEC_ROLE_ARN> --zip-file fileb://aws/lambda_function.zip \
  --environment "Variables={EC2_API_URL=http://<EC2_PUBLIC_IP>:8000}"

aws lambda create-function-url-config --function-name propval-proxy --auth-type NONE
```

Test both paths (capture the CloudWatch log group `/aws/lambda/propval-proxy`):

```bash
# valid request
curl -X POST <FUNCTION_URL> -H "Content-Type: application/json" \
  -d '{"MedInc":8.3252,"HouseAge":41.0,"AveRooms":6.9841,"AveBedrms":1.0238,"Population":322.0,"AveOccup":2.5556,"Latitude":37.88,"Longitude":-122.23}'

# invalid request (Population missing) -> HTTP 400 with missing_fields
curl -X POST <FUNCTION_URL> -H "Content-Type: application/json" \
  -d '{"MedInc":8.3252,"HouseAge":41.0,"AveRooms":6.9841,"AveBedrms":1.0238,"AveOccup":2.5556,"Latitude":37.88,"Longitude":-122.23}'
```

### 5.4 Mandatory cost teardown

```bash
python aws/invoke_endpoint.py --endpoint-name propval-serverless --delete
aws lambda delete-function-url-config --function-name propval-proxy
aws lambda delete-function --function-name propval-proxy
aws ec2 terminate-instances --instance-ids <INSTANCE_ID>      # or stop-instances
```

Then confirm zero active billable resources in the console (SageMaker → Endpoints empty,
EC2 instance stopped/terminated, Lambda Function URL removed) and screenshot it.

---

## 6. Measured results

Screenshots for the report live in `docs/screenshots/`, indexed by task in
[`docs/EVIDENCE.md`](docs/EVIDENCE.md); `scripts/capture_terminal.ps1` and
`scripts/cdp_shot.py` reproduce them.

### Table 1 — Model candidate evaluation and promotion benchmark

| Model | RMSE | MAE | R² | Promotion decision |
|-------|------|-----|-----|--------------------|
| Champion v1.0 (Ridge baseline, 12,384 rows) | 0.7222 | 0.5281 | 0.6165 | Baseline champion |
| Model A — RandomForestRegressor (16,512 rows) | 0.4859 | 0.3205 | 0.8264 | Challenger — passes gate, not best |
| Model B — HistGradientBoostingRegressor (16,512 rows) | 0.4475 | 0.2939 | **0.8528** | **Promoted → v2.0.0** (R² ≥ 0.78, ΔR² = 0.2363 ≥ 0.005) |

Evaluated on `data/eval_holdout.csv` (2,064 rows, never used for training). These numbers
come from a real `retrain_and_promote_pipeline` run in Astro Airflow (run
`manual__2026-12-03T18:08:56`, 42.7 s end to end): `decide_promotion` branched to
`promote_challenger`, v1.0.0 was archived to `artifacts/archive/v1.0.0/` and
`artifacts/champion/metrics.json` was rewritten as v2.0.0.
Candidate training time inside the container: Model A 18.9 s, Model B 19.4 s
(5.6 s / 3.1 s on the host) — well under the two-minute budget.

### Table 2 — FastAPI endpoint verification matrix (local, `client/test_client.py`)

| Endpoint | Method | Test case | Expected | Actual | Latency (ms) |
|----------|--------|-----------|----------|--------|--------------|
| `/health` | GET | Server readiness and active model | 200 OK | 200 | 12.26 |
| `/model/info` | GET | Champion metadata and R² | 200 OK | 200 | 9.31 |
| `/predict` | POST | Valid single record (Bay Area) | 200 OK | 200 | 171.73 (first/cold) |
| `/predict` | POST | Valid single record (Central Valley) | 200 OK | 200 | 18.39 |
| `/predict` | POST | Valid single record (SoCal coastal) | 200 OK | 200 | 16.66 |
| `/predict` | POST | Invalid (`MedInc=-3`, `Population` missing) | 422 | 422 | 6.12 |
| `/predict/batch` | POST | Valid 3-record payload | 200 OK | 200 | 17.51 |
| `/stats` | GET | Serving stats + Airflow batch summary | 200 OK | 200 | 32.15 |
| `/model/reload` | POST | Hot reload of champion artifact | 200 OK | 200 | 98.33 |

9/9 checks passed, mean latency 42.50 ms. Reload verified live: `2.0.0 → 2.1.0 → 2.0.0`
without restarting Uvicorn.

### Table 3 — End-to-end latency comparison (fill in with your own AWS runs)

| Deployment path | Cold/first request (ms) | Warm request (ms) | Observed behaviour |
|-----------------|-------------------------|-------------------|--------------------|
| Local FastAPI | 171.73 | 16.6–18.4 | In-process joblib; first call pays NumPy/BLAS warm-up |
| EC2 FastAPI (local mode) | _your value_ | _your value_ | Adds public-internet RTT to the instance |
| EC2 FastAPI → SageMaker Serverless | _your value_ | _your value_ | Endpoint cold start on first call, then warm |
| Lambda Function URL → EC2 | _your value_ | _your value_ | Lambda init + validation on top of the EC2 round trip |

### Written analysis (≤150 words)

**(a) Local FastAPI vs SageMaker Serverless from EC2.** Serving in-process is fastest and
simplest: predictions take single-digit to ~20 ms with no network hop, but capacity is
capped by one instance and the model ships inside the image, so every retrain means a
rebuild. Routing to a SageMaker Serverless Endpoint adds a network hop and a noticeable
cold start after idle periods, yet it scales concurrency automatically, bills only per
invocation, scales to zero, and decouples model updates from the API deployment.

**(b) Why Lambda as a proxy, not a trainer.** Lambda is ideal for cheap, bursty,
stateless work: schema validation, auth, and request shaping run in milliseconds with no
idle cost. Packaging scikit-learn, NumPy and a model into Lambda means large layers,
slower cold starts, a 10 GB/15-minute ceiling, and no persistent CPU for training — work
that belongs on EC2 or managed SageMaker instances instead.

---

## 7. Commands quick reference

```bash
bash scripts/run_prerequisites.sh                              # data + Champion v1.0
cd airflow && astro dev start                                  # Airflow at :8080
astro dev run dags trigger retrain_and_promote_pipeline        # DAG 1
astro dev run dags trigger batch_scoring_pipeline              # DAG 2
uvicorn app.main:app --host 0.0.0.0 --port 8000                # API at :8000
streamlit run frontend/app.py --server.port 8501               # frontend at :8501
python client/test_client.py                                   # automated checks
docker build -t propval-api:latest . && docker run --rm -p 8000:8000 propval-api:latest
python aws/deploy_sagemaker.py --endpoint-name propval-serverless
python aws/invoke_endpoint.py --endpoint-name propval-serverless --delete
```

## 8. Ground rules honoured

* every Python dependency pinned (`requirements.txt`, `requirements-api.txt`); Docker base
  pinned to `python:3.11.9-slim` (no `latest`)
* `random_state=42` for all splits and stochastic model initialisations
* `.env`, AWS keys, `.pem` files, raw CSVs and model binaries are git-ignored
* `frontend/app.py` only speaks HTTP to FastAPI — it never imports `joblib`
* all AWS resources stay in Free Tier and are torn down after verification
