# Report evidence index

Screenshots in `docs/screenshots/`, captured on this machine against the running
services. Drop them into `MLOps_A03_RollNumber.pdf` under the task headings below.

How they were captured (both scripts are in the repo, so the process is reproducible):

* terminal shots — `scripts/capture_terminal.ps1` opens a real console window, runs the
  command, and saves a PNG of that window (command **and** output are visible)
* browser shots — `scripts/cdp_shot.py` drives headless Microsoft Edge over the Chrome
  DevTools Protocol (needed for Streamlit, which renders over a websocket)

| File | Report section | Shows |
|------|----------------|-------|
| `m0a_load_data.png` | Prerequisites | `load_data.py` — deterministic 60/20/10/10 split (12,384 / 4,128 / 2,064 / 2,064) with target mean/std |
| `m0b_train_evaluate_champion_v1.png` | Prerequisites | Champion v1.0 (Ridge): RMSE 0.7222, MAE 0.5281, R² 0.6165 |
| `m1_airflow_dags_list.png` | Task 1/2 | Airflow UI DAG list — both DAGs parsed, zero import errors, schedules `0 0 * * *` and `0 */6 * * *` |
| `m1a_dag1_graph.png` | Task 1 (a) | DAG 1 Graph view — parallel `train_model_a`/`train_model_b`, `decide_promotion` (`@task.branch`), `promote_challenger` success vs `keep_current_champion` skipped, join task |
| `m1b_dag1_grid_runview.png` | Task 1 (b) | DAG 1 Grid/Run view — all 9 task instances with states, try numbers and durations |
| `m1b_dag1_grid_xcom.png` | Task 1 (b) | XCom values pushed by `evaluate_model_b` (r2 0.8528, rmse 0.4475, mae 0.2939, artifact paths) |
| `m1c_dag2_graph.png` | Task 2 (c) | DAG 2 Graph view — `check_inputs_and_model` → `run_batch_inference` fanning out to `save_batch_predictions` and `compute_monitoring_stats` |
| `m1d_dag2_failure_graph.png` | Task 2 (d) | DAG 2 failed run after `data/incoming_scoring.csv` was renamed away |
| `m1d_dag2_failure_retry_log.png` | Task 2 (d) | `check_inputs_and_model` log — tries 1, 2, 3 all failed with the pre-flight `FileNotFoundError` |
| `m1d_dag2_recovery.png` | Task 2 (d) | Clean recovery run after restoring the file — all four tasks green |
| `m2a_uvicorn_logs.png` | Task 3/5 (a) | Uvicorn startup — "Loaded champion model v2.0.0 (HistGradientBoostingRegressor)" |
| `m2a_swagger_docs.png` | Task 3/5 (a) | Swagger UI at `/docs` listing all six endpoints |
| `m2a_health_endpoint.png` | Task 3 | `GET /health` response |
| `m2a_model_info_endpoint.png` | Task 3 | `GET /model/info` — version, family, RMSE/MAE/R², promotion timestamp |
| `m2a_stats_endpoint.png` | Task 3 | `GET /stats` — serving counters + Airflow batch summary |
| `m2b1_frontend_home.png` | Task 4 | Streamlit card loaded, health banner green |
| `m2b2_frontend_valid_prediction.png` | Task 4 (a) | Valid prediction — $443,320, model_version 2.0.0, latency_ms |
| `m2b3_frontend_invalid_422.png` | Task 4 (b) | `MedInc = -3` → HTTP 422 with FastAPI's validation detail |
| `m2b4_frontend_stats_card.png` | Task 4 (c) | Live request counter + Airflow batch summary in the stats card |
| `m2b5_frontend_reload.png` | Task 4 (d) | Reload Champion Model confirmation |
| `m2c_test_client.png` | Task 5 (c) | `python client/test_client.py` — 9/9 checks passed with status codes and latencies |
| `m2d_docker_container_predict.png` | Task 5 (d) | Container healthy, non-root (uid 10001), serving `/health` and `/predict` |

## Still to capture by you (account-bound, Milestone 3)

| Needed | Report section |
|--------|----------------|
| SageMaker endpoint `InService` + boto3 inference output | Task 6 (a) |
| EC2 instance summary, security group inbound rules, running container, `test_client.py` against the public IP | Task 7 (b) |
| Lambda Function URL valid + invalid `curl`, CloudWatch log | Task 8 (c) |
| Teardown: endpoint deleted, EC2 stopped/terminated, Function URL removed | Task 8 (d) |

AWS Console screenshots must show resource name, region and status.

## Local port note

Port 8080 on this machine is already taken by Oracle XML DB, so the Astro project is
configured to serve the Airflow UI on **8081** (`astro config set webserver.port 8081`,
stored in `airflow/.astro/config.yaml`). On a machine where 8080 is free, the default
applies and the UI is at <http://localhost:8080>.
