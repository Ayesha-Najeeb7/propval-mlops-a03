"""
Build the submission report PDF (MLOps_A03_<roll>.pdf).

Assembles the title page, one section per task number, the captured evidence
screenshots in task order, Tables 1-3 and the written analysis. Milestone 3
sections carry clearly marked placeholders until the AWS screenshots exist:
drop the PNGs into docs/screenshots/ using the names printed by --list-missing
and re-run this script.

    python scripts/build_report.py --roll 22K-1234
    python scripts/build_report.py --list-missing
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "docs" / "screenshots"
OUT_DIR = ROOT / "docs"

REPO_URL = "https://github.com/Ayesha-Najeeb7/propval-mlops-a03"
AIRFLOW_UI = "http://localhost:15830"

PAGE_W, PAGE_H = A4
MARGIN = 1.8 * cm
CONTENT_W = PAGE_W - 2 * MARGIN

# --------------------------------------------------------------------------- #
# Styles
# --------------------------------------------------------------------------- #
_ss = getSampleStyleSheet()
S_TITLE = ParagraphStyle(
    "RTitle", parent=_ss["Title"], fontSize=22, leading=27, spaceAfter=6
)
S_SUB = ParagraphStyle(
    "RSub", parent=_ss["Normal"], fontSize=12.5, leading=17, alignment=TA_CENTER,
    textColor=colors.HexColor("#444444"),
)
S_H1 = ParagraphStyle(
    "RH1", parent=_ss["Heading1"], fontSize=15, leading=19, spaceBefore=14,
    spaceAfter=7, textColor=colors.HexColor("#14365d"),
)
S_H2 = ParagraphStyle(
    "RH2", parent=_ss["Heading2"], fontSize=12.2, leading=16, spaceBefore=11,
    spaceAfter=5, textColor=colors.HexColor("#1f4e79"),
)
S_BODY = ParagraphStyle(
    "RBody", parent=_ss["BodyText"], fontSize=9.8, leading=13.6, spaceAfter=5
)
S_CAP = ParagraphStyle(
    "RCap", parent=_ss["Normal"], fontSize=8.4, leading=11,
    textColor=colors.HexColor("#555555"), spaceBefore=3, spaceAfter=9,
)
S_CELL = ParagraphStyle("RCell", parent=_ss["Normal"], fontSize=8.3, leading=11)
S_CELL_B = ParagraphStyle("RCellB", parent=S_CELL, fontName="Helvetica-Bold")
S_TODO = ParagraphStyle(
    "RTodo", parent=S_BODY, fontSize=9.4, leading=13, backColor=colors.HexColor("#fff6e5"),
    borderColor=colors.HexColor("#e0a800"), borderWidth=0.7, borderPadding=6,
    spaceBefore=4, spaceAfter=10,
)


def _header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(MARGIN, PAGE_H - 1.05 * cm, "MLOps Assignment 03 - PropVal Analytics")
    canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 1.05 * cm, REPO_URL)
    canvas.drawCentredString(PAGE_W / 2, 1.05 * cm, f"Page {canvas.getPageNumber()}")
    canvas.setStrokeColor(colors.HexColor("#dddddd"))
    canvas.line(MARGIN, PAGE_H - 1.25 * cm, PAGE_W - MARGIN, PAGE_H - 1.25 * cm)
    canvas.restoreState()


def shot(name: str, caption: str, max_h_cm: float = 11.5) -> Iterable:
    """Embed a screenshot scaled to the text width, with a caption."""
    path = SHOTS / name
    if not path.exists():
        return [
            Paragraph(
                f"<b>MISSING SCREENSHOT - {name}</b><br/>{caption}<br/>"
                f"Save the screenshot as <font face='Courier'>docs/screenshots/{name}</font> "
                "and re-run <font face='Courier'>python scripts/build_report.py</font>.",
                S_TODO,
            )
        ]
    iw, ih = ImageReader(str(path)).getSize()
    w = CONTENT_W
    h = w * ih / iw
    max_h = max_h_cm * cm
    if h > max_h:
        h = max_h
        w = h * iw / ih
    return [KeepTogether([Image(str(path), width=w, height=h), Paragraph(caption, S_CAP)])]


def table(rows, col_widths, header_bg="#1f4e79") -> Table:
    data = []
    for r_i, row in enumerate(rows):
        style = S_CELL_B if r_i == 0 else S_CELL
        data.append([Paragraph(str(c), style) for c in row])
    t = Table(data, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f7fb")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]
        )
    )
    return t


# --------------------------------------------------------------------------- #
# Report body
# --------------------------------------------------------------------------- #
def build_story(roll: str, student: str) -> list:
    st: list = []

    # ---------------- Title page ----------------
    st += [
        Spacer(1, 3.2 * cm),
        Paragraph("Machine Learning Operations (MLOps)", S_SUB),
        Paragraph("Assignment 03", S_TITLE),
        Paragraph(
            "End-to-End ML Pipeline Orchestration, Local Serving and AWS Deployment",
            S_SUB,
        ),
        Spacer(1, 0.5 * cm),
        Paragraph("PropVal Analytics - California Housing Valuation", S_SUB),
        Spacer(1, 1.4 * cm),
    ]
    st.append(
        table(
            [
                ["Field", "Value"],
                ["Student", student],
                ["Roll number", roll],
                ["Course", "Machine Learning Operations (MLOps), Fall 2026"],
                ["Institution", "FAST National University of Computer &amp; Emerging Sciences"],
                [
                    "GitHub repository",
                    f'<link href="{REPO_URL}"><font color="#1f4e79">{REPO_URL}</font></link>',
                ],
                ["Dataset", "sklearn.datasets.fetch_california_housing (20,640 rows, 8 features)"],
                ["Random seed", "random_state=42 for all splits and model initialisations"],
            ],
            [4.2 * cm, CONTENT_W - 4.2 * cm],
        )
    )
    st += [
        Spacer(1, 1.0 * cm),
        Paragraph(
            "<b>Layers.</b> Milestone 1 automates ingestion, retraining, champion-challenger "
            "promotion and scheduled batch scoring with two Apache Airflow DAGs running locally "
            "in Astro. Milestone 2 serves the promoted champion through a FastAPI backend with a "
            "slim Streamlit front-facing card, an automated verification client and a lean "
            "non-root container. Milestone 3 moves managed training and serverless inference to "
            "Amazon SageMaker AI, the container to Amazon EC2, and places an AWS Lambda "
            "validation proxy in front of the service.",
            S_BODY,
        ),
        PageBreak(),
    ]

    # ---------------- Prerequisites ----------------
    st += [
        Paragraph("Prerequisites - Starter Kit and Champion v1.0 (Ungraded)", S_H1),
        Paragraph(
            "The starter scripts were completed (domain-range validation in "
            "<font face='Courier'>preprocess.py</font>, dataset summary logging in "
            "<font face='Courier'>load_data.py</font>, tuned RandomForest and "
            "HistGradientBoosting estimators in <font face='Courier'>train.py</font>) and run "
            "locally to produce the deterministic 60/20/10/10 partitions and the Ridge "
            "Champion v1.0 baseline.",
            S_BODY,
        ),
    ]
    st += shot(
        "m0a_load_data.png",
        "Deterministic partitioning with seed 42: baseline_train 12,384 - new_batch 4,128 - "
        "eval_holdout 2,064 - incoming_scoring 2,064 (features only).",
    )
    st += shot(
        "m0b_train_evaluate_champion_v1.png",
        "Champion v1.0 (Ridge) trained on baseline_train.csv and evaluated on eval_holdout.csv: "
        "RMSE 0.7222, MAE 0.5281, R2 0.6165. Saved to artifacts/champion/.",
    )
    st.append(PageBreak())

    # ---------------- Milestone 1 ----------------
    st += [
        Paragraph("Milestone 1 - Workflow Orchestration with Apache Airflow and Astro (40)", S_H1),
        Paragraph(
            "Both DAGs are authored with the TaskFlow API "
            "(<font face='Courier'>from airflow.sdk import dag, task</font>) and run in the local "
            f"Astro stack. The Airflow UI was reachable at {AIRFLOW_UI} with "
            "<b>zero DAG import errors</b>. (Port 8080 on this machine is occupied by Oracle "
            "XML DB, so Astro serves the UI on an alternate port.)",
            S_BODY,
        ),
    ]
    st += shot(
        "m1_airflow_dags_list.png",
        "Airflow UI DAG list: both DAGs parsed with no import errors. Schedules are "
        "0 0 * * * (daily retraining) and 0 */6 * * * (six-hourly batch scoring).",
        9.5,
    )

    st += [
        Paragraph("Task 1 - Retraining and Champion-Challenger Promotion DAG (22)", S_H2),
        Paragraph(
            "<font face='Courier'>dags/retrain_and_promote_pipeline.py</font> runs "
            "<font face='Courier'>@daily</font> with "
            "<font face='Courier'>catchup=False</font> and "
            "<font face='Courier'>default_args={'retries': 2}</font>. It merges "
            "baseline_train.csv with new_batch.csv (16,512 rows), validates the 8 feature columns "
            "and MedHouseVal for nulls, dtypes and domain ranges, then trains both candidates in "
            "parallel with random_state=42. Evaluation summaries and artifact paths travel through "
            "XCom as small dictionaries - no DataFrames or model objects are serialised. The "
            "<font face='Courier'>@task.branch</font> gate promotes only when the best challenger "
            "reaches held-out R2 &gt;= 0.78 <i>and</i> improves on the champion by dR2 &gt;= 0.005; "
            "promotion archives the old champion to artifacts/archive/v&lt;old_version&gt;/ and "
            "writes an incremented semantic version. The join task uses "
            "<font face='Courier'>TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS</font>.",
            S_BODY,
        ),
        Paragraph("<b>Table 1: Model Candidate Evaluation and Promotion Benchmark</b>", S_BODY),
        table(
            [
                ["Model", "RMSE", "MAE", "R&sup2;", "Promotion decision"],
                ["Champion v1.0 (Ridge baseline)", "0.7222", "0.5281", "0.6165", "Baseline champion"],
                [
                    "Model A (RandomForestRegressor)",
                    "0.4859",
                    "0.3205",
                    "0.8264",
                    "Challenger - clears the gate but is not the best",
                ],
                [
                    "Model B (HistGradientBoostingRegressor)",
                    "<b>0.4475</b>",
                    "<b>0.2939</b>",
                    "<b>0.8528</b>",
                    "<b>Promoted to v2.0.0</b> (R&sup2; &gt;= 0.78; dR&sup2; = 0.2363 &gt;= 0.005)",
                ],
            ],
            [5.3 * cm, 1.7 * cm, 1.7 * cm, 1.7 * cm, CONTENT_W - 10.4 * cm],
        ),
        Paragraph(
            "Evaluated on the fixed held-out set (2,064 rows, never trained on). Candidate "
            "training inside the Airflow container took 18.9 s (Model A) and 19.4 s (Model B); "
            "the whole DAG run finished in 42.7 s, well inside the two-minute budget.",
            S_CAP,
        ),
    ]
    st += shot(
        "m1a_dag1_graph.png",
        "(a) DAG 1 Graph view: parallel train_model_a / train_model_b, their evaluations, the "
        "decide_promotion @task.branch routing to promote_challenger (success) while "
        "keep_current_champion is skipped, and the log_pipeline_summary join task.",
    )
    st += shot(
        "m1b_dag1_grid_runview.png",
        "(b) DAG 1 Grid / Run view: all nine task instances with state, try number and duration.",
    )
    st += shot(
        "m1b_dag1_grid_xcom.png",
        "(b) XCom values pushed by evaluate_model_b - r2 0.8528, rmse 0.4475, mae 0.2939 and the "
        "candidate artifact paths. Only lightweight JSON-serialisable summaries cross task "
        "boundaries.",
    )

    st += [
        Paragraph("Task 2 - Scheduled Batch Inference and Monitoring Summary DAG (18)", S_H2),
        Paragraph(
            "<font face='Courier'>dags/batch_scoring_pipeline.py</font> runs on its own cron "
            "schedule (<font face='Courier'>0 */6 * * *</font>, catchup=False, retries=2). "
            "<font face='Courier'>check_inputs_and_model</font> is a pre-flight guard over the "
            "champion model, its metadata and data/incoming_scoring.csv; "
            "<font face='Courier'>run_batch_inference</font> scores all 2,064 incoming records; "
            "two parallel downstream tasks then fan out - "
            "<font face='Courier'>save_batch_predictions</font> writes "
            "artifacts/predictions/batch_&lt;run_id&gt;.csv and "
            "<font face='Courier'>compute_monitoring_stats</font> writes artifacts/batch_stats.json "
            "(record_count 2,064, mean_prediction 2.0551, min 0.4324, max 5.3370, "
            "extreme_prediction_count 31, model_version 2.0.0, generated_at).",
            S_BODY,
        ),
    ]
    st += shot(
        "m1c_dag2_graph.png",
        "(c) DAG 2 Graph view: check_inputs_and_model to run_batch_inference, fanning out to "
        "save_batch_predictions and compute_monitoring_stats.",
    )
    st += [
        Paragraph("Failure and retry recovery", S_H2),
        Paragraph(
            "Fault tolerance was demonstrated by renaming data/incoming_scoring.csv away and "
            "triggering the DAG. The pre-flight guard raised FileNotFoundError, Airflow executed "
            "both configured retries (tries 1, 2 and 3 all failed) and the downstream tasks were "
            "never scheduled. Restoring the file and triggering again produced a clean recovery "
            "run with all four tasks successful.",
            S_BODY,
        ),
    ]
    st += shot(
        "m1d_dag2_failure_retry_log.png",
        "(d) check_inputs_and_model task log - Task Tries 1, 2, 3 all failed with the pre-flight "
        "FileNotFoundError raised in batch_scoring_pipeline.py.",
    )
    st += shot(
        "m1d_dag2_failure_graph.png",
        "(d) The failed DAG 2 run: the guard stops the pipeline before any inference happens.",
    )
    st += shot(
        "m1d_dag2_recovery.png",
        "(d) Clean recovery run after restoring data/incoming_scoring.csv - all four tasks "
        "succeeded and artifacts/batch_stats.json was refreshed.",
    )
    st.append(PageBreak())

    # ---------------- Milestone 2 ----------------
    st += [
        Paragraph("Milestone 2 - FastAPI Local Serving and Slim Frontend (30)", S_H1),
        Paragraph("Task 3 - FastAPI Inference Service (12)", S_H2),
        Paragraph(
            "<font face='Courier'>app/main.py</font> loads artifacts/champion/model.joblib and "
            "metrics.json once inside the FastAPI <b>lifespan</b> context and fails fast with a "
            "clear error when the artifact is missing. All six contract endpoints are implemented "
            "(<font face='Courier'>GET /health</font>, "
            "<font face='Courier'>POST /predict</font>, "
            "<font face='Courier'>POST /predict/batch</font>, "
            "<font face='Courier'>GET /model/info</font>, "
            "<font face='Courier'>GET /stats</font>, "
            "<font face='Courier'>POST /model/reload</font>) with Pydantic v2 validation - "
            "MedInc &gt; 0, HouseAge &gt;= 0, AveRooms &gt; 0, Population &gt; 0, Latitude in "
            "[32.0, 42.5], Longitude in [-125.0, -114.0] and extra='forbid', so malformed or "
            "out-of-range payloads return HTTP 422. "
            "<font face='Courier'>/predict</font> and <font face='Courier'>/predict/batch</font> "
            "append an audit line to artifacts/prediction_log.jsonl through "
            "<b>BackgroundTasks</b>, off the response path, and "
            "<font face='Courier'>/stats</font> derives the served count and mean latency from "
            "that log alongside the Airflow batch summary.",
            S_BODY,
        ),
    ]
    st += shot(
        "m2a_uvicorn_logs.png",
        "(a) Uvicorn startup: the lifespan handler loads champion model v2.0.0 "
        "(HistGradientBoostingRegressor) before the server accepts traffic.",
        8.5,
    )
    st += shot(
        "m2a_swagger_docs.png",
        "(a) Auto-generated Swagger UI at http://127.0.0.1:8000/docs listing all six endpoints.",
    )
    st += shot("m2a_health_endpoint.png", "GET /health response.", 4.5)
    st += shot(
        "m2a_model_info_endpoint.png",
        "GET /model/info - champion version, family, feature names, held-out RMSE/MAE/R2 and "
        "promotion timestamp read from artifacts/champion/metrics.json.",
        6.5,
    )
    st += shot(
        "m2a_stats_endpoint.png",
        "GET /stats - live serving statistics plus the latest Airflow batch-scoring summary.",
        7.5,
    )

    st += [
        Paragraph("<b>Table 2: FastAPI Endpoint Verification Matrix</b>", S_BODY),
        table(
            [
                ["Endpoint", "Method", "Test case", "Expected", "Actual", "Latency (ms)"],
                ["/health", "GET", "Server readiness and active model", "200 OK", "200", "12.26"],
                ["/model/info", "GET", "Champion metadata and R&sup2;", "200 OK", "200", "9.31"],
                ["/predict", "POST", "Valid single record (Bay Area)", "200 OK", "200", "171.73 (first/cold)"],
                ["/predict", "POST", "Valid single record (Central Valley)", "200 OK", "200", "18.39"],
                ["/predict", "POST", "Valid single record (SoCal coastal)", "200 OK", "200", "16.66"],
                ["/predict", "POST", "Invalid: MedInc = -3, Population missing", "422", "422", "6.12"],
                ["/predict/batch", "POST", "Valid 3-record payload", "200 OK", "200", "17.51"],
                ["/stats", "GET", "Serving stats + Airflow summary", "200 OK", "200", "32.15"],
                ["/model/reload", "POST", "Hot reload of champion artifact", "200 OK", "200", "98.33"],
            ],
            [2.6 * cm, 1.5 * cm, CONTENT_W - 11.1 * cm, 1.7 * cm, 1.5 * cm, 2.3 * cm],
        ),
        Paragraph(
            "9 of 9 checks passed, mean latency 42.50 ms. Live reload was verified separately: "
            "editing artifacts/champion/metrics.json and calling POST /model/reload swapped the "
            "in-memory version 2.0.0 -> 2.1.0 -> 2.0.0 and updated GET /model/info without "
            "restarting the Uvicorn process.",
            S_CAP,
        ),
        Paragraph("Task 4 - Slim Frontend Card and Manual Testing (10)", S_H2),
        Paragraph(
            "<font face='Courier'>frontend/app.py</font> is a single-page Streamlit card on port "
            "8501. Every interaction is an HTTP call to API_BASE_URL - the module never imports "
            "joblib and never touches a model file. It exposes numeric inputs for all 8 features "
            "with a Predict button, a Model &amp; Batch Stats card fed by GET /model/info and "
            "GET /stats, and a Reload Champion Model button wired to POST /model/reload.",
            S_BODY,
        ),
    ]
    st += shot(
        "m2b2_frontend_valid_prediction.png",
        "(a) Valid standard property prediction: $443,320 (raw 4.4332 x $100k), model_version "
        "2.0.0, latency_ms and inference_source returned by the API.",
    )
    st += shot(
        "m2b3_frontend_invalid_422.png",
        "(b) Out-of-range input (MedInc = -3): FastAPI rejects it with HTTP 422 and the frontend "
        "renders the validation detail cleanly - 'Input should be greater than 0'.",
    )
    st += shot(
        "m2b4_frontend_stats_card.png",
        "(c) Stats card: the live request counter and mean latency rise with each prediction, "
        "beside the Airflow batch summary (2,064 records, mean 2.055081, 31 extremes).",
    )
    st += shot(
        "m2b5_frontend_reload.png",
        "(d) Reload Champion Model: the confirmation shows the previous and newly loaded "
        "model_version returned by POST /model/reload.",
    )

    st += [
        Paragraph("Task 5 - Local Hosting, Automated Client and Containerisation (8)", S_H2),
        Paragraph(
            "The backend runs with <font face='Courier'>uvicorn app.main:app --host 0.0.0.0 "
            "--port 8000</font> and the frontend with <font face='Courier'>streamlit run "
            "frontend/app.py --server.port 8501</font>. "
            "<font face='Courier'>client/test_client.py</font> accepts "
            "<font face='Courier'>--base-url</font> (default http://127.0.0.1:8000) and checks "
            "/health, /model/info, three valid /predict payloads, one invalid payload asserting "
            "HTTP 422, /predict/batch with three records, /stats and /model/reload, printing a "
            "pass/fail summary with status codes and latencies.",
            S_BODY,
        ),
    ]
    st += shot(
        "m2c_test_client.png",
        "(c) python client/test_client.py against the local server: TOTAL 9 checks, PASSED 9, "
        "FAILED 0.",
    )
    st += [
        Paragraph(
            "The image is built from a pinned <font face='Courier'>python:3.11.9-slim</font> base "
            "(no latest tag) with a .dockerignore, installs only the serving dependency set from "
            "requirements-api.txt, ships app/, include/ and artifacts/champion/, and runs as the "
            "non-root user propval (uid 10001). Final image size 185 MB.",
            S_BODY,
        )
    ]
    st += shot(
        "m2d_docker_container_predict.png",
        "(d) The local container serving a valid /predict request: healthy status, non-root uid, "
        "port 8000 published, and the prediction response from inside the container.",
    )
    st.append(PageBreak())

    # ---------------- Milestone 3 ----------------
    st += [
        Paragraph("Milestone 3 - Cloud Deployment on AWS Free Tier (30)", S_H1),
        Paragraph(
            "All code for this milestone is in the repository: "
            "<font face='Courier'>aws/sagemaker_train.py</font> (training entry point plus the "
            "model_fn / input_fn / predict_fn / output_fn inference handlers), "
            "<font face='Courier'>aws/deploy_sagemaker.py</font> (managed training job and "
            "serverless endpoint deployment), "
            "<font face='Courier'>aws/invoke_endpoint.py</font> (boto3 invocation and teardown), "
            "<font face='Courier'>aws/lambda_function.py</font> (standard-library validation "
            "proxy) and <font face='Courier'>scripts/ec2_bootstrap.sh</font>. The FastAPI service "
            "switches to the endpoint with INFERENCE_MODE=sagemaker and then reports "
            "\"inference_source\": \"sagemaker\", with INFERENCE_MODE=local kept as a fallback.",
            S_BODY,
        ),
        Paragraph("Task 6 - SageMaker AI Training and Serverless Inference (10)", S_H2),
    ]
    st += shot(
        "m3a_sagemaker_endpoint.png",
        "(a) SageMaker Serverless Inference Endpoint with status InService (resource name and "
        "region visible) and the boto3 invoke_endpoint output for a sample 8-feature payload.",
    )
    st += [Paragraph("Task 7 - Containerised FastAPI Deployment on Amazon EC2 (12)", S_H2)]
    st += shot(
        "m3b_ec2_instance.png",
        "(b) EC2 instance summary (Ubuntu 24.04 LTS, t3.micro) with name, region and state, plus "
        "the security group inbound rules: SSH on TCP 22 restricted to your IP and TCP 8000 for "
        "the API.",
    )
    st += shot(
        "m3b_ec2_container_and_client.png",
        "(b) The Docker container running on the instance and python client/test_client.py "
        "executed from the local laptop against http://<EC2_PUBLIC_IP>:8000.",
    )
    st += [Paragraph("Task 8 - Lambda Proxy, Teardown and Written Analysis (8)", S_H2)]
    st += shot(
        "m3c_lambda_curl.png",
        "(c) Lambda Function URL called with curl: a valid payload returning the proxied "
        "prediction, and an invalid payload (missing field) returning HTTP 400.",
    )
    st += shot(
        "m3c_cloudwatch_logs.png",
        "(c) CloudWatch execution log for the Lambda function showing the forwarded status and "
        "round-trip latency.",
    )
    st += shot(
        "m3d_teardown.png",
        "(d) Teardown confirmation: SageMaker endpoint deleted, EC2 instance stopped or "
        "terminated and the Lambda Function URL removed - zero active billable resources.",
    )

    st += [
        Paragraph("<b>Table 3: End-to-End Latency and Behavioural Performance Comparison</b>", S_BODY),
        table(
            [
                ["Deployment path", "Cold / first request (ms)", "Warm request (ms)", "Observed behaviour"],
                [
                    "Local FastAPI",
                    "171.73",
                    "16.66 - 18.39",
                    "In-process joblib model; the first call pays NumPy/BLAS warm-up, then "
                    "single-digit to ~20 ms",
                ],
                ["EC2 FastAPI (local mode)", "<i>fill in</i>", "<i>fill in</i>", "<i>Adds public-internet round trip to the instance</i>"],
                [
                    "EC2 FastAPI -&gt; SageMaker Serverless",
                    "<i>fill in</i>",
                    "<i>fill in</i>",
                    "<i>Endpoint cold start on the first call after idle, then warm</i>",
                ],
                [
                    "Lambda Function URL -&gt; EC2",
                    "<i>fill in</i>",
                    "<i>fill in</i>",
                    "<i>Lambda init and validation on top of the EC2 round trip</i>",
                ],
            ],
            [4.6 * cm, 3.1 * cm, 2.9 * cm, CONTENT_W - 10.6 * cm],
        ),
        Paragraph(
            "Only the local row is measured. Fill the remaining rows from your own AWS runs - "
            "aws/invoke_endpoint.py prints cold and warm latencies, and client/test_client.py "
            "reports per-endpoint latency against any base URL.",
            S_CAP,
        ),
        Paragraph("Written Analysis (max 150 words)", S_H2),
        Paragraph(
            "<b>(a) Local FastAPI versus SageMaker Serverless invoked from EC2.</b> Serving the "
            "model in-process is the fastest and simplest path: predictions take roughly 15-20 ms "
            "with no network hop, but capacity is bound to one instance and the model ships inside "
            "the image, so every retraining means rebuilding and redeploying. Routing inference to "
            "a SageMaker Serverless Endpoint adds a network hop and a visible cold start after idle "
            "periods, yet it scales concurrency automatically, bills only per invocation, scales to "
            "zero, and decouples model updates from the API deployment.",
            S_BODY,
        ),
        Paragraph(
            "<b>(b) Why Lambda suits a validation/proxy layer.</b> Lambda is built for cheap, "
            "bursty, stateless work: schema validation, authentication and request shaping finish "
            "in milliseconds and cost nothing while idle. Packaging scikit-learn, NumPy and a model "
            "into Lambda would mean large layers, slower cold starts, hard size and runtime limits, "
            "and no persistent CPU for training - work that belongs on EC2 or managed SageMaker "
            "instances.",
            S_BODY,
        ),
        Paragraph(
            "<i>Word count of the analysis above: approximately 150 words. Reword it in your own "
            "voice before submitting.</i>",
            S_CAP,
        ),
    ]
    return st


MILESTONE3_SHOTS = [
    "m3a_sagemaker_endpoint.png",
    "m3b_ec2_instance.png",
    "m3b_ec2_container_and_client.png",
    "m3c_lambda_curl.png",
    "m3c_cloudwatch_logs.png",
    "m3d_teardown.png",
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the MLOps A03 report PDF.")
    ap.add_argument("--roll", default="RollNumber", help="Roll number used in the filename and title page.")
    ap.add_argument("--student", default="Ayesha Najeeb", help="Student name for the title page.")
    ap.add_argument("--list-missing", action="store_true", help="List screenshots the report still needs.")
    args = ap.parse_args()

    if args.list_missing:
        missing = [n for n in MILESTONE3_SHOTS if not (SHOTS / n).exists()]
        print("Screenshots still needed in docs/screenshots/:")
        for n in missing:
            print(f"  - {n}")
        if not missing:
            print("  (none - every placeholder has been filled)")
        return

    out = OUT_DIR / f"MLOps_A03_{args.roll}.pdf"
    doc = BaseDocTemplate(
        str(out),
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=MARGIN,
        title=f"MLOps Assignment 03 - {args.roll}",
        author=args.student,
    )
    frame = Frame(MARGIN, MARGIN, CONTENT_W, PAGE_H - 2 * MARGIN, id="body")
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=_header_footer)])
    doc.build(build_story(args.roll, args.student))

    missing = [n for n in MILESTONE3_SHOTS if not (SHOTS / n).exists()]
    print(f"Wrote {out}")
    if missing:
        print(f"{len(missing)} Milestone 3 screenshot(s) still to add:")
        for n in missing:
            print(f"  - docs/screenshots/{n}")


if __name__ == "__main__":
    main()
