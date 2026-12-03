"""
PropVal Analytics — AWS Lambda validation/proxy layer
=====================================================
Python 3.12/3.13 managed runtime, standard library only (no layers needed).

Behaviour:
  1. reads the target EC2 API base URL from the EC2_API_URL env variable
  2. validates that all 8 housing feature keys are present and numeric
     (HTTP 400 with a clear message otherwise)
  3. forwards valid payloads to <EC2_API_URL>/predict, measures round-trip
     latency, logs status + latency to CloudWatch, and returns the combined
     JSON response

Deploy (console or CLI):
    zip lambda_function.zip lambda_function.py
    aws lambda create-function --function-name propval-proxy \
        --runtime python3.12 --handler lambda_function.lambda_handler \
        --role <LAMBDA_EXEC_ROLE_ARN> --zip-file fileb://lambda_function.zip \
        --environment "Variables={EC2_API_URL=http://<EC2_PUBLIC_IP>:8000}"
    aws lambda create-function-url-config --function-name propval-proxy \
        --auth-type NONE
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request

logger = logging.getLogger()
logger.setLevel(logging.INFO)

REQUIRED_FIELDS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
TIMEOUT_SECONDS = float(os.environ.get("REQUEST_TIMEOUT_SECONDS", "10"))


def _response(status_code: int, body: dict) -> dict:
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body),
    }


def _parse_body(event: dict) -> dict:
    """Function URL / API Gateway proxy event -> parsed JSON dict."""
    raw = event.get("body")
    if raw is None:
        # Direct test invocation with the payload as the event itself
        candidate = {k: v for k, v in event.items() if k in REQUIRED_FIELDS}
        return candidate
    if event.get("isBase64Encoded"):
        import base64

        raw = base64.b64decode(raw).decode("utf-8")
    if isinstance(raw, (dict, list)):
        return raw  # type: ignore[return-value]
    return json.loads(raw)


def lambda_handler(event, context):  # noqa: ANN001, ANN201
    target = os.environ.get("EC2_API_URL", "").rstrip("/")
    if not target:
        logger.error("EC2_API_URL environment variable is not configured")
        return _response(
            500, {"error": "Server misconfiguration: EC2_API_URL is not set."}
        )

    # ---------------- parse ---------------- #
    try:
        payload = _parse_body(event)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        logger.warning("Malformed JSON body: %s", exc)
        return _response(400, {"error": f"Request body is not valid JSON: {exc}"})

    if not isinstance(payload, dict):
        return _response(400, {"error": "Request body must be a JSON object."})

    # ---------------- validate ---------------- #
    missing = [f for f in REQUIRED_FIELDS if f not in payload]
    if missing:
        logger.warning("Validation failed, missing fields: %s", missing)
        return _response(
            400,
            {
                "error": "Missing required housing feature field(s).",
                "missing_fields": missing,
                "required_fields": REQUIRED_FIELDS,
            },
        )

    non_numeric = [
        f for f in REQUIRED_FIELDS if not isinstance(payload[f], (int, float))
    ]
    if non_numeric:
        logger.warning("Validation failed, non-numeric fields: %s", non_numeric)
        return _response(
            400,
            {
                "error": "All housing feature fields must be numeric.",
                "invalid_fields": non_numeric,
            },
        )

    forwarded = {f: float(payload[f]) for f in REQUIRED_FIELDS}

    # ---------------- forward ---------------- #
    url = f"{target}/predict"
    data = json.dumps(forwarded).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json"},
    )

    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as resp:
            status = resp.getcode()
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        detail = exc.read().decode("utf-8", errors="replace")
        logger.error(
            "Upstream HTTP error | url=%s status=%s latency_ms=%s body=%s",
            url,
            exc.code,
            latency_ms,
            detail,
        )
        return _response(
            exc.code,
            {
                "error": "Upstream FastAPI returned an error.",
                "upstream_status": exc.code,
                "upstream_body": detail,
                "proxy_latency_ms": latency_ms,
            },
        )
    except (urllib.error.URLError, TimeoutError) as exc:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        logger.error("Upstream unreachable | url=%s latency_ms=%s err=%s", url, latency_ms, exc)
        return _response(
            502,
            {
                "error": f"Could not reach EC2 FastAPI service at {url}.",
                "detail": str(exc),
                "proxy_latency_ms": latency_ms,
            },
        )

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    logger.info(
        "Proxied prediction | url=%s status=%s round_trip_ms=%s prediction=%s",
        url,
        status,
        latency_ms,
        body.get("predicted_median_value"),
    )

    return _response(
        200,
        {
            "proxy": "aws-lambda",
            "upstream_url": url,
            "upstream_status": status,
            "proxy_round_trip_ms": latency_ms,
            "prediction": body,
        },
    )
