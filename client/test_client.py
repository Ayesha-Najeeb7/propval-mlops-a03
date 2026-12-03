"""
PropVal Analytics — Automated API Verification Client
=====================================================
Standalone client that exercises every endpoint of the FastAPI service and
prints a pass/fail summary with status codes and latencies.

Checks performed:
    1. GET  /health
    2. GET  /model/info
    3. POST /predict            x3 valid payloads
    4. POST /predict            x1 invalid payload (expects HTTP 422)
    5. POST /predict/batch      (3 records)
    6. GET  /stats
    7. POST /model/reload

Usage:
    python client/test_client.py
    python client/test_client.py --base-url http://<EC2_PUBLIC_IP>:8000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8000"

VALID_PAYLOADS: List[Dict[str, float]] = [
    {  # Bay Area, high income block group
        "MedInc": 8.3252,
        "HouseAge": 41.0,
        "AveRooms": 6.9841,
        "AveBedrms": 1.0238,
        "Population": 322.0,
        "AveOccup": 2.5556,
        "Latitude": 37.88,
        "Longitude": -122.23,
    },
    {  # Inland Central Valley, modest income
        "MedInc": 2.1250,
        "HouseAge": 28.0,
        "AveRooms": 4.5321,
        "AveBedrms": 1.1012,
        "Population": 1870.0,
        "AveOccup": 3.4120,
        "Latitude": 36.78,
        "Longitude": -119.79,
    },
    {  # Southern California coastal
        "MedInc": 5.6431,
        "HouseAge": 18.0,
        "AveRooms": 5.8120,
        "AveBedrms": 1.0450,
        "Population": 980.0,
        "AveOccup": 2.8740,
        "Latitude": 34.05,
        "Longitude": -118.24,
    },
]

INVALID_PAYLOAD: Dict[str, float] = {
    # MedInc <= 0 (out of range) and Population missing entirely
    "MedInc": -3.0,
    "HouseAge": 41.0,
    "AveRooms": 6.9841,
    "AveBedrms": 1.0238,
    "AveOccup": 2.5556,
    "Latitude": 37.88,
    "Longitude": -122.23,
}


@dataclass
class Result:
    name: str
    method: str
    path: str
    expected: int
    actual: int
    latency_ms: float
    detail: str = ""

    @property
    def passed(self) -> bool:
        return self.actual == self.expected

    def row(self) -> str:
        flag = "PASS" if self.passed else "FAIL"
        return (
            f"{flag:4} | {self.method:5} {self.path:16} | expected {self.expected} "
            f"| actual {self.actual:3} | {self.latency_ms:8.2f} ms | {self.name}"
        )


def call(
    client: httpx.Client,
    name: str,
    method: str,
    path: str,
    expected: int,
    payload: Optional[Dict[str, Any]] = None,
) -> tuple[Result, Any]:
    start = time.perf_counter()
    try:
        response = (
            client.get(path) if method == "GET" else client.post(path, json=payload)
        )
        latency = (time.perf_counter() - start) * 1000.0
        try:
            body = response.json()
        except ValueError:
            body = response.text
        detail = ""
        if isinstance(body, dict):
            if "predicted_median_value" in body:
                detail = f"value={body['predicted_median_value']} v{body.get('model_version')}"
            elif "summary" in body:
                detail = f"summary={json.dumps(body['summary'])}"
            elif "new_model_version" in body:
                detail = (
                    f"{body.get('previous_model_version')} -> {body.get('new_model_version')}"
                )
            elif "serving" in body:
                detail = json.dumps(body["serving"])
            elif "model_version" in body:
                detail = f"v{body['model_version']} {body.get('model_family', '')}".strip()
        return (
            Result(name, method, path, expected, response.status_code, latency, detail),
            body,
        )
    except httpx.HTTPError as exc:
        latency = (time.perf_counter() - start) * 1000.0
        return Result(name, method, path, expected, 0, latency, f"error: {exc}"), None


def run(base_url: str, verbose: bool) -> int:
    print(f"PropVal API verification against {base_url}\n" + "=" * 96)
    results: List[Result] = []

    with httpx.Client(base_url=base_url.rstrip("/"), timeout=60.0) as client:
        res, body = call(client, "server readiness", "GET", "/health", 200)
        results.append(res)
        if verbose and body:
            print(json.dumps(body, indent=2))

        res, body = call(client, "champion metadata", "GET", "/model/info", 200)
        results.append(res)
        if verbose and body:
            print(json.dumps(body, indent=2))

        for idx, payload in enumerate(VALID_PAYLOADS, start=1):
            res, body = call(
                client, f"valid single record #{idx}", "POST", "/predict", 200, payload
            )
            results.append(res)
            if verbose and body:
                print(json.dumps(body, indent=2))

        res, body = call(
            client,
            "invalid record (MedInc<=0, Population missing)",
            "POST",
            "/predict",
            422,
            INVALID_PAYLOAD,
        )
        results.append(res)
        if verbose and body:
            print(json.dumps(body, indent=2))

        res, body = call(
            client,
            "batch of 3 records",
            "POST",
            "/predict/batch",
            200,
            {"records": VALID_PAYLOADS},
        )
        results.append(res)
        if verbose and body:
            print(json.dumps(body, indent=2))

        res, body = call(client, "serving + batch stats", "GET", "/stats", 200)
        results.append(res)
        if verbose and body:
            print(json.dumps(body, indent=2))

        res, body = call(client, "hot model reload", "POST", "/model/reload", 200, {})
        results.append(res)
        if verbose and body:
            print(json.dumps(body, indent=2))

    print("\nResults")
    print("-" * 96)
    for res in results:
        print(res.row())
        if res.detail:
            print(f"       -> {res.detail}")

    passed = sum(1 for r in results if r.passed)
    failed = len(results) - passed
    mean_latency = sum(r.latency_ms for r in results) / len(results)
    print("-" * 96)
    print(
        f"TOTAL {len(results)} checks | PASSED {passed} | FAILED {failed} | "
        f"mean latency {mean_latency:.2f} ms"
    )
    return 0 if failed == 0 else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify the PropVal FastAPI service.")
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"Target API base URL (default: {DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print full JSON response bodies.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sys.exit(run(args.base_url, args.verbose))
