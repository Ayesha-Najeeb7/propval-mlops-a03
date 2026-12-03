"""
PropVal Analytics — SageMaker endpoint invocation + teardown helper
===================================================================
Verification:
    python aws/invoke_endpoint.py --endpoint-name propval-serverless

Mandatory cost teardown (deletes endpoint + endpoint config):
    python aws/invoke_endpoint.py --endpoint-name propval-serverless --delete
"""

from __future__ import annotations

import argparse
import json
import time

SAMPLE_RECORD = {
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.9841,
    "AveBedrms": 1.0238,
    "Population": 322.0,
    "AveOccup": 2.5556,
    "Latitude": 37.88,
    "Longitude": -122.23,
}
FEATURE_ORDER = list(SAMPLE_RECORD.keys())


def invoke(endpoint_name: str, region: str, repeats: int) -> None:
    import boto3

    runtime = boto3.client("sagemaker-runtime", region_name=region)
    payload = json.dumps({"instances": [[SAMPLE_RECORD[k] for k in FEATURE_ORDER]]})

    for attempt in range(1, repeats + 1):
        start = time.perf_counter()
        response = runtime.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType="application/json",
            Accept="application/json",
            Body=payload.encode("utf-8"),
        )
        body = response["Body"].read().decode("utf-8")
        latency_ms = (time.perf_counter() - start) * 1000.0
        label = "cold/first" if attempt == 1 else f"warm #{attempt - 1}"
        print(f"[{label}] latency {latency_ms:8.2f} ms | response {body}")


def describe(endpoint_name: str, region: str) -> None:
    import boto3

    sm = boto3.client("sagemaker", region_name=region)
    info = sm.describe_endpoint(EndpointName=endpoint_name)
    print(
        f"Endpoint '{endpoint_name}' status: {info['EndpointStatus']} "
        f"(created {info['CreationTime']})"
    )


def delete(endpoint_name: str, region: str) -> None:
    import boto3

    sm = boto3.client("sagemaker", region_name=region)
    try:
        config = sm.describe_endpoint(EndpointName=endpoint_name)["EndpointConfigName"]
    except Exception:  # noqa: BLE001
        config = None

    sm.delete_endpoint(EndpointName=endpoint_name)
    print(f"Deleted endpoint '{endpoint_name}'.")
    if config:
        try:
            sm.delete_endpoint_config(EndpointConfigName=config)
            print(f"Deleted endpoint config '{config}'.")
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] endpoint config not deleted: {exc}")
    print("Teardown complete — confirm zero active billable resources in the console.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Invoke or delete a SageMaker endpoint.")
    parser.add_argument("--endpoint-name", required=True)
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--repeats", type=int, default=3, help="Cold + warm invocations.")
    parser.add_argument("--delete", action="store_true", help="Delete endpoint and config.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.delete:
        delete(args.endpoint_name, args.region)
    else:
        describe(args.endpoint_name, args.region)
        invoke(args.endpoint_name, args.region, args.repeats)
