"""
PropVal Analytics — SageMaker managed training + serverless endpoint deploy
===========================================================================
Run this from a SageMaker Studio / Notebook terminal (or locally with an IAM
role ARN) to:

  1. upload data/baseline_train.csv + data/new_batch.csv + data/eval_holdout.csv
     to the default SageMaker session bucket
  2. launch a short managed Training Job (ml.m5.large, Free-Tier friendly)
     using aws/sagemaker_train.py as the entry point -> model.tar.gz
  3. deploy the trained model to a Serverless Inference Endpoint
     (2048 MB memory, max concurrency 2, scales to zero when idle)
  4. invoke the endpoint once with a sample 8-feature payload

Usage (inside SageMaker Studio, role is auto-detected):
    python aws/deploy_sagemaker.py --endpoint-name propval-serverless

Teardown (mandatory after capturing screenshots):
    python aws/invoke_endpoint.py --endpoint-name propval-serverless --delete
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PAYLOAD = {
    "instances": [[8.3252, 41.0, 6.9841, 1.0238, 322.0, 2.5556, 37.88, -122.23]]
}


def main() -> None:
    import boto3
    import sagemaker
    from sagemaker.serverless import ServerlessInferenceConfig
    from sagemaker.sklearn.estimator import SKLearn

    args = parse_args()
    session = sagemaker.Session()
    bucket = args.bucket or session.default_bucket()
    role = args.role or sagemaker.get_execution_role()
    print(f"Session bucket: s3://{bucket} | role: {role}")

    # 1. Upload the training + eval channels
    train_prefix = f"{args.prefix}/train"
    eval_prefix = f"{args.prefix}/eval"
    for name in ("baseline_train.csv", "new_batch.csv"):
        local = PROJECT_ROOT / "data" / name
        if local.exists():
            session.upload_data(str(local), bucket=bucket, key_prefix=train_prefix)
    session.upload_data(
        str(PROJECT_ROOT / "data" / "eval_holdout.csv"),
        bucket=bucket,
        key_prefix=eval_prefix,
    )
    train_uri = f"s3://{bucket}/{train_prefix}"
    eval_uri = f"s3://{bucket}/{eval_prefix}"
    print(f"Uploaded channels:\n  train -> {train_uri}\n  eval  -> {eval_uri}")

    # 2. Managed training job
    estimator = SKLearn(
        entry_point="sagemaker_train.py",
        source_dir=str(PROJECT_ROOT / "aws"),
        role=role,
        instance_type=args.instance_type,
        instance_count=1,
        framework_version="1.2-1",
        py_version="py3",
        base_job_name="propval-housing",
        hyperparameters={"model-name": args.model_name, "seed": 42},
        sagemaker_session=session,
    )
    estimator.fit({"train": train_uri, "eval": eval_uri}, wait=True)
    print(f"Model artifact: {estimator.model_data}")

    # 3. Serverless inference endpoint (scales to zero when idle)
    serverless_config = ServerlessInferenceConfig(
        memory_size_in_mb=args.memory,
        max_concurrency=args.max_concurrency,
    )
    predictor = estimator.deploy(
        serverless_inference_config=serverless_config,
        endpoint_name=args.endpoint_name,
    )
    print(f"Deployed serverless endpoint: {args.endpoint_name}")

    # 4. Smoke-test the live endpoint with boto3
    runtime = boto3.client("sagemaker-runtime")
    response = runtime.invoke_endpoint(
        EndpointName=args.endpoint_name,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(SAMPLE_PAYLOAD).encode("utf-8"),
    )
    print("Endpoint response:", response["Body"].read().decode("utf-8"))
    print(
        "\nRemember the mandatory teardown:\n"
        f"  python aws/invoke_endpoint.py --endpoint-name {args.endpoint_name} --delete"
    )
    _ = predictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train + deploy on SageMaker.")
    parser.add_argument("--endpoint-name", default="propval-serverless")
    parser.add_argument("--model-name", default="hist_gb", choices=["ridge", "random_forest", "hist_gb"])
    parser.add_argument("--instance-type", default="ml.m5.large")
    parser.add_argument("--memory", type=int, default=2048, choices=[1024, 2048, 3072, 4096, 5120, 6144])
    parser.add_argument("--max-concurrency", type=int, default=2)
    parser.add_argument("--bucket", default=None)
    parser.add_argument("--prefix", default="propval-mlops-a03")
    parser.add_argument("--role", default=None, help="IAM role ARN (auto-detected in Studio).")
    return parser.parse_args()


if __name__ == "__main__":
    main()
