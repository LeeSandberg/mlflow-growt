# mlflow-growt

**Growt structural transfer audit for [MLflow](https://mlflow.org/)** — two packages, one repo.

[![License: MPL-2.0](https://img.shields.io/badge/License-MPL_2.0-brightgreen.svg)](https://opensource.org/licenses/MPL-2.0)

> Early release — PRs welcome.

| Package | What it does | Install |
|---------|-------------|---------|
| **mlflow-growt-evaluator** | Runs Growt audit during training, logs diagnosis + metrics to the run | `pip install mlflow-growt-evaluator` |
| **mlflow-growt-gateway** | Blocks Model Registry promotion if audit failed or is missing | `pip install mlflow-growt-gateway` |

**Free tier:** 1,000 API credits/month — enough for ~5 full audits. No credit card.
[Get your free API key](https://transferoracle.ai/growt/account)

---

## mlflow-growt-evaluator

Runs a Growt structural transfer audit and logs results as MLflow metrics, params, and artifacts.

### Quick Start

```python
import mlflow
from mlflow_growt_evaluator import growt_evaluate

with mlflow.start_run():
    model.fit(X_train, y_train)

    # Audit before you ship
    result = growt_evaluate(
        features_train=X_train.tolist(),
        labels_train=y_train.tolist(),
        features_deploy=X_deploy.tolist(),
        api_key="growt_...",  # free at transferoracle.ai/growt/account
    )

    print(f"Diagnosis: {result.diagnosis}")  # SAFE / RED_FLAG / BAD_MODEL / UNDERTRAINED
    print(f"Coverage: {result.coverage_pct}")
    print(f"Safe to deploy: {result.safe_to_deploy}")
    mlflow.sklearn.log_model(model, "model")
```

### What gets logged

| MLflow field | Key | Example |
|---|---|---|
| Param | `growt_diagnosis` | `SAFE` |
| Param | `growt_safe_to_deploy` | `true` |
| Param | `growt_result_hash` | `a3f8b2c1...` (for Gateway tamper detection) |
| Param | `growt_classes_at_risk` | `dog,cat` |
| Metric | `growt_coverage_pct` | `0.85` |
| Metric | `growt_flagged_samples` | `3` |
| Metric | `growt_transfer_oracle` | `0.92` |
| Metric | `growt_consensus_high_pct` | `0.75` |
| Metric | `growt_consensus_low_pct` | `0.10` |
| Artifact | `growt_audit_report.txt` | Full text report |
| Artifact | `growt_audit_raw.json` | Complete API response |
| Artifact | `growt_audit_features.json` | Stored features for Gateway re-audit |

### Fail loudly

The evaluator NEVER fails silently:

- **API unreachable** — raises `GrowtEvaluationError`
- **No active MLflow run** — raises `GrowtEvaluationError` (checked BEFORE calling the API)
- **RED_FLAG / BAD_MODEL** — raises (if `fail_on_red=True`) or prints loud warning
- **UNDERTRAINED / INCONCLUSIVE** — prints warning with details
- **No API key** — raises immediately with link to get free credits

```python
# Strict mode — fail the run on RED_FLAG
evaluator = GrowtEvaluator(api_key="growt_...", fail_on_red=True)
```

---

## mlflow-growt-gateway

Deployment gate for MLflow Model Registry. Checks a model version's Growt audit before allowing promotion.

### Quick Start

```python
from mlflow.tracking import MlflowClient
from mlflow_growt_gateway import GrowtGateway

gateway = GrowtGateway(api_key="growt_...")
client = MlflowClient()

# Hard gate — raises GrowtGatewayError if blocked
gateway.require(model_name="fraud-detector", version="3")

# If we get here, it's safe
client.transition_model_version_stage("fraud-detector", "3", "Production")
```

### Three verification modes

The gateway checks in order — first one that succeeds wins:

| # | Mode | How | Trust level |
|---|------|-----|-------------|
| 1 | **Re-audit** | Downloads stored features, re-runs the audit, compares result hash | Tamper-proof |
| 2 | **MLflow metrics** | Reads `growt_diagnosis` param from the run | Can be edited |
| 3 | **Fail-closed** | No diagnosis found → BLOCKED | N/A |

**Re-audit** works because the evaluator stores the original feature data as an MLflow artifact (`growt_audit_features.json`). The gateway downloads it, calls the Growt API again, and checks that the result hash matches. If someone edited the MLflow params to change `RED_FLAG` → `SAFE`, the hash won't match and the gateway flags it as **TAMPER DETECTED**.

```python
# Production mode — always re-audit, never trust MLflow metadata alone
gateway = GrowtGateway(
    api_key="growt_...",
    require_re_audit=True,  # blocks if re-audit fails
    allow_warn=False,       # only SAFE passes
)
```

### CI/CD integration

```python
# In your CI pipeline:
from mlflow_growt_gateway import GrowtGateway, GrowtGatewayError

gateway = GrowtGateway(api_key="growt_...", require_re_audit=True)

try:
    decision = gateway.require(model_name="my-model", version=new_version)
    print(f"PASSED: {decision.reason}")
    # promote the model...
except GrowtGatewayError as e:
    print(f"BLOCKED: {e}")
    exit(1)
```

### Soft check

```python
decision = gateway.check(model_name="my-model", version="3")
print(f"Allowed: {decision.allowed}")
print(f"Diagnosis: {decision.diagnosis}")
print(f"Source: {decision.source.value}")   # re_audit / mlflow_metrics / no_audit
print(f"Hash match: {decision.hash_match}") # True / False / None
print(f"Reason: {decision.reason}")
```

---

## How they work together

```
┌─────────────────┐     ┌──────────────┐     ┌─────────────────┐
│  Training Run   │     │  Growt API   │     │ Model Registry  │
│                 │     │              │     │                 │
│  evaluator      │────►│ /v1/audit/   │     │  Staging        │
│  .evaluate()    │     │  transfer    │     │       │         │
│                 │◄────│              │     │       ▼         │
│  logs to MLflow:│     │  diagnosis + │     │  ┌───────────┐  │
│  - diagnosis    │     │  coverage +  │     │  │  Gateway   │  │
│  - result_hash  │     │  consensus   │     │  │  .require()│  │
│  - features.json│     │              │     │  └─────┬─────┘  │
│                 │     │              │     │        │         │
│                 │     │  re-audit ◄──│─────│────────┘         │
│                 │     │  (same data) │     │  hash match?     │
│                 │     │              │────►│  ✓ → Production  │
└─────────────────┘     └──────────────┘     └─────────────────┘
```

1. **Evaluator** runs during training, calls Growt API, logs diagnosis + result hash + features to MLflow
2. **Gateway** downloads stored features, re-audits via API, compares hash
3. Hash match + SAFE diagnosis → promote. Mismatch or RED_FLAG → BLOCKED.

---

## All Growt Plugins

Open-source plugins and SDKs for the [Transfer Oracle](https://transferoracle.ai) structural AI auditing API.
Plugin code is MPL-2.0; API access is commercial and requires an [API key](https://transferoracle.ai/growt/plugins).

| Plugin | Platform | What it does |
|--------|----------|-------------|
| [growt-client](https://github.com/LeeSandberg/growt-client) | Core | Python client library |
| [growt-modelopt](https://github.com/LeeSandberg/growt-modelopt) | NVIDIA | ModelOpt quantization audit |
| [growt-quark](https://github.com/LeeSandberg/growt-quark) | AMD | Quark quantization audit |
| [growt-nemo](https://github.com/LeeSandberg/growt-nemo) | NVIDIA | NeMo / PyTorch Lightning callback |
| [growt-vllm](https://github.com/LeeSandberg/growt-vllm) | NVIDIA + AMD | vLLM inference monitor |
| [growt-triton](https://github.com/LeeSandberg/growt-triton) | NVIDIA | Triton Inference Server monitor |
| [growt-trt-validator](https://github.com/LeeSandberg/growt-trt-validator) | NVIDIA | TensorRT engine validator |
| [growt-tao](https://github.com/LeeSandberg/growt-tao) | NVIDIA | TAO Toolkit pipeline |
| [mlflow-growt](https://github.com/LeeSandberg/mlflow-growt) | MLflow | Evaluator + deployment gate |
| [growt-huggingface](https://github.com/LeeSandberg/growt-huggingface) | HuggingFace | TrainerCallback + Model Card |
| [growt-wandb](https://github.com/LeeSandberg/growt-wandb) | W&B | Callback + artifact + registry gate |
| [growt-airflow](https://github.com/LeeSandberg/growt-airflow) | Airflow | Pre-deployment audit operator |
| [growt-kubeflow](https://github.com/LeeSandberg/growt-kubeflow) | Kubeflow | Pipeline validation component |
| [growt-kserve](https://github.com/LeeSandberg/growt-kserve) | KServe | Pre-serve validation transformer |
| [growt-dagster](https://github.com/LeeSandberg/growt-dagster) | Dagster | Asset + resource for audit |
| [growt-dvc](https://github.com/LeeSandberg/growt-dvc) | DVC | Pre-push model validation |
| [growt-bentoml](https://github.com/LeeSandberg/growt-bentoml) | BentoML | Pre-serve validation hook |
| [growt-argo](https://github.com/LeeSandberg/growt-argo) | Argo | Workflow validation template |
| [growt-prefect](https://github.com/LeeSandberg/growt-prefect) | Prefect | Task + block for audit |
| [growt-clearml](https://github.com/LeeSandberg/growt-clearml) | ClearML | Pipeline step + callback |
| [growt-docker](https://github.com/LeeSandberg/growt-docker) | Docker/OCI | Audit metadata in containers |

**Links:** [API Docs](https://transferoracle.ai/growt/docs) · [Get API Key](https://transferoracle.ai/growt/plugins) · [LLM Benchmark](https://transferoracle.ai/growt/llm-benchmark) · [All Benchmarks](https://transferoracle.ai/benchmarks)
