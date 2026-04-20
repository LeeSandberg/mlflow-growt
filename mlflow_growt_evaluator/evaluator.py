"""Growt MLflow Evaluator — runs structural transfer audit during mlflow.evaluate().

Logs all results as MLflow metrics/params so the Gateway can read them.
NEVER fails silently — every error raises or logs a loud warning.
"""

from __future__ import annotations

import hashlib
import json
import logging
import warnings
from typing import Any, Optional

import mlflow
from growt_client import GrowtClient, AuditResult, format_audit_report

logger = logging.getLogger("growt.mlflow.evaluator")


class GrowtEvaluationError(Exception):
    """Raised when a Growt audit fails during MLflow evaluation."""


def _compute_result_hash(diagnosis: str, coverage_pct: float, n_flagged: int) -> str:
    """Deterministic hash of key audit fields for tamper detection by the Gateway."""
    payload = json.dumps({
        "diagnosis": diagnosis,
        "coverage_pct": round(coverage_pct, 4),
        "n_flagged_samples": n_flagged,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class GrowtEvaluator:
    """MLflow-compatible evaluator that runs a Growt structural transfer audit.

    Usage::

        evaluator = GrowtEvaluator(api_key="growt_...")

        with mlflow.start_run():
            result = evaluator.evaluate(
                features_train=X_train.tolist(),
                labels_train=y_train.tolist(),
                features_deploy=X_deploy.tolist(),
            )

    All results are logged to the active MLflow run:
        - ``growt_diagnosis`` (param): SAFE / RED_FLAG / BAD_MODEL / UNDERTRAINED / INCONCLUSIVE
        - ``growt_safe_to_deploy`` (param): true / false / null
        - ``growt_result_hash`` (param): sha256 hash for Gateway tamper detection
        - ``growt_coverage_pct`` (metric): structural coverage 0.0–1.0
        - ``growt_flagged_samples`` (metric): number of consensus-flagged samples
        - ``growt_consensus_high_pct`` (metric): % samples with HIGH structural confidence

    Errors are NEVER silent. If the audit cannot complete, this raises
    ``GrowtEvaluationError`` so your experiment run fails loudly.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_url: str = "https://api.transferoracle.ai",
        fail_on_red: bool = False,
        log_report: bool = True,
        store_features: bool = True,
    ) -> None:
        """
        Args:
            api_key: Growt API key. Get 1,000 free credits at
                https://transferoracle.ai/growt/account
            api_url: API base URL.
            fail_on_red: If True, raise ``GrowtEvaluationError`` when
                diagnosis is RED_FLAG. Default False (logs warning instead).
            log_report: If True, log the full text report as an MLflow artifact.
            store_features: If True, store feature data as MLflow artifacts
                so the Gateway can re-audit for tamper-proof verification.
        """
        if not api_key:
            raise GrowtEvaluationError(
                "Growt API key is required. "
                "Get 1,000 free credits at https://transferoracle.ai/growt/account"
            )
        self._client = GrowtClient(api_url=api_url, api_key=api_key)
        self._fail_on_red = fail_on_red
        self._log_report = log_report
        self._store_features = store_features

    def evaluate(
        self,
        features_train: list[list[float]],
        labels_train: list[int | str],
        features_deploy: list[list[float]],
        labels_deploy: Optional[list[int | str]] = None,
        val_accuracy: Optional[float] = None,
    ) -> AuditResult:
        """Run the Growt audit and log everything to the active MLflow run.

        Returns the ``AuditResult`` for programmatic access.
        Raises ``GrowtEvaluationError`` on any failure — never silent.
        """
        # Verify active run BEFORE calling API (fail fast)
        run = mlflow.active_run()
        if run is None:
            raise GrowtEvaluationError(
                "No active MLflow run. Call this inside mlflow.start_run() "
                "or use mlflow.evaluate(). Growt will NOT silently skip logging."
            )

        try:
            result = self._client.audit_transfer(
                features_train=features_train,
                labels_train=labels_train,
                features_deploy=features_deploy,
                labels_deploy=labels_deploy,
                val_accuracy=val_accuracy,
            )
        except Exception as exc:
            raise GrowtEvaluationError(
                f"Growt audit API call failed: {exc}. "
                "Check your API key and network connection. "
                "Docs: https://transferoracle.ai/growt/docs"
            ) from exc

        self._log_to_mlflow(
            result, run,
            features_train=features_train,
            labels_train=labels_train,
            features_deploy=features_deploy,
            labels_deploy=labels_deploy,
        )
        return result

    def _log_to_mlflow(
        self,
        result: AuditResult,
        run: mlflow.ActiveRun,
        features_train: list[list[float]],
        labels_train: list[int | str],
        features_deploy: list[list[float]],
        labels_deploy: Optional[list[int | str]] = None,
    ) -> None:
        """Log audit results to the active MLflow run."""
        diagnosis = result.diagnosis or "INCONCLUSIVE"
        coverage_pct = result.coverage_pct or 0.0

        # Params — strings for Gateway to read
        mlflow.log_param("growt_diagnosis", diagnosis)
        mlflow.log_param("growt_safe_to_deploy", str(result.safe_to_deploy).lower())

        # Result hash for tamper detection
        result_hash = _compute_result_hash(diagnosis, coverage_pct, result.n_flagged_samples)
        mlflow.log_param("growt_result_hash", result_hash)

        # Metrics — numeric for MLflow UI charts
        mlflow.log_metric("growt_coverage_pct", coverage_pct)
        mlflow.log_metric("growt_flagged_samples", result.n_flagged_samples)

        # Transfer oracle score (if available)
        if result.transfer_oracle is not None:
            mlflow.log_metric("growt_transfer_oracle", result.transfer_oracle)

        # Consensus quality from raw data
        raw_consensus = result.raw.get("consensus", {})
        if isinstance(raw_consensus, dict):
            pct_high = raw_consensus.get("pct_high")
            if pct_high is not None:
                mlflow.log_metric("growt_consensus_high_pct", pct_high)
            pct_low = raw_consensus.get("pct_low")
            if pct_low is not None:
                mlflow.log_metric("growt_consensus_low_pct", pct_low)

        # Per-class coverage from raw data
        raw_per_class = result.raw.get("per_class")
        if raw_per_class and isinstance(raw_per_class, list):
            for cls in raw_per_class:
                if isinstance(cls, dict):
                    label = cls.get("class", cls.get("label", "unknown"))
                    cls_coverage = cls.get("coverage_pct", cls.get("coverage"))
                    if cls_coverage is not None:
                        mlflow.log_metric(f"growt_coverage_class_{label}", cls_coverage)

        # Classes at risk
        if result.classes_at_risk:
            mlflow.log_param("growt_classes_at_risk", ",".join(str(c) for c in result.classes_at_risk))

        # Full text report as artifact
        if self._log_report:
            report = format_audit_report(result)
            mlflow.log_text(report, "growt_audit_report.txt")

        # Store raw JSON for programmatic access
        mlflow.log_text(json.dumps(result.raw, indent=2, default=str), "growt_audit_raw.json")

        # Store features for Gateway re-audit (tamper-proof verification)
        if self._store_features:
            feature_data = {
                "features_train": features_train,
                "labels_train": labels_train,
                "features_deploy": features_deploy,
            }
            if labels_deploy is not None:
                feature_data["labels_deploy"] = labels_deploy
            mlflow.log_text(json.dumps(feature_data), "growt_audit_features.json")

        logger.info(
            "Growt audit logged to MLflow run %s: diagnosis=%s coverage=%.2f flagged=%d",
            run.info.run_id, diagnosis, coverage_pct, result.n_flagged_samples,
        )

        # Loud failure on RED_FLAG
        if diagnosis == "RED_FLAG":
            msg = (
                f"Growt audit diagnosis: RED_FLAG — coverage={coverage_pct:.2f}, "
                f"flagged_samples={result.n_flagged_samples}, "
                f"classes_at_risk={result.classes_at_risk}. "
                f"Recommendations: {[r if isinstance(r, str) else r.get('action', str(r)) for r in result.recommendations]}"
            )
            if self._fail_on_red:
                raise GrowtEvaluationError(msg)
            else:
                warnings.warn(msg, stacklevel=2)
                logger.warning(msg)

        elif diagnosis in ("BAD_MODEL", "UNDERTRAINED"):
            msg = (
                f"Growt audit diagnosis: {diagnosis} — coverage={coverage_pct:.2f}. "
                f"This model has structural problems. Review before deploying."
            )
            warnings.warn(msg, stacklevel=2)
            logger.warning(msg)

        elif diagnosis == "INCONCLUSIVE":
            msg = (
                f"Growt audit diagnosis: INCONCLUSIVE — coverage={coverage_pct:.2f}. "
                f"The audit could not determine a clear verdict. "
                f"This usually means insufficient data or unusual distribution shape."
            )
            warnings.warn(msg, stacklevel=2)
            logger.warning(msg)


def growt_evaluate(
    features_train: list[list[float]],
    labels_train: list[int | str],
    features_deploy: list[list[float]],
    labels_deploy: Optional[list[int | str]] = None,
    val_accuracy: Optional[float] = None,
    api_key: Optional[str] = None,
    api_url: str = "https://api.transferoracle.ai",
    fail_on_red: bool = False,
    log_report: bool = True,
    store_features: bool = True,
) -> AuditResult:
    """Convenience function — create evaluator + run audit in one call.

    Requires an active MLflow run. Example::

        with mlflow.start_run():
            result = growt_evaluate(
                features_train=X_train.tolist(),
                labels_train=y_train.tolist(),
                features_deploy=X_deploy.tolist(),
                api_key="growt_...",
            )
            if result.diagnosis == "RED_FLAG":
                print("Do NOT deploy this model")

    Get 1,000 free API credits at https://transferoracle.ai/growt/account
    """
    evaluator = GrowtEvaluator(
        api_key=api_key,
        api_url=api_url,
        fail_on_red=fail_on_red,
        log_report=log_report,
        store_features=store_features,
    )
    return evaluator.evaluate(
        features_train=features_train,
        labels_train=labels_train,
        features_deploy=features_deploy,
        labels_deploy=labels_deploy,
        val_accuracy=val_accuracy,
    )
