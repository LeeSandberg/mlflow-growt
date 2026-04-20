"""Growt MLflow Deployment Gateway — blocks model promotion if audit fails.

Three verification modes (checked in order):
1. Re-audit (source of truth) — re-runs the audit from stored features,
   compares result hash. Cannot be faked by editing MLflow metadata.
2. MLflow metrics — reads growt_diagnosis from the run. Fast but metadata
   can be edited by anyone with MLflow write access.
3. Fail-closed — if no audit data exists at all, promotion is BLOCKED.

NEVER fails silently. Every decision is logged with full context.
"""

from __future__ import annotations

import hashlib
import json
import logging
import warnings
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from mlflow.tracking import MlflowClient
from growt_client import GrowtClient

logger = logging.getLogger("growt.mlflow.gateway")


class GrowtGatewayError(Exception):
    """Raised when the gateway blocks a model promotion."""


class VerificationSource(Enum):
    """Where the verdict came from."""
    RE_AUDIT = "re_audit"
    MLFLOW_METRICS = "mlflow_metrics"
    NO_AUDIT = "no_audit"


@dataclass
class GatewayDecision:
    """Result of a gateway check."""
    allowed: bool
    diagnosis: str
    source: VerificationSource
    reason: str
    coverage_pct: Optional[float] = None
    n_flagged_samples: int = 0
    hash_match: Optional[bool] = None


# Diagnoses that block deployment
_BLOCK_DIAGNOSES = {"RED_FLAG", "BAD_MODEL"}
_WARN_DIAGNOSES = {"UNDERTRAINED", "INCONCLUSIVE"}
_SAFE_DIAGNOSES = {"SAFE"}


def _compute_result_hash(diagnosis: str, coverage_pct: float, n_flagged: int) -> str:
    """Same hash function as the evaluator — must stay in sync."""
    payload = json.dumps({
        "diagnosis": diagnosis,
        "coverage_pct": round(coverage_pct, 4),
        "n_flagged_samples": n_flagged,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class GrowtGateway:
    """Deployment gate for MLflow Model Registry.

    Checks whether a model version has passed a Growt structural transfer
    audit before allowing promotion to a target stage (e.g. Production).

    Verification order:
        1. **Re-audit** — if ``growt_audit_features.json`` is stored as an
           artifact, re-run the audit and compare the result hash against
           ``growt_result_hash`` logged by the evaluator. If the hash matches,
           the original result is confirmed. If it doesn't, someone tampered
           with the MLflow metadata. Requires an API key with credits.
        2. **MLflow metrics** — fall back to reading ``growt_diagnosis``
           from run params. Used when re-audit is not possible.
        3. **Fail-closed** — if no ``growt_diagnosis`` exists on the run,
           promotion is BLOCKED. No audit = no deploy.

    Usage::

        gateway = GrowtGateway(api_key="growt_...")

        # Before promoting a model version:
        decision = gateway.check(model_name="my-model", version="3")
        if not decision.allowed:
            print(f"BLOCKED: {decision.reason}")

        # Or use as a hard gate (raises on failure):
        gateway.require(model_name="my-model", version="3")

    Get 1,000 free API credits at https://transferoracle.ai/growt/account
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_url: str = "https://api.transferoracle.ai",
        allow_warn: bool = True,
        require_re_audit: bool = False,
    ) -> None:
        """
        Args:
            api_key: Growt API key for re-audit verification.
                Get 1,000 free credits at https://transferoracle.ai/growt/account
            api_url: API base URL.
            allow_warn: If True, UNDERTRAINED/INCONCLUSIVE models can be
                promoted (with a warning). If False, only SAFE passes.
            require_re_audit: If True, NEVER fall back to MLflow metrics —
                always re-audit from stored features. Blocks if features
                are missing or API is unreachable. Use in production.
        """
        self._client: Optional[GrowtClient] = None
        if api_key:
            self._client = GrowtClient(api_url=api_url, api_key=api_key)
        self._allow_warn = allow_warn
        self._require_re_audit = require_re_audit
        self._mlflow = MlflowClient()

    def check(self, model_name: str, version: str) -> GatewayDecision:
        """Check whether a model version is safe to promote.

        Returns a ``GatewayDecision`` with the diagnosis, source, and reason.
        NEVER returns silently on error — always provides a clear decision.
        """
        # Get the run that produced this model version
        try:
            mv = self._mlflow.get_model_version(name=model_name, version=version)
        except Exception as exc:
            return GatewayDecision(
                allowed=False,
                diagnosis="ERROR",
                source=VerificationSource.NO_AUDIT,
                reason=f"Cannot find model version {model_name}/v{version}: {exc}",
            )

        run_id = mv.run_id
        if not run_id:
            return GatewayDecision(
                allowed=False,
                diagnosis="NO_RUN",
                source=VerificationSource.NO_AUDIT,
                reason=(
                    f"Model {model_name}/v{version} has no associated run. "
                    "Cannot verify audit. BLOCKED (fail-closed)."
                ),
            )

        # Read run data
        try:
            run = self._mlflow.get_run(run_id)
        except Exception as exc:
            return GatewayDecision(
                allowed=False,
                diagnosis="ERROR",
                source=VerificationSource.NO_AUDIT,
                reason=f"Cannot read run {run_id}: {exc}",
            )

        params = run.data.params
        metrics = run.data.metrics

        # ----- Path 1: Re-audit from stored features (source of truth) -----
        if self._client:
            decision = self._try_re_audit(run_id, params, model_name, version)
            if decision is not None:
                return decision
            # Re-audit failed — fall through unless strict mode
            if self._require_re_audit:
                return GatewayDecision(
                    allowed=False,
                    diagnosis="RE_AUDIT_FAILED",
                    source=VerificationSource.RE_AUDIT,
                    reason=(
                        f"Re-audit failed for {model_name}/v{version} and "
                        f"require_re_audit=True. Features may be missing or "
                        f"API unreachable. BLOCKED."
                    ),
                )

        elif self._require_re_audit:
            return GatewayDecision(
                allowed=False,
                diagnosis="NO_API_KEY",
                source=VerificationSource.RE_AUDIT,
                reason=(
                    "require_re_audit=True but no api_key provided. "
                    "Cannot verify audit. BLOCKED."
                ),
            )

        # ----- Path 2: MLflow metrics fallback -----
        diagnosis = params.get("growt_diagnosis")
        if diagnosis:
            coverage_pct = metrics.get("growt_coverage_pct")
            n_flagged = int(metrics.get("growt_flagged_samples", 0))

            logger.info(
                "Using MLflow metrics for %s/v%s: diagnosis=%s coverage=%s "
                "(NOTE: MLflow metadata can be edited — use re-audit for production)",
                model_name, version, diagnosis, coverage_pct,
            )

            return self._make_decision(
                diagnosis=diagnosis,
                source=VerificationSource.MLFLOW_METRICS,
                model_name=model_name,
                version=version,
                coverage_pct=coverage_pct,
                n_flagged_samples=n_flagged,
                note="Verified via MLflow metrics (not re-audit). Metadata could be tampered.",
            )

        # ----- Path 3: No audit at all — FAIL CLOSED -----
        reason = (
            f"Model {model_name}/v{version} (run {run_id}) has NO Growt audit. "
            f"No growt_diagnosis found in run params. "
            f"BLOCKED — no audit means no deploy. "
            f"Run the Growt evaluator during training: "
            f"pip install mlflow-growt-evaluator"
        )
        logger.error(reason)
        return GatewayDecision(
            allowed=False,
            diagnosis="NO_AUDIT",
            source=VerificationSource.NO_AUDIT,
            reason=reason,
        )

    def _try_re_audit(
        self,
        run_id: str,
        params: dict[str, str],
        model_name: str,
        version: str,
    ) -> Optional[GatewayDecision]:
        """Try to re-audit from stored features. Returns None if not possible."""
        assert self._client is not None

        # Download stored features artifact
        try:
            artifact_path = self._mlflow.download_artifacts(run_id, "growt_audit_features.json")
            with open(artifact_path) as f:
                feature_data = json.load(f)
        except Exception as exc:
            logger.warning(
                "Cannot download growt_audit_features.json for run %s: %s. "
                "Store features during evaluation (store_features=True) to enable re-audit.",
                run_id, exc,
            )
            return None

        # Re-run the audit
        try:
            result = self._client.audit_transfer(
                features_train=feature_data["features_train"],
                labels_train=feature_data["labels_train"],
                features_deploy=feature_data["features_deploy"],
                labels_deploy=feature_data.get("labels_deploy"),
            )
        except Exception as exc:
            logger.warning("Re-audit API call failed for %s/v%s: %s", model_name, version, exc)
            return None

        # Compare result hash
        re_diagnosis = result.diagnosis or "INCONCLUSIVE"
        re_coverage = result.coverage_pct or 0.0
        re_hash = _compute_result_hash(re_diagnosis, re_coverage, result.n_flagged_samples)
        original_hash = params.get("growt_result_hash", "")
        hash_match = re_hash == original_hash

        if not hash_match:
            logger.warning(
                "TAMPER DETECTED for %s/v%s: re-audit hash %s != stored hash %s. "
                "Someone may have edited MLflow metadata after the original audit.",
                model_name, version, re_hash, original_hash,
            )
            # Use the RE-AUDIT result (it's the truth), not the stored one
            return GatewayDecision(
                allowed=False,
                diagnosis=re_diagnosis,
                source=VerificationSource.RE_AUDIT,
                reason=(
                    f"TAMPER DETECTED: {model_name}/v{version} re-audit hash mismatch. "
                    f"Re-audit diagnosis: {re_diagnosis}, stored hash: {original_hash}, "
                    f"re-audit hash: {re_hash}. BLOCKED — results were modified after audit."
                ),
                coverage_pct=re_coverage,
                n_flagged_samples=result.n_flagged_samples,
                hash_match=False,
            )

        logger.info(
            "Re-audit verified %s/v%s: diagnosis=%s hash=%s (MATCH)",
            model_name, version, re_diagnosis, re_hash,
        )

        return self._make_decision(
            diagnosis=re_diagnosis,
            source=VerificationSource.RE_AUDIT,
            model_name=model_name,
            version=version,
            coverage_pct=re_coverage,
            n_flagged_samples=result.n_flagged_samples,
            note=f"Verified via re-audit (hash match: {re_hash}). Tamper-proof.",
            hash_match=True,
        )

    def _make_decision(
        self,
        diagnosis: str,
        source: VerificationSource,
        model_name: str,
        version: str,
        coverage_pct: Optional[float] = None,
        n_flagged_samples: int = 0,
        note: str = "",
        hash_match: Optional[bool] = None,
    ) -> GatewayDecision:
        """Convert a diagnosis string into an allow/block decision."""
        diag_upper = diagnosis.upper()

        if diag_upper in _SAFE_DIAGNOSES:
            return GatewayDecision(
                allowed=True,
                diagnosis=diag_upper,
                source=source,
                reason=f"{model_name}/v{version}: SAFE. {note}",
                coverage_pct=coverage_pct,
                n_flagged_samples=n_flagged_samples,
                hash_match=hash_match,
            )

        if diag_upper in _WARN_DIAGNOSES:
            msg = (
                f"{model_name}/v{version}: {diag_upper} — "
                f"coverage={coverage_pct}, flagged={n_flagged_samples}. "
                f"Review recommended before production. {note}"
            )
            if self._allow_warn:
                warnings.warn(msg, stacklevel=3)
                logger.warning(msg)
                return GatewayDecision(
                    allowed=True,
                    diagnosis=diag_upper,
                    source=source,
                    reason=f"ALLOWED with warning: {msg}",
                    coverage_pct=coverage_pct,
                    n_flagged_samples=n_flagged_samples,
                    hash_match=hash_match,
                )
            else:
                return GatewayDecision(
                    allowed=False,
                    diagnosis=diag_upper,
                    source=source,
                    reason=f"BLOCKED (allow_warn=False): {msg}",
                    coverage_pct=coverage_pct,
                    n_flagged_samples=n_flagged_samples,
                    hash_match=hash_match,
                )

        if diag_upper in _BLOCK_DIAGNOSES:
            return GatewayDecision(
                allowed=False,
                diagnosis=diag_upper,
                source=source,
                reason=(
                    f"{model_name}/v{version}: {diag_upper} — "
                    f"coverage={coverage_pct}, flagged={n_flagged_samples}. "
                    f"Deployment BLOCKED. {note}"
                ),
                coverage_pct=coverage_pct,
                n_flagged_samples=n_flagged_samples,
                hash_match=hash_match,
            )

        # Unknown diagnosis — fail closed
        return GatewayDecision(
            allowed=False,
            diagnosis=diag_upper,
            source=source,
            reason=(
                f"{model_name}/v{version}: Unknown diagnosis '{diagnosis}'. "
                f"BLOCKED (fail-closed). {note}"
            ),
            coverage_pct=coverage_pct,
            n_flagged_samples=n_flagged_samples,
            hash_match=hash_match,
        )

    def require(self, model_name: str, version: str) -> GatewayDecision:
        """Hard gate — raises ``GrowtGatewayError`` if promotion is blocked.

        Use this in CI/CD pipelines::

            gateway = GrowtGateway(api_key="growt_...", require_re_audit=True)
            gateway.require(model_name="fraud-detector", version="12")
            # If we get here, it's safe to promote
            client.transition_model_version_stage("fraud-detector", "12", "Production")
        """
        decision = self.check(model_name=model_name, version=version)
        if not decision.allowed:
            raise GrowtGatewayError(decision.reason)

        logger.info("Gateway PASSED: %s", decision.reason)
        return decision
