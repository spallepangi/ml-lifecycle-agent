"""
Data validation — schema and statistical checks on a raw DataFrame.

Each check produces a ``CheckResult`` (name, passed, message, details).
The overall ``ValidationReport`` aggregates all checks and exposes
``passed`` (True only if every check passed) and ``to_dict()``.

Usage::

    validator = DataValidator(
        config={"null_threshold": 0.3, "min_rows": 50},
        target_column="label",
        raise_on_failure=True,
    )
    report = validator.validate(df)
    print(report.summary())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ValidationError(Exception):
    """Raised when validation fails and raise_on_failure=True."""


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class CheckResult:
    """Result of a single validation check."""

    name: str
    passed: bool
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "message": self.message,
            "details": self.details,
        }


@dataclass
class ValidationReport:
    """Aggregated results of all validation checks."""

    checks: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """True only when every check has passed."""
        return all(c.passed for c in self.checks)

    @property
    def failed_checks(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed]

    def summary(self) -> str:
        n_pass = sum(1 for c in self.checks if c.passed)
        n_fail = len(self.checks) - n_pass
        lines = [f"Validation {'PASSED' if self.passed else 'FAILED'} — {n_pass} passed, {n_fail} failed"]
        for c in self.failed_checks:
            lines.append(f"  FAIL  {c.name}: {c.message}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "n_checks": len(self.checks),
            "n_failed": len(self.failed_checks),
            "checks": [c.to_dict() for c in self.checks],
        }


# ---------------------------------------------------------------------------
# DataValidator
# ---------------------------------------------------------------------------

class DataValidator:
    """Validate a DataFrame against configurable statistical and schema checks.

    Args:
        config:           Validation config dict, typically from params.yaml
                          ``validation`` section. Keys:
                            - null_threshold (float): max allowed null fraction per column (default 0.5)
                            - min_rows (int): minimum required rows (default 10)
        target_column:    Name of the target/label column. Checked for presence.
        raise_on_failure: If True (default), raise ValidationError on first
                          failed check. If False, log a warning and continue.
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        target_column: str | None = None,
        raise_on_failure: bool = True,
    ) -> None:
        self.config: dict[str, Any] = config or {}
        self.target_column = target_column
        self.raise_on_failure = raise_on_failure

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def validate(self, df: pd.DataFrame) -> ValidationReport:
        """Run all checks and return a ValidationReport.

        Checks run (in order):
            1. Minimum row count
            2. No empty DataFrame (zero columns)
            3. Target column presence (if target_column is set)
            4. Per-column null fraction ≤ null_threshold
            5. Duplicate row count
            6. Dtype consistency (no mixed object cols that look numeric)

        Args:
            df: The DataFrame to validate.

        Returns:
            ValidationReport — call .passed for a single bool, .summary() for text.

        Raises:
            ValidationError: If any check fails and raise_on_failure=True.
        """
        logger.info("Running data validation", rows=len(df), cols=len(df.columns))
        report = ValidationReport()

        checks = [
            self._check_min_rows,
            self._check_has_columns,
            self._check_target_column,
            self._check_null_fractions,
            self._check_duplicates,
            self._check_numeric_disguised_as_object,
        ]

        for check_fn in checks:
            result = check_fn(df)
            report.checks.append(result)
            if not result.passed:
                logger.warning(
                    "Validation check failed",
                    check=result.name,
                    reason=result.message,
                )
                if self.raise_on_failure:
                    raise ValidationError(
                        f"Validation check '{result.name}' failed: {result.message}"
                    )

        status = "PASSED" if report.passed else "FAILED"
        logger.info(
            f"Validation {status}",
            n_checks=len(report.checks),
            n_failed=len(report.failed_checks),
        )
        return report

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def _check_min_rows(self, df: pd.DataFrame) -> CheckResult:
        min_rows: int = self.config.get("min_rows", 10)
        actual = len(df)
        passed = actual >= min_rows
        return CheckResult(
            name="min_rows",
            passed=passed,
            message=(
                f"DataFrame has {actual} rows (required ≥ {min_rows})"
                if passed
                else f"Too few rows: {actual} < {min_rows}"
            ),
            details={"actual": actual, "required": min_rows},
        )

    def _check_has_columns(self, df: pd.DataFrame) -> CheckResult:
        passed = len(df.columns) > 0
        return CheckResult(
            name="has_columns",
            passed=passed,
            message="DataFrame has columns" if passed else "DataFrame has zero columns",
            details={"n_cols": len(df.columns)},
        )

    def _check_target_column(self, df: pd.DataFrame) -> CheckResult:
        if self.target_column is None:
            return CheckResult(
                name="target_column",
                passed=True,
                message="No target column specified — skipped",
            )
        present = self.target_column in df.columns
        return CheckResult(
            name="target_column",
            passed=present,
            message=(
                f"Target column '{self.target_column}' found"
                if present
                else f"Target column '{self.target_column}' not found in {list(df.columns)}"
            ),
            details={"target_column": self.target_column, "columns": list(df.columns)},
        )

    def _check_null_fractions(self, df: pd.DataFrame) -> CheckResult:
        threshold: float = self.config.get("null_threshold", 0.5)
        if len(df) == 0:
            return CheckResult(
                name="null_fractions",
                passed=True,
                message="Skipped — empty DataFrame",
            )
        null_fracs = (df.isnull().sum() / len(df)).to_dict()
        violating = {col: round(frac, 4) for col, frac in null_fracs.items() if frac > threshold}
        passed = len(violating) == 0
        return CheckResult(
            name="null_fractions",
            passed=passed,
            message=(
                f"All columns below null threshold ({threshold:.0%})"
                if passed
                else f"{len(violating)} column(s) exceed null threshold {threshold:.0%}: {violating}"
            ),
            details={
                "threshold": threshold,
                "violating_columns": violating,
                "all_null_fractions": {c: round(f, 4) for c, f in null_fracs.items()},
            },
        )

    def _check_duplicates(self, df: pd.DataFrame) -> CheckResult:
        n_dups = int(df.duplicated().sum())
        dup_pct = round(n_dups / max(len(df), 1), 4)
        passed = n_dups == 0
        return CheckResult(
            name="duplicates",
            passed=passed,
            message=(
                "No duplicate rows found"
                if passed
                else f"{n_dups} duplicate rows detected ({dup_pct:.1%} of data)"
            ),
            details={"duplicate_rows": n_dups, "duplicate_pct": dup_pct},
        )

    def _check_numeric_disguised_as_object(self, df: pd.DataFrame) -> CheckResult:
        """Flag object columns whose values are ≥90% parseable as numbers."""
        suspicious: list[str] = []
        for col in df.select_dtypes(include="object").columns:
            sample = df[col].dropna().head(200)
            if len(sample) == 0:
                continue
            try:
                converted = pd.to_numeric(sample, errors="coerce")
                numeric_pct = converted.notna().mean()
                if numeric_pct >= 0.9:
                    suspicious.append(col)
            except Exception:  # noqa: BLE001
                pass

        passed = len(suspicious) == 0
        return CheckResult(
            name="numeric_disguised_as_object",
            passed=passed,
            message=(
                "No object columns appear to be numeric"
                if passed
                else f"Columns may need numeric casting: {suspicious}"
            ),
            details={"suspicious_columns": suspicious},
        )
