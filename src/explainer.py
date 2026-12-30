"""Per-application explanations for the credit risk model.

``CreditRiskPredictor`` answers *what* the decision is. This module answers
*why*: how much each input pushed the score towards default or away from it.

Contributions come from XGBoost's own TreeSHAP implementation.

Two properties of the output matter to every caller:

* Contributions are in **log-odds**, not probability. They add up exactly
  (``base_value + sum(contributions) == raw margin``), which is what makes the
  grouping below legitimate. They cannot be read as shares of the probability:
  the sigmoid is non-linear, so the same log-odds step moves P(default) a lot in
  the middle of the range and almost nothing at the extremes. To quote a
  probability, subtract in log-odds and convert at the end.
* The sigmoid is monotonic, so **signs and ranking are always safe to report**
  even though magnitudes are not directly translatable.
"""

import logging

import numpy as np
import xgboost as xgb

from src.predictor import CreditRiskPredictor

logger = logging.getLogger(__name__)


REASON_GROUPS: dict[str, tuple[str, ...]] = {
    "affordability": ("person_income", "loan_amnt", "loan_percent_income"),
    "loan_grade": (
        "loan_grade_A",
        "loan_grade_B",
        "loan_grade_C",
        "loan_grade_D",
        "loan_grade_E",
        "loan_grade_F",
        "loan_grade_G",
    ),
    "interest_rate": ("loan_int_rate",),
    "stability": (
        "person_emp_length",
        "person_age",
        "person_home_ownership_MORTGAGE",
        "person_home_ownership_OTHER",
        "person_home_ownership_OWN",
        "person_home_ownership_RENT",
    ),
    "loan_purpose": (
        "loan_intent_DEBTCONSOLIDATION",
        "loan_intent_EDUCATION",
        "loan_intent_HOMEIMPROVEMENT",
        "loan_intent_MEDICAL",
        "loan_intent_PERSONAL",
        "loan_intent_VENTURE",
    ),
    "credit_history": ("default_flag",),
}

_ONE_HOT_FIELDS = ("person_home_ownership", "loan_grade", "loan_intent")


class RiskExplainer:
    """Explains a single scored application in terms of reason codes.

    Takes an already-built predictor so the bundle -- model, preprocessor,
    feature names, threshold -- stays loaded once and cannot drift between the
    score and its explanation.
    """

    def __init__(self, predictor: CreditRiskPredictor):
        """
        Args:
            predictor: An initialised predictor holding the promoted bundle.

        Raises:
            TypeError: The model is not a native XGBoost estimator, so exact
                TreeSHAP is unavailable (an MLflow ``pyfunc`` wrapper, say).
            ValueError: ``REASON_GROUPS`` does not cover exactly the features
                the loaded bundle expects.
        """
        if not hasattr(predictor.model, "get_booster"):
            raise TypeError(
                f"RiskExplainer needs a native XGBoost model, got "
                f"{type(predictor.model).__name__}. Load the bundle with "
                f"use_mlflow=False, or unwrap the pyfunc model first."
            )

        self.predictor = predictor
        self.booster = predictor.model.get_booster()
        self.feature_names = list(predictor.feature_names)

        # A retrain that changes the feature list must fail here rather than
        # silently leaving one of them out of every explanation.
        grouped = [name for names in REASON_GROUPS.values() for name in names]
        missing = set(self.feature_names) - set(grouped)
        unknown = set(grouped) - set(self.feature_names)
        if missing or unknown:
            raise ValueError(
                f"REASON_GROUPS does not match the loaded bundle. "
                f"Ungrouped features: {sorted(missing) or 'none'}. "
                f"Grouped but not in the model: {sorted(unknown) or 'none'}."
            )

    def explain(self, features: dict) -> dict:
        """Break a single application's score down into reason codes.

        Args:
            features: Raw application, same shape ``predictor.predict`` takes.

        Returns:
            Dict with the raw application echoed back, the model's baseline,
            the resulting probability, and contributions per reason code
            (sorted by magnitude, strongest first) and per feature.
        """
        X = self.predictor.preprocessor.preprocess(features)
        contribs = self.booster.predict(
            xgb.DMatrix(X, feature_names=self.feature_names), pred_contribs=True
        )[0]

        # Last column is the base value: the model's expected log-odds over the
        # training data. Every contribution is relative to it, not absolute.
        base_value = float(contribs[-1])
        per_feature = {
            name: float(value)
            for name, value in zip(self.feature_names, contribs[:-1], strict=True)
        }
        margin = base_value + sum(per_feature.values())

        groups = [
            {
                "reason": code,
                "contribution": sum(per_feature[name] for name in names),
            }
            for code, names in REASON_GROUPS.items()
        ]
        for group in groups:
            group["direction"] = (
                "increases_risk" if group["contribution"] > 0 else "decreases_risk"
            )
        groups.sort(key=lambda g: abs(g["contribution"]), reverse=True)

        return {
            # Echoed whole: contributions describe the effect of a value, never
            # the value itself, and the scaled features the model sees are not
            # something to show a human.
            "application": dict(features),
            "base_value": base_value,
            "base_probability": _sigmoid(base_value),
            "margin": margin,
            # Derived from the same margin as the contributions, so the
            # explanation can never disagree with the number it explains.
            "probability_default": _sigmoid(margin),
            "threshold_used": float(self.predictor.threshold),
            "reason_codes": groups,
            "feature_contributions": per_feature,
        }

    def explain_payload(self, features: dict) -> dict:
        """Explain an application and shape it the way every caller reports it.

        Shared by the MCP tool and the HTTP endpoint so the two cannot drift.

        Args:
            features: Raw application, same shape ``predictor.predict`` takes.

        Returns:
            The probability, the threshold, the decision between them, the
            average applicant's probability and the reason codes, strongest
            first. Each reason carries the contribution of every application
            field in it, because a field can pull against its group.
        """
        result = self.explain(features)
        return {
            "probability_default": round(result["probability_default"], 4),
            "threshold": result["threshold_used"],
            "decision": (
                "reject"
                if result["probability_default"] >= result["threshold_used"]
                else "approve"
            ),
            "average_applicant_probability": round(result["base_probability"], 4),
            "reason_codes": [
                {
                    "reason": group["reason"],
                    "contribution": round(group["contribution"], 4),
                    "direction": group["direction"],
                    "facts": {
                        field: round(value, 4)
                        for field, value in _by_field(
                            result["feature_contributions"],
                            REASON_GROUPS[group["reason"]],
                        ).items()
                    },
                }
                for group in result["reason_codes"]
            ],
        }


def _by_field(contributions: dict[str, float], names: tuple[str, ...]) -> dict:
    """Add up the contributions of the model columns behind each application field.

    A categorical field is several one-hot columns, and the absent categories
    contribute too, so only their sum is the effect of the applicant's value.
    """
    totals: dict[str, float] = {}
    for name in names:
        field = next((f for f in _ONE_HOT_FIELDS if name.startswith(f"{f}_")), name)
        if name == "default_flag":
            field = "cb_person_default_on_file"
        totals[field] = totals.get(field, 0.0) + contributions[name]
    return totals


def _sigmoid(margin: float) -> float:
    """Convert log-odds to probability."""
    return float(1.0 / (1.0 + np.exp(-margin)))
