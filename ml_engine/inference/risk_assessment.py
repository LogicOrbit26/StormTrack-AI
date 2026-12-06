
"""
StormTrack-AI
Experimental Intensity-Based Risk Assessment

Uses:
1. Predicted wind speed (knots)
2. Atmospheric pressure (mb)
3. Cyclone lifecycle stage

This is a rule-based research prototype.
It is NOT an official disaster warning system.
"""

import math


MODEL_STATUS = "experimental_rule_based"
ASSESSMENT_TYPE = "intensity_based_indicator"


def assess_intensity_risk(
    wind_speed_knots,
    pressure_mb,
    stage=None,
    wind_change_6h=None
):
    """
    Estimate an intensity-based risk level.

    Returns:
        Dictionary containing risk level, factors and warnings.
    """

    # --------------------------------------------------
    # 1. Validate wind speed
    # --------------------------------------------------

    try:
        wind = float(wind_speed_knots)
    except (TypeError, ValueError):
        raise ValueError("Wind speed must be a valid number.")

    if not math.isfinite(wind) or wind < 0:
        raise ValueError("Wind speed must be finite and non-negative.")

    # --------------------------------------------------
    # 2. Validate atmospheric pressure
    # --------------------------------------------------

    try:
        pressure = float(pressure_mb)
    except (TypeError, ValueError):
        raise ValueError("Pressure must be a valid number.")

    if not math.isfinite(pressure) or pressure <= 0:
        raise ValueError("Pressure must be finite and positive.")

    # --------------------------------------------------
    # 3. Validate optional wind change
    # --------------------------------------------------

    if wind_change_6h is not None:
        try:
            wind_change_6h = float(wind_change_6h)
        except (TypeError, ValueError):
            raise ValueError("Wind change must be a valid number.")

        if not math.isfinite(wind_change_6h):
            raise ValueError("Wind change must be finite.")

    # --------------------------------------------------
    # 4. Normalize cyclone stage
    # --------------------------------------------------

    valid_stages = ["Developing", "Mature", "Weakening"]

    if stage is not None:
        stage = str(stage).strip().capitalize()

        if stage not in valid_stages:
            raise ValueError(
                "Stage must be Developing, Mature, Weakening or None."
            )

    # --------------------------------------------------
    # 5. Estimate intensity-based risk
    # --------------------------------------------------

    # Indicative prototype thresholds, not official risk levels.

    if wind < 34:
        risk_level = "Low Risk"
        description = (
            "The predicted wind intensity is relatively low "
            "under this prototype's thresholds."
        )

    elif wind < 64:
        risk_level = "Moderate Watch"
        description = (
            "The predicted wind intensity indicates an elevated "
            "intensity-based watch level."
        )

    else:
        risk_level = "High Risk"
        description = (
            "The predicted wind intensity is high under this "
            "prototype's thresholds."
        )

    # --------------------------------------------------
    # 6. Collect assessment factors
    # --------------------------------------------------

    factors = [
        f"Predicted wind speed: {wind:.2f} knots",
        f"Predicted atmospheric pressure: {pressure:.2f} mb"
    ]

    if stage is not None:
        factors.append(f"Cyclone stage: {stage}")
    else:
        factors.append("Cyclone stage: unavailable")

    if wind_change_6h is not None:

        factors.append(
            f"Six-hour wind change: {wind_change_6h:.2f} knots"
        )

        if wind_change_6h > 0:
            factors.append("Wind intensity has increased.")

        elif wind_change_6h < 0:
            factors.append("Wind intensity has decreased.")

        else:
            factors.append("Wind intensity has remained stable.")

    # --------------------------------------------------
    # 7. Return result
    # --------------------------------------------------

    return {
        "risk_level": risk_level,
        "description": description,
        "assessment_type": ASSESSMENT_TYPE,
        "model_status": MODEL_STATUS,
        "input_values": {
            "wind_speed_knots": round(wind, 2),
            "pressure_mb": round(pressure, 2),
            "stage": stage,
            "wind_change_6h": (
                round(wind_change_6h, 2)
                if wind_change_6h is not None
                else None
            )
        },
        "factors": factors,
        "limitations": [
            "Does not include cyclone trajectory.",
            "Does not include population or infrastructure exposure.",
            "Does not include geographical vulnerability.",
            "Does not represent an official disaster warning."
        ],
        "warning": (
            "Experimental intensity-based indicator only. "
            "Not validated for operational disaster-risk assessment."
        )
    }


# ------------------------------------------------------
# STANDALONE TEST
# ------------------------------------------------------

if __name__ == "__main__":

    result = assess_intensity_risk(
        wind_speed_knots=75,
        pressure_mb=970,
        stage="Mature",
        wind_change_6h=8
    )

    print("\nSTORMTRACK-AI RISK ASSESSMENT")
    print("=" * 45)

    for key, value in result.items():
        print(f"\n{key}: {value}")
