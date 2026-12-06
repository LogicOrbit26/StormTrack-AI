
import os
import sys
import pandas as pd

# ------------------------------------------------------------
# PROJECT PATHS
# ------------------------------------------------------------

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

ML_DIR = os.path.dirname(CURRENT_DIR)

PROJECT_ROOT = os.path.dirname(ML_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

# ------------------------------------------------------------
# IMPORTS
# ------------------------------------------------------------

from ml_engine.inference.inference_service import run_inference

from ml_engine.inference.vulnerability_assessment import (
    build_assessment,
    POPULATION_PATH
)


# ------------------------------------------------------------
# COMPLETE ML PIPELINE
# ------------------------------------------------------------

def run_full_pipeline(
    current_image_path,
    previous_image_path=None
):
    """
    Runs intensity, stage, risk and population
    vulnerability assessment.
    """

    print("\n" + "=" * 65)
    print("STORMTRACK-AI FULL ML PIPELINE")
    print("=" * 65)

    # STEP 1: Cyclone inference

    inference_result = run_inference(
        current_image_path=current_image_path,
        previous_image_path=previous_image_path
    )

    # STEP 2: Load population data

    if not os.path.exists(POPULATION_PATH):
        raise FileNotFoundError(
            f"Population data not found: {POPULATION_PATH}"
        )

    population_df = pd.read_csv(POPULATION_PATH)

    # STEP 3: Vulnerability assessment

    vulnerability_result = build_assessment(
        predictions=inference_result,
        population_df=population_df,
        output_path=None,
        verbose=False
    )

    # STEP 4: Combine results

    final_result = {
        "inference": inference_result,
        "vulnerability_assessment": vulnerability_result
    }

    print("\nFULL ML PIPELINE COMPLETED")

    return final_result
