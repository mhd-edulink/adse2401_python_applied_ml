"""
==============================================================================================
Python script to demonstrate Propensity Scrore Matching (PSM)
==============================================================================================
This program demonstrates Propensity Score Matching (PSM) to determine whether enrolling in an
optional online learning support programme improves final examination score.

Reaserch Question:
----------------------------------------------------------------------------------------------
1. Does enrolling in an optional online learning support programme improves final examination
score at an African University?



Why this matters pedagogically
-------------------------------
Students are NOT randomly assigned to the programme: they choose to enrol.
Students who enrol tend to already have higher GPAs, better attendance,
more study hours, better internet access and higher household income.
A naive comparison of examination scores between participants and
non-participants would therefore confuse the TRUE effect of the programme
with the effect of these pre-existing differences. This confusion is
called selection bias, and it is a special case of a broader problem
known as confounding.

Propensity Score Matching (PSM) is a widely taught technique for reducing
selection bias in observational data (i.e. data from a study in which the
researcher did not control who received the "treatment", as opposed to a
randomised controlled trial, where treatment assignment is randomised and
therefore independent of the participants' characteristics). PSM works by:

    1. Estimating each student's probability of enrolling in the
       programme given their observed characteristics (the "propensity
       score"), usually via logistic regression.
    2. Matching each treated student to a control student with a similar
       propensity score.
    3. Comparing outcomes only within these matched pairs, where treated
       and control students are, on average, similar on observed
       characteristics.

Workflow implemented in this script
------------------------------------
    1. Generate synthetic student data with realistic selection into
       treatment (the online learning support programme).
    2. Explore the dataset descriptively.
    3. Estimate propensity scores using Logistic Regression.
    4. Attach the propensity scores to the dataset.
    5. Plot propensity score distributions by treatment group.
    6. Perform manual one-to-one nearest-neighbour matching without
       replacement.
    7. Build the matched dataset.
    8. Evaluate covariate balance before matching.
    9. Evaluate covariate balance after matching.
    10. Calculate Standardised Mean Differences (SMD) before and after.
    11. Estimate the Average Treatment Effect on the Treated (ATT).
    12. Print a full interpretation and educational summary.
"""

# ==============================================================================================
# 0. Import required packages
# ==============================================================================================
from __future__ import annotations
import matplotlib

matplotlib.use('Agg')
# Noninteractive backend:reliable for headless execution, automated marking, and machines without
# a configured display server
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import seaborn as sns

from dataclasses import dataclass
from sklearn.linear_model import LogisticRegression

import warnings

warnings.filterwarnings("ignore")

# ==============================================================================================
# 1. Constants
# ==============================================================================================
RANDOM_SEED: int = 42
NUMBER_OF_STUDENTS: int = 800

# Plausible ranges for synthetic covariates.
MIN_AGE: int = 17
MAX_AGE: int = 30
MIN_INCOME_INDEX: int = 1
MINT_GPA: float = 0.5
MIN_ATTENDANCE: float = 40.0
MAX_ATTENDANCE: float = 100.0
MIN_STUDY_HOURS: float = 0.0
MAX_STUDY_HOURS: float = 30.0

# The genuine (but, in reality, unknown to the researcher) treatment
# effect of the online learning support programme, expressed in
# examination marks. PSM should recover an estimate close to this value.
TRUE_TREATMENT_EFFECT: float = 4.0

# Minimum and maximum possible examination scores.
MIN_EXAM_SCORE: float = 0.0
MAX_EXAM_SCORE: float = 100.0

# Directory in which all figures produced by this script are saved.
OUTPUT_DIRECTORY: str = "psm_demo_outputs"

# Covariants are used to estimate the propensity score and to check balance.
# Binary / Categorical variables are represented in their numeric-encoded form
COVARIATE_COLUMNS: list[str] = [
    "previous_gpa",
    "attendance_percentage",
    "study_hours_per_week",
    "household_income_index",
    "interest_access_numberic",
    "age"
]


@dataclass
class MatchedPair:
    treated_index: int
    control_index: int
    propensity_score_difference: float


# ==============================================================================================
# 2. Reproducibility
# ==============================================================================================
def set_random_seed(seed: int = RANDOM_SEED) -> np.random.Generator:
    return np.random.default_rng(seed=seed)

# ==============================================================================================
# 3. Synthetic Data Generation
# ==============================================================================================
def _logistic(x: np.ndarray) -> np.ndarray:
    """Apply the logistic (sigmoid) function element-wise.

    Parameters
    ----------
    x : numpy.ndarray
        Input values, typically a linear combination of predictors (the
        "log-odds" or "logit" scale).

    Returns
    -------
    numpy.ndarray
        Values transformed onto the (0, 1) probability scale.
    """
    return 1.0 / (1.0 + np.exp(-x))


def _standardise(values: np.ndarray) -> np.ndarray:
    """Standardise an array to zero mean and unit standard deviation.

    Educational note
    -----------------
    Standardising covariates before combining them in a linear predictor
    means that no single variable (e.g. income measured 1-10 versus GPA
    measured 0-4) dominates the treatment-assignment or outcome equations
    purely because of the scale it happens to be measured on.

    Parameters
    ----------
    values : numpy.ndarray
        The raw covariate values.

    Returns
    -------
    numpy.ndarray
        The standardised covariate values.
    """
    return (values - values.mean()) / values.std()


def generate_student_data(
        rng: np.random.Generator, number_of_students: int = NUMBER_OF_STUDENTS
) -> pd.DataFrame:
    """Generate a synthetic dataset of university students with realistic,
    non-random selection into an optional online learning support
    programme.

    Educational note
    -----------------
    This function encodes an OBSERVATIONAL STUDY: the researcher observes
    who chose to enrol in the programme, but did not control that choice.
    This contrasts with a RANDOMISED EXPERIMENT, where a coin flip (or
    equivalent) would decide participation, guaranteeing that participants
    and non-participants are, on average, similar in every respect before
    the programme begins. Because enrolment here is driven by GPA,
    attendance, study hours, income and internet access, any of these
    variables that also affect examination performance become
    CONFOUNDERS, and a naive treated-versus-control comparison will be
    biased.

    Parameters
    ----------
    rng : numpy.random.Generator
        A seeded random number generator, for reproducibility.
    number_of_students : int, optional
        The number of student records to generate.

    Returns
    -------
    pandas.DataFrame
        One row per student, containing demographic and academic
        covariates, the treatment indicator (programme participation) and
        the outcome (final examination score).
    """
    student_id = [f"STU{index:04d}" for index in range(1, number_of_students + 1)]
    age = rng.integers(MIN_AGE, MAX_AGE + 1, size=number_of_students)
    gender = rng.choice(["Male", "Female"], size=number_of_students)

    household_income_index = np.clip(
        rng.normal(loc=5.5, scale=2.2, size=number_of_students),
        MIN_INCOME_INDEX,
        MAX_INCOME_INDEX,
    )
    previous_gpa = np.clip(
        rng.normal(loc=2.7, scale=0.6, size=number_of_students), MIN_GPA, MAX_GPA
    )
    attendance_percentage = np.clip(
        rng.normal(loc=78.0, scale=12.0, size=number_of_students),
        MIN_ATTENDANCE,
        MAX_ATTENDANCE,
    )
    study_hours_per_week = np.clip(
        rng.normal(loc=12.0, scale=5.0, size=number_of_students),
        MIN_STUDY_HOURS,
        MAX_STUDY_HOURS,
    )

    # Internet access probability rises with household income: a realistic
    # feature of many African university contexts, where connectivity is
    # often linked to household resources.
    internet_access_probability = _logistic(
        -1.0 + 0.35 * _standardise(household_income_index)
    )
    internet_access = np.where(
        rng.random(number_of_students) < internet_access_probability, "Yes", "No"
    )
    internet_access_numeric = (internet_access == "Yes").astype(float)

    # --- Treatment assignment (programme participation) -------------------
    # Educational note: participation probability is generated from a
    # logistic model. Coefficients are chosen so that GPA, attendance,
    # study hours, income and internet access ALL increase the likelihood
    # of enrolling, replicating genuine selection bias. Random Gaussian
    # noise on the logit scale represents idiosyncratic factors (e.g.
    # personal motivation, timetable clashes) unrelated to the observed
    # covariates.
    treatment_logit = (
            -0.60
            + 0.55 * _standardise(previous_gpa)
            + 0.45 * _standardise(attendance_percentage)
            + 0.35 * _standardise(study_hours_per_week)
            + 0.30 * _standardise(household_income_index)
            + 0.50 * internet_access_numeric
            + rng.normal(loc=0.0, scale=0.6, size=number_of_students)
    )
    participation_probability = _logistic(treatment_logit)
    programme_participation = (
            rng.random(number_of_students) < participation_probability
    ).astype(int)

    # --- Outcome generation (final examination score) ---------------------
    # Educational note: the outcome depends on the SAME covariates that
    # drive selection (this is precisely what creates confounding), plus a
    # genuine, additive treatment effect and random noise capturing
    # unmeasured factors such as exam-day performance.
    baseline_score = (
            15.0
            + 9.0 * previous_gpa
            + 0.18 * attendance_percentage
            + 0.55 * study_hours_per_week
            + 0.9 * household_income_index
            + 3.0 * internet_access_numeric
            + rng.normal(loc=0.0, scale=6.0, size=number_of_students)
    )
    final_exam_score = np.clip(
        baseline_score + TRUE_TREATMENT_EFFECT * programme_participation,
        MIN_EXAM_SCORE,
        MAX_EXAM_SCORE,
    )

    student_data = pd.DataFrame(
        {
            "student_id": student_id,
            "age": age,
            "gender": gender,
            "household_income_index": household_income_index.round(2),
            "previous_gpa": previous_gpa.round(2),
            "attendance_percentage": attendance_percentage.round(1),
            "internet_access": internet_access,
            "internet_access_numeric": internet_access_numeric,
            "study_hours_per_week": study_hours_per_week.round(1),
            "programme_participation": programme_participation,
            "final_exam_score": final_exam_score.round(1),
        }
    )
    return student_data


def explore_dataset(student_data: pd.DataFrame) -> None:
    """Print a descriptive overview of the synthetic dataset.



    Parameters
    ----------
    student_data : pandas.DataFrame
        The synthetic student dataset.

    Returns
    -------
    None
    """
    print("=" * 78)
    print("STEP 2: EXPLORING THE SYNTHETIC DATASET")
    print("=" * 78)
    print(f"Total number of students: {len(student_data)}")
    print(
        "Programme participants (treatment group): "
        f"{int(student_data['programme_participation'].sum())}"
    )
    print(
        "Non-participants (control group): "
        f"{int((student_data['programme_participation'] == 0).sum())}"
    )
    print("\nDescriptive statistics for key covariates:")
    print(
        student_data[
            COVARIATE_COLUMNS + ["final_exam_score", "programme_participation"]
            ]
        .groupby("programme_participation")
        .mean()
        .round(2)
    )
    print(
        "\nNotice that, even before any modelling, participants already "
        "have higher average GPA, attendance, study hours, income and "
        "internet access than non-participants. This is the visible "
        "signature of selection bias.\n"
    )


# ==============================================================================================
# 3. Main Execution Function
# ==============================================================================================

# ==============================================================================================
# 4. Run the script by invoking its main method
# ==============================================================================================
if __name__ == "__main__":
    main()
