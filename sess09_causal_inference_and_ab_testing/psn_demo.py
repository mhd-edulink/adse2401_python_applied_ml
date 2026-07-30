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
from pip._vendor.webencodings import labels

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
# 4.
# ==============================================================================================
def estimate_propensity_scores(student_data: pd.DataFrame) -> pd.DataFrame:
    print("=" * 78)
    print("STEP 3: ESTIMATING & ATTACHING PROPENSUBAILITY SCORES")
    print("=" * 78)

    features = student_data[COVARIATE_COLUMNS].to_numpy()
    treatment_labels = student_data["programme_participation"].to_numpy()

    propensity_model = LogisticRegression(max_iter=1000)
    propensity_model.fit(features, treatment_labels)

    student_data = student_data.copy()
    student_data["propensity_score"] = propensity_model.predict_proba(features)[:, 1]

    print(f"Logistic regression fitted using the covariates: "
          f"{', '.join(COVARIATE_COLUMNS)}")
    print(f"Each student now has a propensity score between 0 and 1, "
          f"representing their estiamted probability of enrolling in the "
          f"programme given their characteristics.\n")

    return student_data


# ==============================================================================================
# 5. Manual Nearest Neighbour Matching
# ==============================================================================================
def perform_matching(
        student_data: pd.DataFrame,
        caliper: float | None = 0.5
) -> tuple[pd.DataFrame, list[MatchedPair]]:
    print("=" * 78)
    print("STEP 5: MANUAL ONE-TO-ONE NEAREST NEIGHBOUR MATCHING")
    print("=" * 78)

    treated_students = student_data[
        student_data["programme_participation"] == 1
        ].sort_values("propensity_score")
    control_students = student_data[student_data["programme_participation"] == 0]

    available_control_indices = set(control_students.index)
    control_scores = control_students["propensity_score"].to_numpy()["propensity_score"]

    matched_pairs: list[MatchedPair] = []

    for treated_index, treated_row in treated_students.iterrows():
        if not available_control_indices.issubset(treated_row.index):
            break  # No control student remain to match against

        # Restrict the search to controls not yet used in a match
        remaining_Scores = control_scores.loc[list(available_control_indices)]
        score_differences = (remaining_Scores - treated_row["propensity_score"]).__abs__()
        best_control_index = score_differences.idxmin()
        best_difference = score_differences.loc[best_control_index]

        if caliper is not None and best_difference > caliper:
            continue  # No sufficiently close control available: skip

        matched_pairs.append(
            MatchedPair(
                treated_index=treated_index,
                control_index=best_control_index,
                propensity_score_difference=float(best_difference),
            )
        )
        available_control_indices.remove(best_control_index)

    matched_treated_indices = [paid.treated_index for paid in matched_pairs]
    matched_control_indices = [paid.control_index for paid in matched_pairs]

    matched_data = pd.concat([
        student_data.loc[matched_treated_indices],
        student_data.loc[matched_control_indices]
    ]).copy()

    print(f"Treated students available for matchig: {len(treated_students)}")
    print(f"Successfully matched pairs: {len(matched_pairs)}")
    print(f"Unmatched treated students (no sufficiently similar control): "
          f"{len(treated_students) - len(matched_pairs)}\n")

    return matched_data, matched_pairs


# ==============================================================================================
# 6. Covariate Balance and Standardised Mean Differences
# ==============================================================================================
def calculate_standardised_mean_difference(
        treated_values: pd.Series,
        control_values: pd.Series,
) -> float:
    treated_mean = treated_values.mean()
    pooled_standard_deviation = np.sqrt(
        (treated_values.var() + control_values.var()) / 2.0
    )

    if pooled_standard_deviation == 0:
        return 0.0
    return float((treated_mean - control_values) / pooled_standard_deviation)


def evaluated_covariate_balance(
        student_data: pd.DataFrame,
        covariate_columns: list[str] = COVARIATE_COLUMNS,
) -> pd.DataFrame:
    treated_group = student_data[student_data["programme_participation"] == 1]
    control_group = student_data[student_data["programme_participation"] == 0]

    balance_records = {
        covariate: calculate_standardised_mean_difference(
            treated_group[covariate], control_group[covariate]
        )
        for covariate in covariate_columns
    }

    return pd.DataFrame.from_dict(balance_records, orient="index", columns=["standardise_mean_difference"])


# ==============================================================================================
# 7. Treatement Effect Estimation
# ==============================================================================================
# def estimate_att(student_data: pd.DataFrame, mathed_data: pd.DataFrame) -> dict[str]:


# ==============================================================================================
# 8. Visualisation
# ==============================================================================================
def _save_figure(figure: plt.Figure, filename: str) -> None:
    os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)
    filepath = os.path.join(OUTPUT_DIRECTORY, filename)
    figure.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return filepath


def create_visualization(
        student_data: pd.DataFrame,
        matched_data: pd.DataFrame,
        balance_before: pd.DataFrame,
        balance_after: pd.DataFrame,
) -> None:
    print("=" * 78)
    print("STEP 5, 8, 9, 10: CREATING VISUALISATIONS")
    print("=" * 78)

    sns.set_theme(style="whitegrid", palette="deep")
    group_labels = {0: "Control (non-participant)", 1: "Treat (participant)"}
    saved_paths: list[str] = []

    # --- Figure 1: Propensity Score Distributions ---
    figure, axis = plt.subplots(figsize=(8, 5))
    for group_value, group_label in group_labels.items():
        sns.kdeplot(
            data=student_data[student_data["programme_participation"] == group_value],
            x="propensity_score",
            fill=True,
            alpha=0.5,
            label=group_label,
            ax=axis,
        )
    axis.set_title("Figure 1: Propensity Score Distribution by Treatment Group")
    axis.set_xlabel("Estimated Propensity Score")
    axis.set_ylabel("Density")
    axis.legend()
    saved_paths.append(_save_figure(figure, "01_propensity_score_distribution.png"))

    # --- Figure 2: GPA Versus Propensity Score ---
    figure, axis = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        data=student_data,
        x="previous_gpa",
        y="propensity_score",
        hue="programme_participation",
        palette={0: "tab:orange", 1: "tab:blue"},
        alpha=0.6,
        ax=axis,
    )

    axis.set_title("Figure 2: Previous GPA versus Propensity Score")
    axis.set_xlabel("Previous GPA")
    axis.set_ylabel("Estimate Propensity Score")
    handles, _ = axis.get_legend_handles_labels()
    axis.legend(handles, list(group_labels.values()), title="Group")
    saved_paths.append(_save_figure(figure, "02_gpa_propensity_score.png"))

    # --- Figure 3: Examination scores before mtchign ---
    figure, axis = plt.subplots(figsize=(8, 5))
    sns.boxplot(
        data=student_data,
        x="programme_participation",
        y="final_exam_score",
        ax=axis,
    )
    axis.set_xticks([0, 1])
    axis.set_xticklabels(list(group_labels.values()))
    axis.set_title("Figure 3: Examination Scores Before Matching")
    axis.set_xlabel("")
    axis.set_ylabel("Final Examination Score")
    saved_paths.append(_save_figure(figure, "03_exam_scores_before_matching.png"))

    # --- Figure 4: Examination scores after matching ---
    figure, axis = plt.subplots(figsize=(8, 5))
    sns.boxplot(
        data=matched_data,
        x="programme_participation",
        y="final_exam_score",
        ax=axis,
    )
    axis.set_xticks([0, 1])
    axis.set_xticklabels(list(group_labels.values()))
    axis.set_title("Figure 4: Examination Scores After Matching")
    axis.set_xlabel("")
    axis.set_ylabel("Final Examination Score")
    saved_paths.append(_save_figure(figure, "04_exam_scores_after_matching.png"))

    # --- Figure 5 & 6: Covariate balance (group means) ---
    for figure_number, (dataset, state_label, filename) in enumerate(
            [
                (student_data, "BEFORE MATCHING", "05_covariate_balance_before.png"),
                (matched_data, "AFTER MATCHING", "06_covariate_balance_after.png"),
            ],
            start=5,
    ):
        group_means = (
            dataset[COVARIATE_COLUMNS + ["programme_participation"]].
            groupby("programme_participation").
            mean()
        )
        # Re-scale each covariate to 0-1 purely for visual comparability on
        # one shared bar chart; the underlying SMD table (Figures 7) uses
        # the true, unscaled units.
        rescaled_means = (group_means - group_means.min()) / (
                group_means.max() - group_means.min()
        )
        figure, axis = plt.subplots(figsize=(9, 5))
        rescaled_means.T.plot(kind="bar", ax=axis)
        axis.set_title(f"Figure {figure_number}: Covariate Balance {stage_label}")
        axis.set_xlabel("Covariate (min-max scaled for display)")
        axis.set_ylabel("Scaled group mean")
        axis.legend(list(group_labels.values()), title="Group")
        plt.setp(axis.get_xticklabels(), rotation=30, ha="right")
        saved_paths.append(_save_figure(figure, filename))

    # --- Figure 7: Love Plot (SMD before and after matching) ---
    love_plot_data = pd.DataFrame(
        {
            "Before matching": balance_before["standardised_mean_difference"],
            "After matching": balance_after["standardised_mean_difference"],
        }
    ).sort_values(by="Before matching")

    figure, axis = plt.subplots(figsize=(8, 5))
    y_positions = np.range(len(love_plot_data))
    axis.scatter(
        love_plot_data["Before matching"], y_positions, label="Before matching",
        color="tab:red", s=60,
    )
    axis.scatter(
        love_plot_data["After matching"], y_positions, label="After matching",
        color="tab:blue", s=60,
    )

    for y_position, (_, row) in zip(y_positions, love_plot_data.iterrows()):
        axis.plot(
            [row["Before matching"], row["Before matching"]],
            [y_position, y_position],
            color="grey",
            linewidth=1,
            zorder=0,
        )

    axis.axvline(0.1, color="black", linestyle="--", linewidth=1, label="SMD = 0.10 threshold")
    axis.axvline(0.1, color="black", linestyle="--", linewidth=1)
    axis.set_yticks([0, 1])
    axis.set_yticklabels(love_plot_data.index)
    axis.set_xlabel("Standardised Mean Difference")
    axis.set_title("Figure 7: Love Plot - Covariate Balance and After Matching")
    axis.legend()
    saved_paths.append(_save_figure(figure, "07_love_plot_smd.png"))

    # --- Figure 8: KDE of matched examination scores ---


# ==============================================================================================
# 3. Main Execution Function
# ==============================================================================================

# ==============================================================================================
# 4. Run the script by invoking its main method
# ==============================================================================================
if __name__ == "__main__":
    main()
