"""
preprocess.py
=============
Single source of truth for all data cleaning and feature engineering.
Imported by BOTH train.py and app.py so the transformation applied at
training time is byte-for-byte identical to the transformation applied
at inference time.

Key responsibilities
────────────────────
1. ALIAS MAP   – normalise dozens of alternative column spellings to one
                 canonical name so inconsistent company CSVs all align.
2. SCHEMA      – define the exact feature set the model expects, along with
                 each column's type (numeric / categorical) and default value.
3. CLEAN       – cast types, drop unknown columns, and mark absent columns
                 and values as missing (NaN for numbers, "Missing" for
                 categories) so CatBoost can tell "not recorded" apart from
                 a typical value.
4. ENCODE      – convert the Attrition target to 0 / 1 when present.
"""

import pandas as pd
import numpy as np

# ── 1. Column alias map ────────────────────────────────────────────────────────
# Maps every known alternative spelling → canonical column name.
# Add more aliases here if new company CSVs use different headers.
ALIAS_MAP: dict[str, str] = {
    # Age
    "age": "Age",
    "employee_age": "Age",
    "emp_age": "Age",

    # Attrition (target)
    "attrition": "Attrition",
    "left": "Attrition",
    "resigned": "Attrition",
    "turnover": "Attrition",

    # Business travel
    "businesstravel": "BusinessTravel",
    "business_travel": "BusinessTravel",
    "travel": "BusinessTravel",

    # Daily rate
    "dailyrate": "DailyRate",
    "daily_rate": "DailyRate",
    "daily_pay": "DailyRate",

    # Department
    "department": "Department",
    "dept": "Department",
    "division": "Department",

    # Distance from home
    "distancefromhome": "DistanceFromHome",
    "distance_from_home": "DistanceFromHome",
    "commute_distance": "DistanceFromHome",
    "distance": "DistanceFromHome",

    # Education
    "education": "Education",
    "education_level": "Education",
    "edu_level": "Education",

    # Education field
    "educationfield": "EducationField",
    "education_field": "EducationField",
    "field_of_study": "EducationField",

    # Environment satisfaction
    "environmentsatisfaction": "EnvironmentSatisfaction",
    "environment_satisfaction": "EnvironmentSatisfaction",
    "env_satisfaction": "EnvironmentSatisfaction",
    "env_sat": "EnvironmentSatisfaction",

    # Gender
    "gender": "Gender",
    "sex": "Gender",

    # Hourly rate
    "hourlyrate": "HourlyRate",
    "hourly_rate": "HourlyRate",
    "hourly_pay": "HourlyRate",

    # Job involvement
    "jobinvolvement": "JobInvolvement",
    "job_involvement": "JobInvolvement",
    "involvement": "JobInvolvement",

    # Job level
    "joblevel": "JobLevel",
    "job_level": "JobLevel",
    "level": "JobLevel",
    "grade": "JobLevel",

    # Job role
    "jobrole": "JobRole",
    "job_role": "JobRole",
    "role": "JobRole",
    "position": "JobRole",
    "job_title": "JobRole",

    # Job satisfaction
    "jobsatisfaction": "JobSatisfaction",
    "job_satisfaction": "JobSatisfaction",
    "job_sat": "JobSatisfaction",

    # Marital status
    "maritalstatus": "MaritalStatus",
    "marital_status": "MaritalStatus",
    "marital": "MaritalStatus",

    # Monthly income
    "monthlyincome": "MonthlyIncome",
    "monthly_income": "MonthlyIncome",
    "salary": "MonthlyIncome",
    "monthly_salary": "MonthlyIncome",
    "income": "MonthlyIncome",

    # Monthly rate
    "monthlyrate": "MonthlyRate",
    "monthly_rate": "MonthlyRate",

    # Num companies worked
    "numcompaniesworked": "NumCompaniesWorked",
    "num_companies_worked": "NumCompaniesWorked",
    "number_of_companies": "NumCompaniesWorked",
    "companies_worked": "NumCompaniesWorked",
    "num_companies": "NumCompaniesWorked",

    # Overtime
    "overtime": "OverTime",
    "over_time": "OverTime",
    "works_overtime": "OverTime",

    # Percent salary hike
    "percentsalaryhike": "PercentSalaryHike",
    "percent_salary_hike": "PercentSalaryHike",
    "salary_hike": "PercentSalaryHike",
    "raise_percent": "PercentSalaryHike",

    # Performance rating
    "performancerating": "PerformanceRating",
    "performance_rating": "PerformanceRating",
    "perf_rating": "PerformanceRating",
    "performance": "PerformanceRating",

    # Relationship satisfaction
    "relationshipsatisfaction": "RelationshipSatisfaction",
    "relationship_satisfaction": "RelationshipSatisfaction",
    "rel_satisfaction": "RelationshipSatisfaction",

    # Stock option level
    "stockoptionlevel": "StockOptionLevel",
    "stock_option_level": "StockOptionLevel",
    "stock_options": "StockOptionLevel",
    "equity_level": "StockOptionLevel",

    # Total working years
    "totalworkingyears": "TotalWorkingYears",
    "total_working_years": "TotalWorkingYears",
    "work_experience": "TotalWorkingYears",
    "experience_years": "TotalWorkingYears",
    "total_experience": "TotalWorkingYears",

    # Training times last year
    "trainingtimeslastyear": "TrainingTimesLastYear",
    "training_times_last_year": "TrainingTimesLastYear",
    "training_sessions": "TrainingTimesLastYear",
    "trainings_last_year": "TrainingTimesLastYear",

    # Work life balance
    "worklifebalance": "WorkLifeBalance",
    "work_life_balance": "WorkLifeBalance",
    "wlb": "WorkLifeBalance",

    # Years at company
    "yearsatcompany": "YearsAtCompany",
    "years_at_company": "YearsAtCompany",
    "tenure": "YearsAtCompany",
    "company_tenure": "YearsAtCompany",

    # Years in current role
    "yearsincurrentrole": "YearsInCurrentRole",
    "years_in_current_role": "YearsInCurrentRole",
    "role_tenure": "YearsInCurrentRole",
    "years_in_role": "YearsInCurrentRole",

    # Years since last promotion
    "yearssincelastpromotion": "YearsSinceLastPromotion",
    "years_since_last_promotion": "YearsSinceLastPromotion",
    "last_promotion": "YearsSinceLastPromotion",
    "promotion_gap": "YearsSinceLastPromotion",

    # Years with current manager
    "yearswithcurrmanager": "YearsWithCurrManager",
    "years_with_curr_manager": "YearsWithCurrManager",
    "years_with_manager": "YearsWithCurrManager",
    "manager_tenure": "YearsWithCurrManager",
}

# Columns that are constant / irrelevant — silently dropped before modelling.
DROP_COLS = {"EmployeeCount", "Over18", "StandardHours", "EmployeeNumber"}

# ── 2. Canonical schema ────────────────────────────────────────────────────────
# Defines every feature the model uses, its dtype category, and a safe default
# value used when the column is entirely absent from a source CSV.
#
# 'numeric'     → left as NaN when missing (CatBoost handles NaN natively)
# 'categorical' → "Missing" when absent; CatBoost handles categories natively
# 'default'     → typical value, used to pre-fill the app's input form
SCHEMA: dict[str, dict] = {
    "Age":                    {"kind": "numeric",     "default": 36},
    "BusinessTravel":         {"kind": "categorical", "default": "Travel_Rarely"},
    "DailyRate":              {"kind": "numeric",     "default": 800},
    "Department":             {"kind": "categorical", "default": "Research & Development"},
    "DistanceFromHome":       {"kind": "numeric",     "default": 7},
    "Education":              {"kind": "numeric",     "default": 3},
    "EducationField":         {"kind": "categorical", "default": "Life Sciences"},
    "EnvironmentSatisfaction":{"kind": "numeric",     "default": 3},
    "Gender":                 {"kind": "categorical", "default": "Male"},
    "HourlyRate":             {"kind": "numeric",     "default": 66},
    "JobInvolvement":         {"kind": "numeric",     "default": 3},
    "JobLevel":               {"kind": "numeric",     "default": 2},
    "JobRole":                {"kind": "categorical", "default": "Sales Executive"},
    "JobSatisfaction":        {"kind": "numeric",     "default": 3},
    "MaritalStatus":          {"kind": "categorical", "default": "Married"},
    "MonthlyIncome":          {"kind": "numeric",     "default": 5000},
    "MonthlyRate":            {"kind": "numeric",     "default": 14000},
    "NumCompaniesWorked":     {"kind": "numeric",     "default": 2},
    "OverTime":               {"kind": "categorical", "default": "No"},
    "PercentSalaryHike":      {"kind": "numeric",     "default": 14},
    "PerformanceRating":      {"kind": "numeric",     "default": 3},
    "RelationshipSatisfaction":{"kind": "numeric",    "default": 3},
    "StockOptionLevel":       {"kind": "numeric",     "default": 1},
    "TotalWorkingYears":      {"kind": "numeric",     "default": 10},
    "TrainingTimesLastYear":  {"kind": "numeric",     "default": 3},
    "WorkLifeBalance":        {"kind": "numeric",     "default": 3},
    "YearsAtCompany":         {"kind": "numeric",     "default": 5},
    "YearsInCurrentRole":     {"kind": "numeric",     "default": 3},
    "YearsSinceLastPromotion":{"kind": "numeric",     "default": 2},
    "YearsWithCurrManager":   {"kind": "numeric",     "default": 4},
}

# Category used for categorical values a CSV does not provide
MISSING = "Missing"

# Derived convenience lists used by train.py and app.py
FEATURE_COLS: list[str] = list(SCHEMA.keys())
NUMERIC_COLS: list[str] = [c for c, v in SCHEMA.items() if v["kind"] == "numeric"]
CAT_COLS:     list[str] = [c for c, v in SCHEMA.items() if v["kind"] == "categorical"]

# Allowed values for categorical columns — used by the Streamlit UI to
# build selectboxes and by preprocess to normalise free-text values.
CAT_OPTIONS: dict[str, list[str]] = {
    "BusinessTravel":  ["Non-Travel", "Travel_Rarely", "Travel_Frequently"],
    "Department":      ["Human Resources", "Research & Development", "Sales"],
    "EducationField":  ["Human Resources", "Life Sciences", "Marketing",
                        "Medical", "Other", "Technical Degree"],
    "Gender":          ["Female", "Male"],
    "JobRole":         ["Healthcare Representative", "Human Resources",
                        "Laboratory Technician", "Manager",
                        "Manufacturing Director", "Research Director",
                        "Research Scientist", "Sales Executive",
                        "Sales Representative"],
    "MaritalStatus":   ["Divorced", "Married", "Single"],
    "OverTime":        ["No", "Yes"],
}


# ── 3. Core preprocessing function ────────────────────────────────────────────
def preprocess(
    df: pd.DataFrame,
    medians: dict | None = None,
    is_training: bool = True,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """
    Transform a raw DataFrame into the canonical feature matrix.

    Parameters
    ----------
    df         : raw DataFrame (any column naming convention)
    medians    : dict of {col: median_value} from the training set. Kept for
                 compatibility; missing numbers now stay NaN instead.
    is_training: True  → compute medians from df, and drop rows whose
                 Attrition label is missing or not recognised.
                 False → keep every row (inference).

    Returns
    -------
    X          : DataFrame with exactly the columns in FEATURE_COLS, in order.
    y          : Series of 0/1 if Attrition column found, else None.
    medians    : dict of training medians (or the ones passed in).
    """
    df = df.copy()

    # ── Step 0: drop duplicate columns (safety net for multi-CSV concat) ────────
    # If two CSVs with the same column name were concatenated, pandas keeps
    # both. Indexing by name then returns a DataFrame instead of a Series,
    # crashing pd.to_numeric. Eliminate duplicates here before anything else.
    df = df.loc[:, ~df.columns.duplicated(keep="first")]

    # ── Step 1: normalise column names ────────────────────────────────────────
    # Lower-case + strip whitespace, then apply alias map.
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df = df.rename(columns=ALIAS_MAP)

    # Deduplicate again after renaming — two differently-spelled aliases that
    # map to the same canonical name would create duplicates here.
    df = df.loc[:, ~df.columns.duplicated(keep="first")]

    # ── Step 2: drop irrelevant constant columns ───────────────────────────────
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")

    # ── Step 3: extract and encode target (if present) ────────────────────────
    y = None
    if "Attrition" in df.columns:
        raw_target = df["Attrition"].astype(str).str.strip().str.lower()
        # Accept: Yes/No, 1/0, true/false, y/n
        yes_vals = {"yes", "1", "true", "y", "left", "resigned"}
        no_vals = {"no", "0", "false", "n", "stayed", "stay"}
        if is_training:
            # Train only on rows with a real label. Rows from CSVs without an
            # Attrition column (NaN) or with malformed values would otherwise
            # be counted as "stayed".
            labelled = raw_target.isin(yes_vals | no_vals)
            df = df[labelled]
            raw_target = raw_target[labelled]
        y = raw_target.isin(yes_vals).astype(int)
        df = df.drop(columns=["Attrition"])

    # ── Step 4: add any missing schema columns as "missing" ───────────────────
    # Columns a CSV does not have are marked missing (NaN / "Missing") rather
    # than filled with a typical value. Filling them made every row from a
    # sparse CSV look like the "typical" employee, so the model learned that
    # typical values mean "came from that CSV" and scored ordinary employees
    # in the app as high risk. CatBoost handles NaN natively.
    for col in SCHEMA:
        if col not in df.columns:
            df[col] = np.nan

    # ── Step 5: numeric — cast and impute ────────────────────────────────────
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")  # non-parsable → NaN

    if is_training:
        # Compute medians from this dataset (used for inference later)
        medians = {col: df[col].median() for col in NUMERIC_COLS}

    # Numeric NaN is left as NaN on purpose (see Step 4). The medians are
    # still computed and saved with the model for reference.

    # ── Step 6: categorical — normalise and cast ───────────────────────────────
    # CatBoost requires categorical columns to contain strings only.
    # NaN / None / float("nan") in a categorical column causes:
    #   CatBoostError: cat_features must be integer or string, NaN not allowed.
    # Fix: fill NaN FIRST (before astype(str) turns them into the literal
    # string "nan"), then cast to str and strip whitespace.
    for col in CAT_COLS:
        # Step 6a — mark genuine NaN as its own "Missing" category
        df[col] = df[col].astype("object").where(df[col].notna(), MISSING)

        # Step 6b — cast everything to string and strip surrounding whitespace
        df[col] = df[col].astype(str).str.strip()

        # Step 6c — treat residual "nan"/"none"/"" strings as missing too
        #            (e.g. from CSVs that wrote NaN as a bare word)
        df[col] = df[col].replace(
            {"nan": MISSING, "none": MISSING, "": MISSING, "NaN": MISSING, "None": MISSING},
        )

        # Step 6d — standardise OverTime to "Yes"/"No" (or "Missing")
        #           handles True/False/1/0/yes/no from inconsistent CSVs
        if col == "OverTime":
            df[col] = df[col].map(
                lambda v: MISSING if v == MISSING
                else ("Yes" if v.lower() in {"yes", "1", "true", "y"} else "No")
            )

    # ── Step 7: keep only schema columns, in canonical order ──────────────────
    X = df[FEATURE_COLS].copy()

    return X, y, medians