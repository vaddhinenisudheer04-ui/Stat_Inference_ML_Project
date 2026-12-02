"""Download, load and clean the motor insurance portfolio.

Source: Lledó, J. & Pavía, J. M. (2024). "Dataset of an actual motor vehicle insurance
portfolio". Mendeley Data, V2, doi:10.17632/5cxyb5fp4f.2. Licence CC BY 4.0.
The raw file is never committed: it is downloaded by script into data/.
"""
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

URL = ("https://data.mendeley.com/public-files/datasets/5cxyb5fp4f/files/"
       "e83f1f20-b93e-4971-97a4-5c9a2b7baeef/file_downloaded")
DOI = "10.17632/5cxyb5fp4f.2"
LICENCE = "CC BY 4.0"

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "motor.csv"

DATE_COLS = ["Date_start_contract", "Date_last_renewal", "Date_next_renewal",
             "Date_birth", "Date_driving_licence", "Date_lapse"]
CONT = ["DrivAge", "LicYears", "VehAge", "Power", "Value_vehicle", "Weight"]
CAT = ["Type_risk", "Area", "Channel", "Payment", "Second_driver", "Type_fuel", "Year"]
AGE_BINS = [17, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 120]
AGE_LABELS = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49",
              "50-54", "55-59", "60-64", "65-69", "70-74", "75+"]
# columns that would leak the answer (they are built from past or current claims)
LEAKAGE = ["Premium", "N_claims_history", "R_Claims_history"]


def download_raw(path=RAW_PATH, force=False):
    """Download the raw CSV once (about 15 MB). Returns the local path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if force or not path.exists():
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            content = resp.read()
        path.write_bytes(content)
    return path


def load_raw(path=RAW_PATH):
    """Raw table: one row per policy and insurance year, 30 columns, ';' separator."""
    return pd.read_csv(download_raw(path), sep=";")


def clean(raw, end="2018-12-31", cutoff="2018-07-01"):
    """Cleaning and preprocessing used in the whole project.

    Returns (data, log): the analysis table and a table of every cleaning step
    with the number of rows before and after, and the reason.
    """
    log = []

    def note(step, before, after, reason):
        log.append({"step": step, "rows_before": before, "rows_after": after,
                    "rows_removed": before - after, "reason": reason})

    df = raw.copy()
    n = len(df)
    note("load", n, n, "raw file, 30 columns")

    # 1. text dates dd/mm/yyyy -> datetime (an empty Date_lapse means: not cancelled)
    for c in DATE_COLS:
        df[c] = pd.to_datetime(df[c], format="%d/%m/%Y")

    # 2. exposure in years: from the last renewal to the first of
    #    next renewal, cancellation (lapse) or the end of the observation window
    end_ts = pd.Timestamp(end)
    stop = df[["Date_next_renewal", "Date_lapse"]].min(axis=1)
    stop = stop.where(stop < end_ts, end_ts)
    df["e"] = (stop - df["Date_last_renewal"]).dt.days / 365.25

    n0 = len(df)
    df = df[df["e"] > 0].copy()
    note("exposure > 0", n0, len(df),
         "cancelled on or before the renewal date, or renewal after the window: no time at risk")

    # 3. reporting delay: claims of the last months are not yet reported
    n0 = len(df)
    df = df[df["Date_last_renewal"] < pd.Timestamp(cutoff)].copy()
    note(f"renewal before {cutoff}", n0, len(df),
         "claim rate falls sharply for 2018 Q3-Q4 renewals (claims not yet reported)")

    # 4. response and derived covariates (ages measured at the renewal date)
    df["Y"] = df["N_claims_year"].astype(int)
    ref = df["Date_last_renewal"]
    df["DrivAge"] = (ref - df["Date_birth"]).dt.days / 365.25
    df["LicYears"] = (ref - df["Date_driving_licence"]).dt.days / 365.25
    df["VehAge"] = ref.dt.year - df["Year_matriculation"]
    df["Year"] = ref.dt.year.astype(str)

    # 5. impossible or out-of-scope rows
    n0 = len(df)
    df = df[df["LicYears"] >= 0].copy()
    note("licence date <= renewal date", n0, len(df), "licence obtained after the renewal: date error")
    n0 = len(df)
    df = df[df["Type_risk"] != 4].copy()
    note("drop agricultural vehicles", n0, len(df),
         "Type_risk 4: very few rows, almost no claims, different risk")

    # 6. repairs (no rows removed)
    df["VehAge"] = df["VehAge"].clip(lower=0, upper=30)          # 30+ years = one class
    df["Power"] = df["Power"].replace(0, np.nan)                 # 0 hp = missing value
    df["Power"] = df["Power"].fillna(df.groupby("Type_risk")["Power"].transform("median"))
    df["Type_fuel"] = df["Type_fuel"].fillna("Unknown")

    # 7. readable labels for categorical covariates
    df["Type_risk"] = df["Type_risk"].map({1: "Motorbike", 2: "Van", 3: "Car"})
    df["Area"] = df["Area"].map({0: "Rural", 1: "Urban"})
    df["Channel"] = df["Distribution_channel"].map({0: "Agent", 1: "Broker"})
    df["Payment"] = df["Payment"].map({0: "Annual", 1: "Half-yearly"})
    df["Second_driver"] = df["Second_driver"].map({0: "No", 1: "Yes"})

    # 8. group variable with 12 unequal levels
    df["AgeBand"] = pd.cut(df["DrivAge"], bins=AGE_BINS, labels=AGE_LABELS, right=False)

    cols = ["ID", "Y", "e"] + CONT + CAT + ["AgeBand", "Cost_claims_year"]
    data = df[cols].reset_index(drop=True)
    note("final table", len(data), len(data), "analysis table")
    return data, pd.DataFrame(log)


def claim_amounts(data):
    """One positive amount per event: the yearly cost of policies with exactly one claim."""
    x = data.loc[data["Y"] == 1, "Cost_claims_year"].to_numpy(float)
    return x[x > 0]


def load_clean(path=RAW_PATH):
    """Download if needed, then clean. Returns (data, log)."""
    return clean(load_raw(path))


def load_data():
    """Starter-code interface of the brief: one row per unit with at least 'Y' and 'e'."""
    return load_clean()[0]


def split_by_customer(data, frac=0.7, seed=2032):
    """Train/test split by customer ID (a customer has up to 4 yearly rows: no leakage)."""
    rng = np.random.default_rng(seed)
    ids = data["ID"].unique()
    train_ids = rng.choice(ids, size=int(frac * len(ids)), replace=False)
    return data["ID"].isin(train_ids).to_numpy()


# Poisson GLM used in steps 9-11 (statsmodels formula; offset log(e) is passed separately)
GLM_FORMULA = ("Y ~ C(AgeBand, Treatment('40-44')) + C(Type_risk) + C(Area) + C(Channel)"
               " + C(Payment) + C(Second_driver) + C(Type_fuel) + C(Year, Treatment('2016'))"
               " + I(LicYears / 10) + I(VehAge / 10) + np.log(Power) + np.log1p(Value_vehicle)"
               " + I(Weight / 1000)")


def design_matrix(data, is_tr, n_knots=5):
    """Step 8 design: cubic splines of DrivAge, LicYears, VehAge + 3 linear terms + dummies.

    Splines and standardisation are fitted on the training rows only.
    Returns (X standardised, column names).
    """
    from sklearn.preprocessing import SplineTransformer, StandardScaler
    spl_cols = ["DrivAge", "LicYears", "VehAge"]
    lin = pd.DataFrame({"log_Power": np.log(data["Power"]),
                        "log_Value": np.log1p(data["Value_vehicle"]),
                        "Weight": data["Weight"]})
    dummies = pd.get_dummies(data[CAT].astype(str), drop_first=True, dtype=float)
    spl = SplineTransformer(n_knots=n_knots, degree=3, include_bias=False)
    spl.fit(data.loc[is_tr, spl_cols])
    S = spl.transform(data[spl_cols])
    per = S.shape[1] // len(spl_cols)
    names = ([f"{c}_spline{k + 1}" for c in spl_cols for k in range(per)]
             + list(lin.columns) + list(dummies.columns))
    X_raw = np.column_stack([S, lin.to_numpy(float), dummies.to_numpy(float)])
    sc = StandardScaler().fit(X_raw[is_tr])
    return sc.transform(X_raw), names
