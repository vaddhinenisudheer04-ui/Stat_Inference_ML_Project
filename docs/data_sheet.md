# Data sheet

## Source
- **Dataset:** *Dataset of an actual motor vehicle insurance portfolio*, Lledó, J. & Pavía, J. M.
  (2024), Mendeley Data, V2. DOI [10.17632/5cxyb5fp4f.2](https://doi.org/10.17632/5cxyb5fp4f.2).
  Companion article in *Data in Brief* (2024).
- **Page:** https://data.mendeley.com/datasets/5cxyb5fp4f/2
- **File used:** `Motor vehicle insurance data.csv`, downloaded by script from
  `https://data.mendeley.com/public-files/datasets/5cxyb5fp4f/files/e83f1f20-b93e-4971-97a4-5c9a2b7baeef/file_downloaded`
  (14.5 MB, `;` separator).
- **Licence:** CC BY 4.0 (reuse for teaching allowed with attribution).
- **Download date:** 2026-12-02 (`python scripts/download_data.py` prints the date and checksum).
- **Domain:** a Spanish non-life insurer's motor portfolio, November 2015 to December 2018.

## Size
Raw: 105,555 rows × 30 columns, 53,502 customers (IDs); one row = one policy and one insurance year
(a customer has 1 to 4 rows). After cleaning: **74,688 policy-years, 42,850 customers**.

## Mapping of columns to the roles of the project

| Role | Column(s) | Notes |
|---|---|---|
| Count Y_i | `N_claims_year` | 0 to 25 claims, mean 0.546, variance 1.629 |
| Exposure e_i | built from `Date_last_renewal`, `Date_next_renewal`, `Date_lapse` | e = [min(next renewal, lapse, 31/12/2018) − last renewal] / 365.25 years; mean 0.92 |
| Continuous covariates | `DrivAge`, `LicYears` (from dates of birth and licence), `VehAge` (from `Year_matriculation`), `Power`, `Value_vehicle`, `Weight` | ages measured at the renewal date |
| Categorical covariates | `Type_risk` (car, van, motorbike), `Area` (rural/urban), `Channel` (agent/broker), `Payment` (annual/half-yearly), `Second_driver`, `Type_fuel` (D/P/unknown), `Year` (year of renewal) | |
| Group (≥ 10 unequal levels) | `AgeBand`: driver age in 12 bands (18-24, 25-29, …, 75+) | sizes from 938 to 9,746 rows |
| Amount per event | `Cost_claims_year` for policy-years with exactly one claim | 8,943 amounts, median 183 €, mean 525 €, max 37,469 € |

## Data dictionary (columns used)

| Column | Type | Meaning |
|---|---|---|
| ID | int | customer / contract identifier (several yearly rows per ID) |
| Date_last_renewal, Date_next_renewal | date dd/mm/yyyy | start and planned end of the insurance year |
| Date_lapse | date or empty | cancellation date; empty = not cancelled |
| Date_birth, Date_driving_licence | date | used for driver age and licence seniority |
| Distribution_channel | 0/1 | 0 agent, 1 broker |
| Payment | 0/1 | 0 annual, 1 half-yearly |
| N_claims_year | int | number of claims of the year (response Y) |
| Cost_claims_year | float | total cost of the claims of the year (€) |
| Type_risk | 1-4 | 1 motorbike, 2 van, 3 car, 4 agricultural |
| Area | 0/1 | 0 rural, 1 urban (> 30,000 inhabitants) |
| Second_driver | 0/1 | several regular drivers declared |
| Year_matriculation | int | year of registration of the vehicle |
| Power | int | horsepower (0 = missing) |
| Value_vehicle | float | market value of the vehicle (€) |
| Type_fuel | P/D/empty | petrol, diesel, missing |
| Weight | int | kg |

Excluded on purpose: `Premium`, `N_claims_history`, `R_Claims_history` (built from claims: leakage),
`Length` (10,329 missing), `Cylinder_capacity`, `N_doors` (redundant with power/weight/type),
contract-portfolio counters (`Seniority`, `Policies_in_force`, `Max_policies`, `Max_products`, `Lapse`).

## Cleaning log (`mcproject.data.clean`, also saved as `results/step1_cleaning_log.csv`)

| Step | Rows before | Rows after | Removed | Reason |
|---|---|---|---|---|
| exposure > 0 | 105,555 | 90,719 | 14,836 | cancelled on or before the renewal date, or renewal after the window: no time at risk (these rows have almost no claims) |
| renewal before 2018-07-01 | 90,719 | 75,364 | 15,355 | claim rate per exposure collapses for renewals of 2018 Q3 (0.22) and Q4 (0.06): claims not yet reported |
| licence date ≤ renewal date | 75,364 | 75,335 | 29 | licence obtained after the renewal: date error |
| drop agricultural vehicles | 75,335 | 74,688 | 647 | very few rows, almost no claims, different risk |

Repairs without removing rows: text dates parsed; `Power = 0` (1,764 rows, the same rows as missing
fuel type) set to the median power of the vehicle type; missing `Type_fuel` → "Unknown";
`VehAge` clipped to [0, 30].

## Known quality issues
1. **No exposure column**: built from dates; the observation window ends on 31/12/2018.
2. **Reporting delay** at the end of the window (2018 Q3-Q4): removed.
3. **Counts are not independent within a customer.** Within an ID, `N_claims_year` almost never
   increases from one yearly row to the next (≈ 99% of consecutive pairs) and the claim rate falls
   with the position of the row in the customer's history (and with the calendar year: 0.88 in
   2015, 0.82 in 2016, 0.45 in 2017, 0.36 in 2018). This does not match the documented definition
   ("claims of the current year") and is treated as non-stationarity + dependence: Year is a
   covariate, splits and CV folds are by customer, step 9 reports cluster-robust standard errors
   and a fit on one row per customer.
4. **Repeated amounts**: 882 € appears 1,185 times (13% of the amounts) and several small fixed
   amounts (≈ 50-67 €) repeat; they are modelled as atoms in step 11.
5. `Value_vehicle` is the value on 31/12/2019 (after the observation window).

## Loading script
```python
from mcproject.data import load_data      # downloads if needed, then cleans
df = load_data()                           # one row per policy-year, with columns Y and e
```
