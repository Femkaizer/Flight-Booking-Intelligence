# Flight Booking Intelligence
### Behavioral Segmentation & Conversion Analytics

**Data Analyst Portfolio | Online Travel & Airline Analytics | December 2026**

## Executive Summary

Which booking behaviors are associated with lower conversion, and where should a travel platform investigate growth opportunities first?

Analyzing 50,000 booking observations from the British Airways Data Science Job Simulation, this project identifies three behavioral segments and highlights a clear priority: **travelers with longer flights and extended stays**. They account for 45.25% of development observations but convert at only 10.94%, versus a 14.96% development benchmark. Their lower conversion is reproduced in the internal holdout set.

| Booking observations | Overall completion rate | Behavioral segments | Priority-segment opportunity* |
|---:|---:|---:|---:|
| 50,000 | 14.96% | 3 | ~726 additional bookings |

*Hypothetical benchmark scenario at the observed development volume; not a forecast.*

**Skills demonstrated:** Python · Pandas · Scikit-learn · exploratory data analysis · K-Means clustering · statistical validation · business communication

## 1. Dataset & Business Scope

- **Source:** [British Airways Data Science Job Simulation — Forage](https://www.theforage.com/simulations/british-airways/data-science-yqoz), `customer_booking.csv`.
- **Year:** The programme is documented in a [12 April 2023 listing](https://www.kentprospectus.co.uk/courses/Work-Experience-Detail/data-science-at-british-airways-via-the-forage-137), with a [public walkthrough dating to November 2022](https://www.youtube.com/watch?v=p7b8IRHMZts). The exact dataset release and transaction collection years are not disclosed or verified; the CSV contains no booking dates.
- **Scope:** 50,000 booking-level observations, 13 predictors and one outcome (`booking_complete`); 7,478 completed bookings, 42,522 incomplete observations, 799 route codes and 104 booking-origin categories.
- **KPI:** Booking completion rate = completed observations / total observations. This is a sample-level proxy, not a platform-wide funnel conversion rate.

This is an independent portfolio project exploring implications for online travel agencies (OTAs), including Agoda. It is not an analysis of Agoda's internal data. The underlying transaction provenance and representativeness are unverified.

## 2. Key Business Findings

The following exploratory comparisons use the 39,999-observation development set (baseline: 14.955%).

| Finding | Evidence | Business implication |
|---|---|---|
| Mobile conversion gap | Internet 15.47% (n=35,589) vs. Mobile 10.84% (n=4,410); gap 4.63 percentage points (pp). | Investigate mobile booking friction and differences in traveler mix. |
| Advance booking behavior | 8–14 days: 18.01%; 61–180 days: 13.37% across 11,964 observations (29.91% share). | Test relevant reminders or price-alert messaging for longer planning windows. |
| Intended stay duration | 4–7 days: 19.37% (n=16,568); 15–60 days: 10.22% (n=16,975). | Investigate whether flexible booking options or long-stay bundles address unmet needs. |
| High-volume behavioral opportunity | Solo, 15–30 day stays: 10.28% (n=8,026), representing 20.07% of development observations. | Prioritize investigation of longer-stay solo booking behavior. |

Evidence: [Exploratory Data Analysis](Notebooks/03_EDA.ipynb), Q1–Q4. These are observed associations, not established causal effects.

**Selected EDA figures**

![Booking completion rate by sales channel, with Wilson intervals](Figures/03_EDA/booking_completion_rate_by_sales_channel.png)

*Sales channel (Q2): Internet vs. Mobile completion rates against the development baseline. Error bars show nominal 95% Wilson intervals.*

![Booking completion rate by purchase lead, with Wilson intervals](Figures/03_EDA/booking_completion_rate_by_purchase_lead.png)

*Purchase lead (Q3): completion varies nonlinearly across lead-time groups. Error bars show nominal 95% Wilson intervals.*

![Booking completion rate by length of stay, with Wilson intervals](Figures/03_EDA/booking_completion_rate_by_length_of_stay.png)

*Length of stay (Q4): 4–7 day stays have the highest observed conversion, while 15–60 day stays sit below the baseline. Error bars show nominal 95% Wilson intervals.*

![Booking conversion by travel group and stay duration](Figures/03_EDA/booking_conversion_by_travel_group_and_stay_duration.png)

*Travel group × intended stay duration (Q4): color shows booking completion rate; combinations with fewer than 100 observations are masked. Source: [Exploratory Data Analysis](Notebooks/03_EDA.ipynb).*

## 3. Behavioral Segmentation

K-Means was applied to seven behavioral features: passenger count, purchase lead, intended stay length, flight duration, and preferences for baggage, seating and meals. The booking outcome was excluded from clustering inputs and used for subsequent conversion profiling.

| Segment | Observations / share | Dev. conversion | Holdout conversion | Distinctive behavior |
|---|---:|---:|---:|---|
| **C0 — Longer-flight, extended-stay** | 18,100 / 45.25% | **10.94%** | **10.96%** | Median stay 22 days; mean flight duration 8.60 hours |
| C1 — Advance-planning groups | 4,063 / 10.16% | 16.47% | 18.57% | Mean 3.98 passengers; median lead 107 days; baggage interest 80.04% |
| C2 — Short-stay travelers | 17,836 / 44.59% | 18.68% | 18.16% | Median stay 5 days; mean flight duration 5.98 hours |

![Booking completion rate by behavioral segment, with Wilson intervals](Figures/04_Behavioral_Segmentation/booking_completion_rate_by_behavioral_segment.png)

*Source: [Behavioral Segmentation](Notebooks/04_Behavioral_Segmentation.ipynb), development-set profiles. Error bars show nominal 95% Wilson intervals.*

![Behavioral segment profile heatmap](Figures/04_Behavioral_Segmentation/behavioral_segment_profile_heatmap.png)

*Relative feature profiles for clusters C0–C2, expressed as differences from the overall feature mean. C0 combines longer stays and longer flights; C1 has substantially higher passenger counts and purchase lead.*

## 4. Analytical Reliability & Validation

| Technique | What it establishes |
|---|---|
| Data quality checks | Zero missing values; basic range and category checks; 719 exact duplicate rows beyond first occurrences, retained because booking IDs are unavailable. |
| Sensitivity analysis | Removing exact duplicates changes overall conversion by only +0.042 pp (14.956% → 14.998%). IQR screening flags 9,544 observations (19.09%); these are retained, not assumed erroneous. |
| Statistical uncertainty | 95% Wilson score intervals; a 100-observation reporting threshold for primary comparisons. Internet CI: 15.09–15.85%; Mobile CI: 9.96–11.79%. |
| Robustness checks | Restricting stay-duration comparisons to round trips changes observed rates by at most 0.19 pp across represented stay bins. |
| Group-aware split | StratifiedGroupKFold (seed 42), development 39,999 / holdout 10,001; identical full predictor records kept in the same partition. |
| Preprocessing | Log1p for lead time and stay length; StandardScaler fitted on development numerical features; binary flags remain 0/1. |
| Cluster selection | Tested K=2–10 using inertia, silhouette, Davies–Bouldin and Calinski–Harabasz. K=3 has the highest sampled silhouette (0.229), with a minimum cluster share of 10.16%. |
| Cluster stability | Five group-aware subsampling runs, compared on a common development anchor subset: mean pairwise Adjusted Rand Index (ARI) 0.994; exact-duplicate sensitivity ARI 0.9982. |
| Internal holdout | Fixed cluster centers applied without refitting; segment shares shift by less than 0.78 pp, and C0 remains the lowest-conversion segment. |

The modest silhouette score indicates overlapping groups, despite high stability. K=5 has a similar silhouette (0.225); K=3 is a pragmatic, interpretable choice rather than a uniquely optimal partition. PCA (53.92% explained variance in two components) is used for visualization only.

![Impact of duplicate removal on booking conversion](Figures/02_Data_Cleaning/duplicate_removal_impact_on_conversion.png)

*Duplicate sensitivity: removing 719 exact duplicate rows moves overall booking completion from 14.956% to 14.998% (+0.042 pp). Duplicates are retained in the primary analysis.*

![Cluster selection metrics for K=2 through K=10](Figures/04_Behavioral_Segmentation/cluster_selection_metrics.png)

*Cluster selection diagnostics: elbow inertia, silhouette score, Davies–Bouldin index and Calinski–Harabasz score across K=2–10. K=3 has the highest sampled silhouette score.*

![Traveler behavioral segmentation — PCA projection](Figures/04_Behavioral_Segmentation/traveler_behavioral_segmentation_pca.png)

*PCA projection of the behavioral segments (visualization only; sampled for display). The overlapping clusters are consistent with the modest silhouette score. Source: [Behavioral Segmentation](Notebooks/04_Behavioral_Segmentation.ipynb).*

## 5. Growth Strategy

| Priority | Proposed action | Validation plan |
|---|---|---|
| 1 — C0 | Investigate extended-stay booking friction; test clearer flexible booking and long-stay options. | Randomized A/B test within eligible traffic; measure booking completion and monitor cancellation and contribution margin where available. |
| 2 — C1 | Test group-focused booking and baggage bundles. | Compare booking completion and ancillary attachment against a control. |
| 3 — C2 | Maintain a streamlined short-stay experience; test relevant flight + accommodation recommendations. | Monitor completion and incremental attachment without degrading checkout performance. |

**Opportunity scenario — C0:** if its conversion reaches the development benchmark, with other segments and volume unchanged:

`18,100 × (5,982 / 39,999) − 1,981 ≈ 726 additional completed bookings`

Overall development conversion would move from 14.96% to approximately 16.77% (+1.81 pp). This is an illustrative scenario, not an experimentally demonstrated uplift. Mobile and stay-based opportunities may overlap with C0 and must not be added together.

![Behavioral segment opportunity matrix](Figures/04_Behavioral_Segmentation/behavioral_segment_opportunity_matrix.png)

*Booking share versus completion rate by segment. Bubble size reflects observation count; the vertical dashed line marks the equal-share benchmark (33.3%) and the horizontal line marks the development baseline. C0 combines the largest share with below-baseline conversion.*

## 6. Limitations

- No customer or booking identifiers, timestamps, fares or revenue: no longitudinal customer segmentation, seasonality, revenue impact or causal attribution can be established.
- The sample is heavily round-trip (98.99% in development); no stays of 8–14 days are present. Results may not generalize to other traffic or periods.
- Wilson intervals assume independent observations; this assumption cannot be verified, especially with retained duplicates. Exploratory comparisons are not adjusted for confounders or multiple testing.
- Holdout validation is internal to the same dataset, not external or time-based. Feature weighting affects cluster structure. Proposed actions require experiments.

## 7. Reproducibility

**Stack:** Python · Pandas · Scikit-learn · Matplotlib · Seaborn

**Repository structure**

```text
Data/                  # local dataset (not committed)
Notebooks/             # 01–04 analysis notebooks
Figures/               # 21 exported figures
scripts/               # figure export utility
requirements.txt
README.md
```

| Notebook | Scope |
|---|---|
| [01 — Data Understanding](Notebooks/01_Data_Understanding.ipynb) | Schema, descriptive statistics, duplicate and IQR checks |
| [02 — Data Cleaning](Notebooks/02_Data_Cleaning.ipynb) | Validity and duplicate sensitivity |
| [03 — EDA](Notebooks/03_EDA.ipynb) | Four completed business questions: overall performance, sales channel, lead time and traveler behavior |
| [04 — Behavioral Segmentation](Notebooks/04_Behavioral_Segmentation.ipynb) | Feature engineering, clustering, validation, profiles and growth scenarios |

All 21 notebook figures are exported to [`Figures/`](Figures), organised into one sub-folder per notebook with file names derived from each figure title. Re-export them at any time with `python scripts/extract_figures.py` (no re-execution of the notebooks required).

| Notebook | Figure folder | Figures |
|---|---|---:|
| 01 — Data Understanding | [`Figures/01_Data_Understanding/`](Figures/01_Data_Understanding) | 4 |
| 02 — Data Cleaning | [`Figures/02_Data_Cleaning/`](Figures/02_Data_Cleaning) | 1 |
| 03 — EDA | [`Figures/03_EDA/`](Figures/03_EDA) | 8 |
| 04 — Behavioral Segmentation | [`Figures/04_Behavioral_Segmentation/`](Figures/04_Behavioral_Segmentation) | 8 |

To reproduce:

1. Create an environment and install the pinned dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Obtain `customer_booking.csv` through the source programme and place it under `Data/`. The dataset is not redistributed with this repository; keep it private unless redistribution rights are confirmed.
3. Open the notebooks in your preferred Jupyter frontend (e.g., VS Code or JupyterLab) and execute them in order. Notebooks resolve `Data/customer_booking.csv` whether launched from the repository root or from `Notebooks/`.

No supervised conversion prediction model is used.

**Method references:** [NIST — Binomial confidence intervals](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm) · [Scikit-learn — Clustering](https://scikit-learn.org/stable/modules/clustering.html) · [Adjusted Rand Index](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html) · [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html).
