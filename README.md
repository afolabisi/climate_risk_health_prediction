# Climate Risk and Health Prediction — End-to-End Machine Learning Solution

An end-to-end supervised machine learning project predicting **climate-sensitive mortality (`is_climate_sensitive`)** across rural and peri-urban communities in Uganda using demographic, geographic, temporal, and meteorological data (2007–2022)[cite: 14, 15, 23].

---

## 1. Business & Public Health Problem Understanding

Climate variability—including rising temperatures, sharp diurnal thermal swings, and bimodal rainfall cycles—directly drives climate-sensitive health outcomes such as malaria surges, waterborne diarrheal illnesses, heat stress, and pediatric malnutrition.

* **Objective:** Build and evaluate a binary classification pipeline to predict whether a recorded mortality event is **climate-sensitive (`is_climate_sensitive = 1`)** or **non-climate-sensitive (`is_climate_sensitive = 0`)**[cite: 14, 17].
* **Stakeholder & Public Health Value:** Accurate risk prediction enables district health officers, regional hospitals, and meteorological agencies to identify vulnerable age cohorts, high-risk parishes, and seasonal surge windows—allowing proactive vector control, oral rehydration distribution, and clinical triage before mortality spikes occur.
* **Key Modeling Challenges:**
  * Moderate class imbalance (**65.04% climate-sensitive** vs. **34.96% non-climate-sensitive**)[cite: 17].
  * High-cardinality spatial locations (**39 unique locations** in `Train` vs. **11 locations** in `Test`, including unseen parishes)[cite: 3, 6].
  * Near-zero linear correlation between raw single-day weather variables and mortality, requiring non-linear feature engineering and tree-based ensemble models[cite: 20].

---

## 2. Dataset Overview & Data Cleaning Pipeline

The raw dataset comprised **`3,146` training records** (13 columns) and **`1,030` test records** (12 unlabeled columns) spanning **October 2007 to December 2022**[cite: 13, 15].

| Data Hygiene Step | Audit Finding | Remediation Applied |
| :--- | :--- | :--- |
| **1. Duplicate Removal** | `0` duplicate `ID`s, but **2 exact duplicate clinical records** logged under separate `ID`s in `Train` | Deduplicated across all feature columns, reducing `Train` from `3,146` $\rightarrow$ **`3,144` unique records**[cite: 15, 17]. |
| **2. Missing Value Audit** | `0` null values across `Train` and `Test` | Verified completeness across all numeric and categorical columns[cite: 2, 13]. |
| **3. Data Type Parsing** | `deathdate` stored as plain text (`object`/`str`) | Converted to `datetime64` (`2007-10-02` to `2022-12-13` in Train; `2007-11-24` to `2022-05-17` in Test)[cite: 15]. |
| **4. Categorical Standardization** | Inconsistent formatting in settlement zone (`Peri_urban`) and whitespace risks | Standardized to canonical Title Case (`Rural`, `Peri-Urban`; `Male`, `Female`) and stripped trailing whitespace[cite: 16]. |
| **5. Logical & Range Audit** | Checked `age` (`0–120`), temperature ordering (`min <= avg <= max`), and `precipitation >= 0` | Confirmed `0` impossible ages, `0` temperature logic errors, and `0` negative rainfall records[cite: 16]. |
| **6. Identifier Isolation** | `ID` is an arbitrary row key that would cause overfitting | Saved `Test` `ID`s separately for final prediction mapping and excluded `ID` from model training. |

---

## 3. Exploratory Data Analysis (EDA) & Key Insights

1. **Target Class Imbalance (`65.04%` vs. `34.96%`):**
   * Out of `3,144` verified deaths, **`2,045` (`65.04%`)** are climate-sensitive (`1`) and **`1,099` (`34.96%`)** are non-climate-sensitive (`0`)[cite: 17]. This motivated using **Stratified validation**, class weighting, and **ROC-AUC / PR-AUC / Balanced Accuracy / F1-Score** rather than relying solely on raw accuracy.
2. **Pediatric Vulnerability Dominates Risk:**
   * **Children (`0–5` years)** suffer the highest climate-sensitive mortality burden—with **over 80% (`~0.83`)** of recorded deaths classified as climate-sensitive across both **Rural** and **Peri-Urban** zones, compared to `~50%–53%` in Adults and `~25%–33%` in the Elderly[cite: 18].
3. **Bimodal Seasonal Surges:**
   * Climate-sensitive mortality share peaks in **January (`~69.5%`)**, **November (`~69.1%`)**, and **April–July (`~65.5%–68.0%`)**, aligning with East African rainy/post-rainy vector and waterborne transmission cycles, while dipping in **March (`~59.8%`)** and **September–October (`~61.1%–61.4%`)**[cite: 19].
4. **Multi-Year Trajectory & Post-2019 Rebound (2007–2022):**
   * Climate-sensitive mortality share declined steadily from **~79% in 2008** to a low of **~48% in 2019** (reflecting public health and vector-control gains), before rebounding sharply to **~68% in 2022**—underscoring the urgency for predictive early-warning systems[cite: 23].
5. **Non-Linear Weather Dynamics:**
   * `age` shows the strongest linear correlation with the target (`r = -0.44`), whereas single-day weather features (`avg_temperature`, `max_temperature`, `min_temperature`, `precipitation`) exhibit near-zero linear correlation (`-0.04` to `+0.03`) and strong multicollinearity (`avg_temperature` vs. `max_temperature`, `r = 0.92`), confirming the need for engineered thermal-range features and non-linear tree ensembles[cite: 20].

---

## 4. Feature Engineering & Leak-Free Preprocessing Pipeline

### Domain-Driven Features Engineered
* **Temporal & Seasonal Indicators:** Extracted `year`, `month`, `age_group` (ordered developmental stages: `Child`, `Teenagers`, `Adult`, `Elderly`), and seasonal cycles from `deathdate`[cite: 18, 23, 24].
* **Meteorological Stress Features:** Engineered **`temp_range` (`max_temperature - min_temperature`)** to capture daily diurnal thermal stress alongside `precipitation`, `min_temperature`, `max_temperature`, and `avg_temperature`[cite: 31].

### Golden-Rule Leak-Free Preprocessing Order
All transformations were executed strictly **after** splitting into training and validation sets (`n = 629` validation records) to prevent data leakage[cite: 26]:
1. **Encoding:**
   * **One-Hot Encoding (`handle_unknown="ignore"`):** Applied to nominal features (`zone`, `gender`, `location`) to avoid introducing false numeric ordering[cite: 24, 31].
   * **Ordinal Encoding:** Applied to ordered developmental stages (`ord__age_group`)[cite: 24, 31].
2. **Feature Scaling:**
   * **StandardScaler:** Fitted exclusively on training folds and applied to numeric features for distance- and margin-based models (**Logistic Regression**, **KNN**, **SVM**).
   * **Passthrough (Unscaled):** Preserved raw scales for tree-based ensembles (**Random Forest**, **Gradient Boosting**), whose splits are invariant to monotonic transformations[cite: 31, 33].
3. **Class Imbalance Handling:**
   * Applied **`class_weight="balanced"`**, sample weighting, and neighborhood hyperparameter tuning (`k`-neighbors) across models to protect minority-class detection without distorting validation distributions.

---

## 5. Model Development, Tuning & Evaluation Comparison

Five distinct classification model families were trained, tuned, and evaluated across multiple metrics (**ROC-AUC**, **PR-AUC / Average Precision**, **Balanced Accuracy**, **Overall Accuracy**, **Macro F1**, **Log Loss**, **Precision**, and **Recall**) against a **>70% performance benchmark**[cite: 26, 27, 29, 32, 34]:

| Model | Scaling & Encoding | Imbalance / Tuning Strategy | ROC-AUC | PR-AUC (AP) | Balanced Acc | Overall Acc | Class 1 Precision | Class 1 Recall | Class 1 F1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Logistic Regression** *(Linear Baseline)* | StandardScaler + One-Hot + Ordinal | `class_weight='balanced'` | **80.8%** | — | **73.1%** | **73.0%** | **83.0%** | 74.0% | 0.78 |
| **2. K-Nearest Neighbors (KNN)** | StandardScaler + One-Hot + Ordinal | Tuned `n_neighbors` (`k=5` $\rightarrow$ `k=25`) | **82.0%** *(tuned)* | — | 69.0% *(untuned)* | 69.0% *(untuned)* | 80.0% | 69.0% | 0.75 |
| **3. Random Forest Classifier** | Passthrough + One-Hot + Ordinal | `class_weight='balanced'` | — | **88.3%** | **71.4%** | **74.0%** | 80.0% | **79.0%** | **0.80** |
| **4. Gradient Boosting** *(Champion Model)* | Passthrough + One-Hot + Ordinal | Sample/Class Weighting | **81.5%** | **89.0%** | **71.7%** | **72.0%** | **87.0%** | 68.0% *(0.50 cutoff)* | 0.76 |
| **5. Support Vector Machine (SVM)** | StandardScaler + One-Hot + Ordinal | `class_weight='balanced'` | 78.6% | — | **71.7%** | 70.0% | 84.0% | 67.0% | 0.75 |

### Why Gradient Boosting & Random Forest Outperformed Linear/Distance Models
* **Gradient Boosting (Champion Model):** Delivered our highest **PR-AUC (`89.0%`)**, lowest **Log Loss (`0.505`)**, highest **Class 1 Precision (`87.0%`)**, and **81.5% ROC-AUC**—providing the strongest probability ranking and calibration for tiered public health risk alerts[cite: 32, 33].
* **Random Forest (Best Default-Threshold F1/Recall):** Achieved the highest default-cutoff **Class 1 F1-Score (`0.80`)**, **Recall (`79.0%`)**, and **Overall Accuracy (`74.0%`)**[cite: 29]. Crucially, feature importance confirmed that Random Forest relies on transferable biological and weather drivers—**`age` (`#1`)**, **`year` (`#2`)**, **`age_group` (`#3`)**, **`precipitation` (`#4`)**, and engineered **`temp_range` (`#5`)**—rather than overfitting to memorized parish names like Logistic Regression[cite: 24, 31].
* **KNN & SVM Insights:** Tuning KNN from `k=5` (`0.803`) to `k=25` (`0.820` ROC-AUC) reduced neighborhood variance, while SVM (`78.6%` ROC-AUC, `FN=135`, `TP=274`) showed higher false negatives due to high-dimensional One-Hot location sparsity[cite: 27, 34, 35].

---

## 6. Actionable Public Health Recommendations

1. **Prioritize Pediatric Protection (`age <= 5`):** Because young children exhibit `>80%` climate-sensitive mortality share and rank as the `#1` predictor across tree models, district health teams should focus insecticide-treated bed nets, oral rehydration therapy, and rapid fever triage on under-5 households[cite: 18, 31].
2. **Deploy Weather-Triggered Clinic Alerts:** Use `precipitation` and daily `temp_range` (diurnal thermal swing) thresholds to trigger automated SMS advisories to rural health centers during wet-and-warm vector surges[cite: 31].
3. **Pre-Position Medical Supplies Ahead of Seasonal Peaks:** Schedule antimalarial, hydration, and diagnostic restocking 3–4 weeks ahead of the **April–July** and **November** seasonal surges[cite: 19].

---

## 7. Repository Structure & Workflow Transparency

```text
climate-risk-health-prediction/
├── README.md                          # Complete project documentation, methodology & findings
├── Notebooks
├── Html_folder
└── Visuals
# climate_risk_health_prediction
