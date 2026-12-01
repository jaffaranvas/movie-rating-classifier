# Movie Rating Classifier (3-Class ML Prototype)

A standalone machine learning prototype built on `movie_preference_dataset.csv` to classify movies into **Low**, **Medium**, and **High** audience rating tiers.

## Methodology
- **Cleaning & Target:** 815 raw rows cleaned to **800** rows (15 duplicates removed). Continuous `Audience_Rating` split into 3 quantile classes (`Low` <= 70.5, `Medium` 70.5–78.4, `High` > 78.4).
- **Leakage & ID Removal:** Dropped `Previous_Movie_Rating` and `Movie_ID`.
- **Pipeline:** Stratified 80/20 split with `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numeric features; `SimpleImputer` + `OneHotEncoder` for categorical features) and **5-Fold Stratified Cross-Validation**.
- **Models Compared:** K-Nearest Neighbours (KNN), Decision Tree, and Random Forest.

## Results Summary
- **Decision Tree:** Test Accuracy `0.5375`, Weighted F1 `0.5386`, 5-Fold CV Mean `0.4825`
- **Random Forest:** Test Accuracy `0.5062`, Weighted F1 `0.5029`, 5-Fold CV Mean `0.5825`
- **KNN:** Test Accuracy `0.4750`, Weighted F1 `0.4670`, 5-Fold CV Mean `0.5362`
- **Top Drivers (Random Forest):** `Critic_Score` (`0.2479`) and `Watch_Completion` (`0.2084`).

## How to Run
```bash
pip install -r requirements.txt
python train_and_eval.py
streamlit run app.py