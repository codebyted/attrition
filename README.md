# 🧠 Employee Attrition Predictor

A Streamlit app that estimates how likely an employee is to leave, using a CatBoost model
trained on several HR datasets with different column names.

## Features

- **Single employee:** fill in a form and get the probability of leaving, a risk level
  (Low < 30% ≤ Medium < 70% ≤ High), and retention tips based only on the values entered
- **Bulk upload:** score a whole CSV, see High / Medium / Low counts, and download the results
- **Flexible columns:** dozens of header spellings (`dept`, `Monthly_Income`, `left`, ...)
  are mapped to one schema, so CSVs from different sources can be mixed
- Test-set precision, recall and F1 shown in the sidebar

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

A trained model is included (`model/model.pkl`). To retrain after changing the data:

```bash
python train.py
```

Try the **Bulk Upload** tab with `samples/employee_attrition_test.csv`.

## How it works

| File | Role |
| --- | --- |
| `preprocess.py` | Maps column aliases to one schema, casts types and marks missing values. Shared by training and the app, so both see identical features. |
| `train.py` | Loads every CSV in `data/`, removes duplicate rows, skips rows without a valid `Attrition` label, then trains CatBoost. Saves `model/model.pkl`. |
| `app.py` | Streamlit UI for single and bulk predictions. |

Training details:

- 80/20 stratified train/test split. Early stopping uses a separate validation split
  taken from the training data, so the test set is only used for the final scores.
- `scale_pos_weight` balances the minority "Leave" class.
- Columns a CSV does not have stay **missing** (NaN, or `"Missing"` for categories)
  instead of being filled with typical values. Filled values made rows from sparse CSVs
  look like a typical employee, and the model then rated ordinary employees as high risk.

Current test-set results (534 employees):

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Stay | 0.86 | 0.92 | 0.89 |
| Leave | 0.58 | 0.43 | 0.49 |

Accuracy: 0.81

## Data

| File | Rows | Notes |
| --- | --- | --- |
| `data/HR-Employee-Attrition.csv` | 1,470 | IBM HR Analytics Employee Attrition dataset |
| `data/data.csv` | 1,000 | Employee attrition dataset with a different schema |
| `data/employee_data.csv` | 200 | Small dataset with only a few matching columns |
| `samples/employee_attrition_test.csv` | 441 | Unlabelled rows for trying bulk upload (not used in training) |

## Tests

```bash
pip install pytest
pytest
```
