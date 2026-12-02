# Student Dropout Prediction (OULAD)

## Problem
Online universities lose many students who withdraw without warning.
Advisors can only help students they know are at risk. This project
predicts which students will withdraw so that advisors can reach out early.

## Data
Open University Learning Analytics Dataset (OULAD), file `studentInfo.csv`:
32,593 rows, one row per student per module presentation.
About 31% of students withdrew (target: `dropout = 1`).

Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset)
(CC BY 4.0). Download the zip, extract `studentInfo.csv`, and place it
in the same folder as the script.

## Approach
1. Cleaned `imd_band` (fixed the "10-20" and "?" labels).
2. Created the target: `dropout = 1` if `final_result` is "Withdrawn", else 0.
3. Features: `code_module`, `imd_band`, `num_of_prev_attempts`,
   `studied_credits` (text columns one-hot encoded).
4. 80/20 stratified train/test split.
5. Compared a dummy baseline, logistic regression, and logistic regression
   with `class_weight="balanced"`.

## Results (test set, dropout = positive class)
| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| Dummy (always "stayed") | 0.69 | 0.00 | 0.00 |
| Logistic Regression | 0.70 | 0.63 | 0.12 |
| Logistic Regression (balanced) | 0.63 | 0.43 | 0.56 |

I recommend the balanced model because a missed dropout means a student
gets no support and leaves, while a false alarm only costs an advisor one
extra check-in.

Weakness: precision is only 0.43, so more than half of the flagged students
would not have dropped out, and the model uses only 4 features.

## Improvements
- Add more features such as `age_band`, `gender`, `region`, `disability`
  and `highest_education`.
- Try stronger models, such as Random Forest and Gradient Boosting, and tune
  the decision threshold to trade precision for recall.
- Split the data by `id_student`, because the same student can appear in
  both train and test, and add learning-platform activity data from the
  other OULAD files.

## How to run
```bash
pip install pandas numpy scikit-learn
python dropout_prediction.py
```
Place `studentInfo.csv` in the same folder as the script.
