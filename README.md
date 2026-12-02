# Student Dropout Prediction (OULAD)

## Problem
Online universities lose many students who withdraw without warning.
Advisors can only help students they know are at risk. This project
predicts which students will withdraw so that advisors can reach out early.

## Data
OULAD `studentInfo.csv` (Open University Learning Analytics Dataset):
32,593 rows, one row per student per module presentation.
About 31% of students withdrew (target: `dropout = 1`).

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

I recommend the balanced model because [WRITE HERE: why recall matters more
than precision for this problem, in one sentence].

Weakness: [WRITE HERE: one honest weakness of these results].

## Improvements
- [WRITE HERE: improvement 1]
- [WRITE HERE: improvement 2]
- [WRITE HERE: improvement 3]

## How to run
```bash
pip install pandas numpy scikit-learn
python dropout_prediction.py
```
Place `studentInfo.csv` in the same folder as the script.
