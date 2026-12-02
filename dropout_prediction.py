"""
Student Dropout Prediction (OULAD studentInfo.csv)
==================================================
Goal   : Predict which students will WITHDRAW (drop out) from a course.
Why    : If we can flag likely dropouts early, advisors can reach out in time.
Target : dropout = 1 if final_result == "Withdrawn", else 0.

Process (in order)
------------------
 1. Load the data
 2. Inspect the data (shape, types, missing values, duplicates)
 3. Clean the data (imd_band labels)
 4. Create the target column (dropout)
 5. Quick exploration (dropout rate by group)
 6. Choose features and encode text columns as numbers
 7. Split into train and test
 8. Baseline model (dummy) - the score any real model must beat
 9. Model 1: Logistic Regression
10. Model 2: Logistic Regression with class_weight="balanced"
11. Compare all models in one table
12. Limitations and next steps (for the README)
"""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_score, recall_score, accuracy_score)
from sklearn.model_selection import train_test_split

LINE = "-" * 90


def section(title):
    """Print a clear heading so the console output is easy to follow."""
    print("\n" + LINE)
    print(title)
    print(LINE)


# ----------------------------------------------------------------------------
# 1. LOAD THE DATA
# ----------------------------------------------------------------------------
df = pd.read_csv("./studentInfo.csv")

# ----------------------------------------------------------------------------
# 2. INSPECT THE DATA
#    Questions to answer: how big is it? what types? any missing values?
#    any duplicates? what does one row represent?
# ----------------------------------------------------------------------------
section("2. INSPECT THE DATA")
print(df.head())                       # first 5 rows
print("Shape (rows, columns):", df.shape)
df.info()                              # column types and non-null counts
print("Missing values per column:\n", df.isnull().sum())
print("Fully duplicate rows:", df.duplicated().sum())

# What does one row represent?
# id_student repeats (same student can take several modules), but the
# combination (student, module, presentation) is unique. So:
# ONE ROW = ONE STUDENT IN ONE MODULE PRESENTATION.
print("Repeated student ids:", df["id_student"].duplicated().sum())
print("Repeated (student, module, presentation):",
      df.duplicated(subset=["id_student", "code_module",
                            "code_presentation"]).sum())

# Look at the target column and the column with the odd symbol
print("imd_band values:\n", df["imd_band"].value_counts(dropna=False))
print("final_result counts:\n", df["final_result"].value_counts())
print("final_result %:\n",
      (df["final_result"].value_counts(normalize=True) * 100).round(2))

# ----------------------------------------------------------------------------
# 3. CLEAN THE DATA
#    imd_band has two problems: "10-20" is missing its % sign (unlike the
#    other bands) and "?" stands for unknown.
# ----------------------------------------------------------------------------
section("3. CLEAN imd_band")
df["imd_band"] = df["imd_band"].replace({"10-20": "10-20%", "?": "Unknown"})
print(df["imd_band"].value_counts())

# ----------------------------------------------------------------------------
# 4. CREATE THE TARGET
#    dropout = 1 if the student Withdrew, otherwise 0
#    (Pass, Fail and Distinction all count as "stayed").
# ----------------------------------------------------------------------------
section("4. TARGET COLUMN")
df["dropout"] = np.where(df["final_result"] == "Withdrawn", 1, 0)
print(df["dropout"].value_counts())
print("Overall dropout rate (%):", round(df["dropout"].mean() * 100, 2))

# ----------------------------------------------------------------------------
# 5. QUICK EXPLORATION
#    Average of the dropout column = dropout rate, so groupby + mean shows
#    which groups drop out more.
# ----------------------------------------------------------------------------
section("5. DROPOUT RATE BY GROUP")
for col in ["num_of_prev_attempts", "highest_education"]:
    rate = df.groupby(col)["dropout"].agg(["mean", "count"])
    rate["mean"] = (rate["mean"] * 100).round(2)   # convert to a percentage
    rate = rate.rename(columns={"mean": "dropout_rate_%"})
    print(rate, "\n")

# ----------------------------------------------------------------------------
# 6. FEATURES AND ENCODING
#    The model only understands numbers, so text columns (code_module,
#    imd_band) are converted to 0/1 columns with get_dummies (one-hot).
#    drop_first=True removes one redundant column per feature.
# ----------------------------------------------------------------------------
section("6. FEATURES AND ENCODING")
features = ["code_module", "imd_band", "num_of_prev_attempts",
            "studied_credits"]

X = pd.get_dummies(df[features], columns=["code_module", "imd_band"],
                   drop_first=True)
y = df["dropout"]
print("Feature matrix shape:", X.shape)

# ----------------------------------------------------------------------------
# 7. TRAIN / TEST SPLIT
#    80% to learn from, 20% kept hidden to test honestly.
#    stratify=y keeps the same dropout share (about 31%) in both parts.
#    random_state=42 makes the split repeatable.
# ----------------------------------------------------------------------------
section("7. TRAIN / TEST SPLIT")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print("Train:", X_train.shape, " Test:", X_test.shape)


# ----------------------------------------------------------------------------
# Helper: fit a model, predict on the TEST data, print the key metrics.
#
# Confusion matrix layout (dropout = 1 is the "positive" class):
#       [[TN  FP]      TN = stayed, predicted stayed
#        [FN  TP]]     FP = stayed, predicted dropout (false alarm)
#                      FN = dropped out, missed by the model
#                      TP = dropped out, caught by the model
#
# Precision = TP / (TP + FP)  -> when it flags a dropout, how often is it right?
# Recall    = TP / (TP + FN)  -> of all real dropouts, how many did it catch?
# For this project RECALL matters most: a missed dropout (FN) means no one
# helps that student, while a false alarm (FP) only costs a check-in message.
# ----------------------------------------------------------------------------
results = []


def evaluate(name, model):
    model.fit(X_train, y_train)            # learn from the training data
    y_pred = model.predict(X_test)         # predict on unseen test data

    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred, zero_division=0))

    results.append({
        "model": name,
        "accuracy": round(accuracy_score(y_test, y_pred), 3),
        "precision_dropout": round(
            precision_score(y_test, y_pred, zero_division=0), 3),
        "recall_dropout": round(recall_score(y_test, y_pred), 3),
    })


# ----------------------------------------------------------------------------
# 8. BASELINE: the "lazy" model that always predicts the most common class
#    (stayed). Its accuracy looks decent, but it catches ZERO dropouts, so
#    accuracy alone is misleading. Any real model must beat this on recall.
# ----------------------------------------------------------------------------
section("8. BASELINE (always predicts: stayed)")
evaluate("Dummy (most frequent)", DummyClassifier(strategy="most_frequent"))

# ----------------------------------------------------------------------------
# 9. MODEL 1: plain Logistic Regression
#    High precision but very low recall: with 69% stayers, the model plays
#    safe and rarely predicts "dropout".
# ----------------------------------------------------------------------------
section("9. LOGISTIC REGRESSION")
evaluate("Logistic Regression", LogisticRegression(max_iter=1000))

# ----------------------------------------------------------------------------
# 10. MODEL 2: Logistic Regression with class_weight="balanced"
#     Mistakes on the rarer class (dropouts) now count more, so the model
#     flags more students: recall goes up, precision goes down. This is the
#     trade-off we want here.
# ----------------------------------------------------------------------------
section("10. LOGISTIC REGRESSION (class_weight='balanced')")
evaluate("Logistic Regression (balanced)",
         LogisticRegression(max_iter=1000, class_weight="balanced"))

# ----------------------------------------------------------------------------
# 11. COMPARE ALL MODELS (this table can go straight into the README)
# ----------------------------------------------------------------------------
section("11. RESULTS SUMMARY")
print(pd.DataFrame(results).to_string(index=False))

# ----------------------------------------------------------------------------
# 12. LIMITATIONS AND NEXT STEPS (for the README "Improvements" section)
# ----------------------------------------------------------------------------
# - Only 4 features were used. Try gender, age_band, region, disability and
#   highest_education too.
# - Try other models: Random Forest, Gradient Boosting.
# - Tune the decision threshold (default 0.5) to trade precision for recall.
# - The same student can appear in both train and test (3,808 repeated ids),
#   so scores may be slightly optimistic. A group-based split by id_student
#   would fix this.
# - Add behaviour data (clicks on the learning platform) from the other
#   OULAD files; early activity is usually the strongest dropout signal.
