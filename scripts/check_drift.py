import warnings

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import TARGET, feature_columns, load_params

warnings.filterwarnings("ignore")

ref = pd.read_csv("data/processed/train.csv")
cur = pd.read_csv("data/raw/fresh.csv")

## mean check on initial and new data
for col in ["monthly_charges", "num_support_calls"]:
    print(f"{col}: было {ref[col].mean():.2f}, стало {cur[col].mean():.2f}")

print("оптика:", (ref.internet_service == "fiber").mean(), "->", (cur.internet_service == "fiber").mean())
print("отток:", ref.churn.mean(), "->", cur.churn.mean())

## ROC AUC on test data
params = load_params()
model = joblib.load("models/model.joblib")

print("\nROC_AUC fresh:", roc_auc_score(cur[TARGET], model.predict_proba(cur[feature_columns(params)])[:, 1]))

## drift by segment
test = pd.read_csv("data/processed/test.csv")
cols = feature_columns(params)

roc_test = roc_auc_score(test[TARGET], model.predict_proba(test[feature_columns(params)])[:, 1])
print(f"\nROC_AUC test: {roc_test:.4f}")


def roc_auc_by_segment(df, segment_col: str):
    global cols
    global roc_test

    print(f"\nROC_AUC by {segment_col}")

    data = []
    for segment, group in test.groupby(segment_col):
        proba = model.predict_proba(group[cols])[:, 1]
        if group[TARGET].nunique() < 2:
            continue  # в срезе один класс, ROC-AUC не определён
        roc_seg = roc_auc_score(group[TARGET], proba)
        data.append([segment, len(group), round(roc_seg, 4), round(roc_seg - roc_test, 4)])

    seg_df = pd.DataFrame(data, columns=["segment", "n", "roc_auc", "delta"])
    seg_df.sort_values(by="segment", inplace=True)
    print(seg_df.to_markdown(index=False))


roc_auc_by_segment(test, "contract_type")
roc_auc_by_segment(test, "internet_service")

test["tenure_group"] = pd.cut(
    test["tenure_months"],
    bins=[0, 12, 36, float("inf")],
    labels=["new (<12)", "middle (12-36)", "old (>36)"],
)
roc_auc_by_segment(test, "tenure_group")
