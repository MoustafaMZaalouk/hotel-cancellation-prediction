"""Hotel booking cancellation prediction with a time-based split.

Data: Hotel Booking Demand (Antonio, Almeida, Nunes, 2019), file hotel_bookings.csv (see README).
Train on bookings arriving before 2017-01-01 and test on bookings arriving in 2017, so the test set is the future.
"""
import json, sys
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 42
df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "hotel_bookings.csv")
months = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                      "September", "October", "November", "December"], 1)}
df["arrival_month_num"] = df.arrival_date_month.map(months)
# Leakage: these are only known after the outcome (reservation_status is the label in disguise).
LEAK = ["reservation_status", "reservation_status_date", "assigned_room_type"]  # assigned_room_type is set at or after check-in
y = df.pop("is_canceled").values
df = df.drop(columns=LEAK + ["arrival_date_month"])
df["total_nights"] = df.stays_in_weekend_nights + df.stays_in_week_nights
df["agent"] = df.agent.astype(str)  # ids as categories
df["company"] = df.company.notna().astype(int) if df.company.dtype != object else (df.company != "NULL").astype(int)
df["children"] = df.children.fillna(0)

cat = ["hotel", "meal", "country", "market_segment", "distribution_channel", "reserved_room_type",
       "deposit_type", "customer_type", "agent"]
num = [c for c in df.columns if c not in cat]
for c in ("agent", "country"):  # collapse rare categories (also keeps cardinality <= 255 for the boosted model)
    keep = df[c].value_counts()[lambda v: v >= 100].index
    df[c] = df[c].where(df[c].isin(keep), "other")
train = (df.arrival_date_year < 2017).values
test = ~train
print("train", int(train.sum()), "test", int(test.sum()), "cancel rate train/test",
      round(y[train].mean(), 3), round(y[test].mean(), 3))


def metrics(p):
    pred = (p >= 0.5).astype(int)
    return dict(roc_auc=roc_auc_score(y[test], p), pr_auc=average_precision_score(y[test], p),
                accuracy=float((pred == y[test]).mean()), precision=precision_score(y[test], pred),
                recall=recall_score(y[test], pred), f1=f1_score(y[test], pred))


res = {"test_cancel_rate": round(float(y[test].mean()), 3),
       "majority_class_accuracy": round(float(1 - y[test].mean()) if y[test].mean() < .5 else float(y[test].mean()), 3)}

lr_pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat),
                            ("n", StandardScaler(), num)])
lr = make_pipeline(lr_pre, LogisticRegression(max_iter=2000)).fit(df[train], y[train])
res["logistic_regression"] = metrics(lr.predict_proba(df[test])[:, 1])

gb_pre = ColumnTransformer([("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat)],
                           remainder="passthrough")
cat_mask = [True] * len(cat) + [False] * len(num)
gb = make_pipeline(gb_pre, HistGradientBoostingClassifier(categorical_features=cat_mask, random_state=SEED,
                                                           max_iter=300, learning_rate=0.1))
gb.fit(df[train], y[train])
res["hist_gradient_boosting"] = metrics(gb.predict_proba(df[test])[:, 1])

res["note_deposit_type_share_cancel"] = df.assign(y=y).groupby("deposit_type").y.mean().round(3).to_dict()
res = json.loads(json.dumps(res, default=float))
for k, v in res.items():
    if isinstance(v, dict) and "roc_auc" in v:
        res[k] = {m: round(x, 3) for m, x in v.items()}
json.dump(res, open("results.json", "w"), indent=2)
print(json.dumps(res, indent=2))
