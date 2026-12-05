"""Re-create the Task 3 winner (tuned Random Forest) on the notebook's training split,
choose the operating threshold on validation, and export model + metadata for app.py."""
import json
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from credit_utils import (CATEGORICAL, FEATURES, MIN_PRECISION, NUMERIC, TARGET,
                          load_credit, make_pipeline, recall_at_precision,
                          threshold_for_precision)

RS = 42
OUT = Path(__file__).parent
df, n_dups = load_credit(OUT / "UCI_Credit_Card.csv")
X, y = df[FEATURES], df[TARGET]

# Same stratified 60 / 20 / 20 split as the notebook (Task 2a)
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=RS)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=RS)

# Best hyper-parameters from RandomizedSearchCV (Task 3b)
model = make_pipeline(RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=40,
                                             max_features=0.3, n_jobs=-1, random_state=RS))
model.fit(X_train, y_train)

thr = threshold_for_precision(y_val, model.predict_proba(X_val)[:, 1])   # chosen on validation only
p_test = model.predict_proba(X_test)[:, 1]                              # test set used once
pred = (p_test >= thr).astype(int)

test = {
    "recall_at_precision_40": recall_at_precision(y_test, p_test),
    "roc_auc": roc_auc_score(y_test, p_test),
    "pr_auc": average_precision_score(y_test, p_test),
    "recall": recall_score(y_test, pred),
    "precision": precision_score(y_test, pred),
    "f1": f1_score(y_test, pred),
    "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
}
meta = {
    "model_name": "Random Forest (tuned)",
    "threshold": float(round(thr, 4)),
    "min_precision": MIN_PRECISION,
    "features": FEATURES,
    "categorical": CATEGORICAL,
    "numeric": NUMERIC,
    "default_rate": float(round(y.mean(), 4)),
    "clients_after_cleaning": int(len(df)),
    "test": {k: (v if isinstance(v, list) else float(round(v, 4))) for k, v in test.items()},
}

joblib.dump(model, OUT / "credit_default_model.joblib", compress=3)
(OUT / "model_meta.json").write_text(json.dumps(meta, indent=2))
print(f"Saved model. Threshold = {thr:.3f}")
print({k: v for k, v in meta["test"].items() if k != "confusion_matrix"})