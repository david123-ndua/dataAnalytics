
import argparse
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split, RepeatedStratifiedKFold, cross_validate
)
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

CSV_FILE = "hockey_teams.csv"
MODEL_FILE = "event_model.joblib"

FEATURES = ["GF", "GA", "Year"]

EVENTS = {
    "winning_season": (
        "team finishes with a winning record (Win Pct above 50%)",
        lambda pct: pct > 0.5,
    ),
    "strong_season": (
        "team finishes with a Win Pct of 60% or more",
        lambda pct: pct >= 0.6,
    ),
}


parser = argparse.ArgumentParser()
parser.add_argument("--event", default="winning_season", choices=EVENTS.keys())
parser.add_argument("--gf", type=float, help="goals for in the season")
parser.add_argument("--ga", type=float, help="goals against in the season")
parser.add_argument("--year", type=float, help="season year")
parser.add_argument("--csv", default=CSV_FILE)
parser.add_argument("--predict-only", action="store_true",
                    help="load the saved model instead of retraining")
args = parser.parse_args()


def predict_event(bundle, gf, ga, year):
    """Return (event_happens, probability) for one team-season."""
    row = pd.DataFrame([{"GF": gf, "GA": ga, "Year": year}])[bundle["features"]]
    prob = bundle["model"].predict_proba(row)[0, 1]
    return bool(prob >= 0.5), float(prob)


def show_prediction(bundle, gf, ga, year):
    happens, prob = predict_event(bundle, gf, ga, year)
    print("\n=== PREDICTION ===")
    print(f"Event: {bundle['description']}")
    print(f"Input: GF={gf:g}, GA={ga:g}, Year={year:g}")
    print(f"Prediction: {'YES' if happens else 'NO'} "
          f"(probability of the event = {prob:.1%})")
    print(f"Expected accuracy on new data: about {bundle['cv_accuracy']:.1%} "
          f"(cross-validated)")


if args.predict_only:
    bundle = joblib.load(MODEL_FILE)
    if None in (args.gf, args.ga, args.year):
        parser.error("--predict-only needs --gf, --ga and --year")
    show_prediction(bundle, args.gf, args.ga, args.year)
    raise SystemExit


df = pd.read_csv(args.csv)
df.columns = df.columns.str.strip()

for col in FEATURES + ["Win Pct"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=FEATURES + ["Win Pct"])

pct = df["Win Pct"]
if pct.max() > 1.5:          # handle 55.0 style instead of 0.55
    pct = pct / 100

description, rule = EVENTS[args.event]
y = rule(pct).astype(int)
X = df[FEATURES]

majority = max(y.mean(), 1 - y.mean())

print(f"EVENT: {description}")
print(f"Rows: {len(df)} | event happened in {y.sum()} ({y.mean():.1%}), "
      f"not in {(1 - y).sum()}")
print(f"Baseline accuracy (always guess the majority): {majority:.1%}")


models = {
    "Baseline (majority class)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    ),
    "Random Forest": RandomForestClassifier(
        200, min_samples_leaf=3, random_state=42, n_jobs=-1
    ),
}

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)

print("\n=== CROSS-VALIDATED RESULTS (5-fold x 5 repeats) ===")
print(f"{'Model':28s} {'Accuracy':>9s} {'± std':>7s} {'F1':>7s}")

results = {}
for name, model in models.items():
    scores = cross_validate(model, X, y, cv=cv, scoring=["accuracy", "f1"])
    acc, f1 = scores["test_accuracy"], scores["test_f1"]
    results[name] = acc.mean()
    print(f"{name:28s} {acc.mean():9.1%} {acc.std():7.3f} {f1.mean():7.3f}",
          flush=True)

best_name = max((k for k in results if "Baseline" not in k), key=results.get)
best_cv_acc = results[best_name]
print(f"\nBest model: {best_name} (accuracy {best_cv_acc:.1%} "
      f"vs {majority:.1%} baseline)")


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

model = models[best_name]
model.fit(X_train, y_train)
pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]

print(f"\n=== HOLD-OUT TEST ({len(X_test)} unseen rows) ===")
print(f"Accuracy : {accuracy_score(y_test, pred):.1%}")
print(f"Precision: {precision_score(y_test, pred):.3f}  "
      f"(when it says YES, how often it is right)")
print(f"Recall   : {recall_score(y_test, pred):.3f}  "
      f"(share of real events it catches)")
print(f"F1 score : {f1_score(y_test, pred):.3f}")
print(f"ROC AUC  : {roc_auc_score(y_test, prob):.3f}")

tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
print("\nConfusion matrix")
print(f"  Correct NO  : {tn}    Wrong YES (false alarm): {fp}")
print(f"  Wrong NO    : {fn}    Correct YES            : {tp}")


# ----------------------------------
# 6. TRAIN FINAL MODEL ON ALL DATA AND SAVE IT
# ----------------------------------

final_model = models[best_name].fit(X, y)

bundle = {
    "model": final_model,
    "features": FEATURES,
    "event": args.event,
    "description": description,
    "model_name": best_name,
    "cv_accuracy": best_cv_acc,
}
joblib.dump(bundle, MODEL_FILE)
print(f"\nModel saved to {MODEL_FILE}")


if None in (args.gf, args.ga, args.year):
    gf, ga, year = 250, 220, int(df["Year"].median())
    
else:
    gf, ga, year = args.gf, args.ga, args.year

show_prediction(bundle, gf, ga, year)
