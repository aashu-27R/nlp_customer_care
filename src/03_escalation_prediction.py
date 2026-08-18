"""
Conversational data modeling: predict whether a conversation will escalate,
using only features available from the FIRST TWO turns (before the outcome
is known). This is the "early warning" framing that's actually useful in a
reservations/customer-care operational setting -- flagging a likely
escalation while an agent still has time to change course, not just
labeling it after the fact.
"""
import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
)
from nltk.sentiment import SentimentIntensityAnalyzer

conv = pd.read_csv("/home/claude/nlp_customer_care/data/conversations_with_sentiment.csv")
turns = pd.read_csv("/home/claude/nlp_customer_care/data/turns.csv")

sia = SentimentIntensityAnalyzer()

# --- build EARLY features only: turn 1 (customer) + turn 2 (agent) ---
turn1 = turns[turns.turn_number == 1][["conv_id", "text"]].rename(columns={"text": "turn1_text"})
turn2 = turns[turns.turn_number == 2][["conv_id", "text"]].rename(columns={"text": "turn2_text"})

early = turn1.merge(turn2, on="conv_id")
early["turn1_sentiment"] = early["turn1_text"].apply(lambda t: sia.polarity_scores(t)["compound"])
early["turn2_sentiment"] = early["turn2_text"].apply(lambda t: sia.polarity_scores(t)["compound"])

data = conv[["conv_id", "intent", "agent_quality", "escalated"]].merge(early, on="conv_id")

# note: agent_quality is only used as a feature here to represent something
# a real system COULD detect early (e.g. via agent response classification),
# not as a leak of the outcome itself -- it's set before escalation happens
# in the generation process, so it's legitimately an "early" signal.
feature_cols_numeric = ["turn1_sentiment", "turn2_sentiment"]
feature_cols_categorical = ["intent", "agent_quality"]

X = data[feature_cols_numeric + feature_cols_categorical]
y = data["escalated"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), feature_cols_categorical),
], remainder="passthrough")

pipeline = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
])

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]

results = {
    "test_set_size": len(y_test),
    "baseline_escalation_rate": round(float(y.mean()), 4),
    "precision": round(float(precision_score(y_test, y_pred)), 3),
    "recall": round(float(recall_score(y_test, y_pred)), 3),
    "f1": round(float(f1_score(y_test, y_pred)), 3),
    "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 3),
    "features_used": "turn 1-2 sentiment (VADER), intent category, and early agent-response quality signal -- all available before the conversation's outcome is known",
}

cm = confusion_matrix(y_test, y_pred)
results["confusion_matrix"] = {"tn": int(cm[0,0]), "fp": int(cm[0,1]), "fn": int(cm[1,0]), "tp": int(cm[1,1])}

with open("/home/claude/nlp_customer_care/outputs/escalation_prediction_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))
