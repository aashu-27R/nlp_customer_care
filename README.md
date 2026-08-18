# Customer Care NLP — Intent Classification, Sentiment Analysis & Escalation Prediction

A synthetic but methodologically real NLP project on airline-reservations-style chat
transcripts, covering the three techniques named directly in this role's JD: intent
classification, sentiment analysis, and conversational data modeling.

**Stack:** Python, scikit-learn (TF-IDF, Linear SVM, Logistic Regression), NLTK/VADER

## Why this project

Built specifically because the target role (Delta Reservations, Data Science intern)
names "call transcripts, chat logs" and "sentiment analysis, intent classification,
and conversational data modeling" as the actual work. Rather than a generic NLP demo,
this uses the same data shape and business framing: multi-turn customer-service
conversations, an operational escalation outcome, and an early-warning framing that
would matter to a real reservations/customer-care team.

## Data

686 synthetic multi-turn chat transcripts across 8 airline-reservation intents
(flight change, cancellation/refund, flight status, baggage, loyalty program,
new booking, delay complaint, general inquiry), each with a scripted agent-response
quality (good/neutral/bad) and a resulting escalation outcome. Deliberately includes:
- Lexical overlap between similar intents (e.g., cancellation vs. delay complaints)
- ~6% cross-intent ambiguous conversations
- 7% injected label noise, simulating the annotation disagreement real human-labeled
  transcript data always has

This last point matters: an early version of this project hit 100% classification
accuracy, which was a sign the synthetic data was unrealistically clean, not a good
result. Adding realistic noise brought it down to a number that reflects an actual
NLP classification task.

## Components

### 1. Intent classification
TF-IDF (unigrams + bigrams) + Linear SVM, 8-class classification on conversation
opener text. **91.9% accuracy, 92.0% macro-F1** on a held-out test set (with 7%
label noise present in both train and test).

### 2. Sentiment analysis
VADER (established lexicon-based sentiment tool) applied per turn to build each
conversation's sentiment trajectory (opening to closing). Validated against the
scripted ground truth: escalated conversations show an average sentiment delta of
**-0.44**, resolved conversations **+0.26** -- confirming the sentiment signal tracks
real conversation outcomes rather than being noise.

### 3. Escalation prediction (conversational data modeling)
Logistic regression predicting escalation using ONLY features available from the
first two turns (customer opener sentiment, agent response sentiment, intent,
early agent-response-quality signal) -- before the conversation's actual outcome is
known. This is the operationally useful framing: flagging likely escalations while
an agent still has time to change course, not labeling them after the fact.

**Results:** 0.76 ROC-AUC, 66.7% recall, 40% precision (vs. a 22.7% baseline
escalation rate). Honest limitation: precision is modest -- early-turn signal alone
gives real lift over random guessing, not a highly precise prediction. In a real
deployment this would be one input feeding an agent-assist tool, not an automated
trigger.

## Files

```
data/
  conversations.csv                 686 conversations, intent + escalation labels
  turns.csv                         3,350 individual turns
  conversations_with_sentiment.csv  + VADER sentiment trajectory features
src/
  01_generate_conversations.py
  02_intent_and_sentiment_analysis.py
  03_escalation_prediction.py
outputs/
  intent_classification_results.json
  intent_confusion_matrix.csv
  sentiment_validation.json
  escalation_prediction_results.json
  dashboard.html
```

## Honest limitations

- Data is synthetic and template-based; real transcripts have far more lexical and
  structural variety than 8 templates per intent can capture, even with noise added
- VADER is a general-purpose lexicon tool, not fine-tuned on airline customer-service
  language specifically -- a production system would likely benefit from a
  domain-adapted or fine-tuned sentiment model
- Escalation prediction precision (40%) means roughly 6 in 10 flagged conversations
  don't actually escalate -- usable as a soft signal, not a hard trigger
