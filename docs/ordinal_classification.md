# Ordimax for ordinal classification

Set `multiclf_root="ordimax"` on `BrushClassifier` or `DeapClassifier` to
use ordered thresholds for problems with three to five classes. The default,
`"softmax"`, retains ordinary multiclass classification. Two-class problems
continue to use the binary classifier. Class labels are sorted as in
`classes_`; encode labels explicitly if their desired order differs from their
natural sorted order.

```python
from pybrush import BrushClassifier

model = BrushClassifier(multiclf_root="ordimax", random_state=42)
model.fit(X_train, y_train)
labels = model.predict(X_test)
class_probabilities = model.predict_proba(X_test)
print(model.classes_)  # column order in class_probabilities
```

## Structure and fitting

Ordimax is the fixed output node of an ordinal classifier. For three ordered
classes A < B < C, it contains two branches: one for continuing above A and
one for continuing above B. Each branch is a Brush expression that returns a
logit, which is converted to a continuation probability by a sigmoid.

For K classes, Ordimax has K-1 branches. Branch i fits the binary target
`y > classes_[i]`, using the original class's weight for each sample. Fitting
proceeds from lowest to highest: each branch fits its split thresholds and
binary log loss on the rows it receives. Only rows for which the fitted branch
predicts a higher class (sigmoid output greater than 0.5) pass to the next
branch. If no samples remain, later branches are left unchanged. Setting the
optimizer iteration limit to zero skips weight optimization but still fits
split thresholds on the routed rows.

Split thresholds are learned from those rows, not constrained across branches.
Even if branches use the same feature, noisy or overlapping classes, other
conditions, fixed thresholds, or insufficient routed data can produce equal
or non-monotone thresholds.

## Class probabilities

Each branch produces a logit and a sigmoid converts it to a conditional
continuation probability `q[i]`. Ordimax accumulates these probabilities:
`P(class 0) = 1 - q[0]`,
`P(class i) = q[0] * ... * q[i-1] * (1 - q[i])`, and
`P(class K-1) = q[0] * ... * q[K-2]`.
The class probabilities sum to one and `predict` selects their maximum.
This replaces the previous normalized Frank–Hall product scores, so predictions
from existing Ordimax models may change. Both sides of each sigmoid are computed
separately to retain small probabilities when a logit is strongly positive.

For example, if the continuation probabilities above A and B are 0.8 and 0.6,
the resulting class probabilities are:

| Class | Calculation | Probability |
| --- | --- | --- |
| A | 1 − 0.8 | 0.20 |
| B | 0.8 × (1 − 0.6) | 0.32 |
| C | 0.8 × 0.6 | 0.48 |

The predicted class is C, the class with the highest probability. The
cumulative probabilities above A and B are 0.80 and 0.48, respectively.

Use `predict_cumulative_proba(X)` for cumulative continuation probabilities
above each class and `predict_ordinal_logits(X)` for the raw branch logits.
The returned columns correspond to `classes_[:-1]`. These values are not
automatically calibrated: branch fitting uses rows routed by earlier hard
decisions, and large logits can still produce probabilities that round to
zero or one. Raw logits retain information useful for later calibration.

```python
class_probabilities = model.predict_proba(X)
cumulative_probabilities = model.predict_cumulative_proba(X)
threshold_logits = model.predict_ordinal_logits(X)
```

See the [Ordimax demo](guide/ordimax_demo.ipynb) for an example with a
per-class probability heatmap.

## Variation and simplification

Variation changes one branch at a time, and crossover exchanges subtrees only
within the corresponding class or threshold branch. Operator and variation
bandits remain shared across the full model and are rewarded from the complete
model's fitness; they do not maintain separate statistics for each threshold.
The inexact simplifier checks the full model's predictions and log probabilities.
The constant simplifier also checks these for ordinal models and preserves locked
subtrees. Split nodes within a threshold branch fit their thresholds to that
branch's binary target on its routed rows, with original class weights; simplification checks
subtree behavior on its sample and can therefore be conservative for nodes below
splits, where only some rows reach the node in the complete model.
