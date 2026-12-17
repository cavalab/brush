# Ordinal multiclass classification

Set `multiclf_root="ordimax"` on `BrushClassifier` or `DeapClassifier` to
use ordered thresholds for problems with three to five classes. The default,
`"softmax"`, retains ordinary multiclass classification. Two-class problems
continue to use the binary classifier. Class labels are sorted as in
`classes_`; encode labels explicitly if their desired order differs from their
natural sorted order.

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

Each branch produces a logit and a sigmoid converts it to a threshold score
q[i]. Following Frank and Hall's printed formula, the class scores are
`1 - q[0]`, `q[i-1] * (1 - q[i])` for intermediate classes, and `q[K-2]`.
Those scores do not in general sum to one, so Brush normalizes them row by row;
this preserves the paper's predicted class and makes `predict_proba` a valid
probability matrix. Weight optimization on routed samples produces conditional
threshold scores, which need not be monotone and differ from probabilities
fitted independently on the full sample. Prediction still evaluates all
branches and combines their scores using the formula above.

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
