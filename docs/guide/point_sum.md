# Integer point scores

For a numerical target, a `PointSum` regression root adds points from overlapping
Boolean rules:

```text
score(x) = bias + sum(coefficient[j] * rule[j](x))
```

The bias and coefficients are integers. For example, two true rules worth 2 and
3 points contribute 5 points together. Negative and zero coefficients are also
allowed. The output is the score itself, not a probability or class label.

```python
from pybrush import BrushScorer

model = BrushScorer(
    point_sum_terms=4,
    point_sum_max_abs=5,
    functions={"Geq": 1, "Equals": 1, "And": 1, "Or": 1, "Not": 1},
    random_state=42,
)
model.fit(X, y)  # y is a numerical score
print(model.best_estimator_.program.get_model())
scores = model.predict(X)
```

`BrushScorer` is a regressor: `predict` returns point totals, and the usual
scikit-learn `score` method reports R². The same root can also be selected with
`BrushRegressor(regression_root="point_sum")`.
See the [synthetic demo](brush_scorer_demo.ipynb) for a complete run.

Each term is a Boolean rule, made from Boolean features or comparisons and
logical operators from `functions`. Set `feature_types` when columns need
explicit Boolean, categorical, or numerical types. `point_sum_terms` sets the
number of rule slots (1–64); a zero coefficient makes a slot contribute no
points. `point_sum_max_abs` bounds the absolute value of fitted rule coefficients
(1–1000). The fitted integer intercept is limited to ±1,000,000 independently
of the coefficient bound.
The configured `max_depth` must be at least 2 and `max_size` at least the number
of terms plus one.

Brush evolves the rule trees and fits their points with discrete coordinate
descent on squared error, starting from the current coefficients and from zero.
This local search does not guarantee the globally best point assignment or
exact score recovery. The continuous weight optimizer does not change the points;
comparison thresholds and other numerical parameters inside rules retain their
usual fitting behavior. When evaluating calculator recovery, check exact score
agreement on held-out cases as well as numerical error.

The regression root is fixed during evolution. `lock_nodes(...,
keep_current_weights=True)` also fixes its points and bias while the root is
locked. A population loaded into `BrushScorer` must contain point-sum roots.
A future classifier could apply thresholds or calibration to a score;
the current classifier roots do not implement that conversion.
