import pickle

import numpy as np
import pytest

from pybrush import (BrushClassifier, BrushRegressor, Dataset, Parameters,
                     SearchSpace, individual)

from pybrush._brush import program
from pybrush._brush import read_csv


def weighted_regressor():
    return program.Regressor({
        "Tree": [{"node_type": "Terminal", "feature": "x_0",
                  "is_weighted": True, "W": 1.0}],
        "is_fitted_": False,
    })


def regression_data():
    x = np.linspace(0.5, 2, 30, dtype=np.float32).reshape(-1, 1)

    return x, 4 * x[:, 0], Dataset(x, 4 * x[:, 0], feature_types=["ArrayF"])


def test_default_and_legacy_parameter_serialization():

    # Default values
    assert BrushRegressor().optimizer_max_iterations == 7
    assert BrushClassifier().optimizer_max_iterations == 7

    params = Parameters()
    assert params.optimizer_max_iterations == 7

    # State is saved
    params.optimizer_max_iterations = 23
    assert pickle.loads(pickle.dumps(params)).optimizer_max_iterations == 23

    # Can update 
    old_state = params.__getstate__()
    old_state.pop("optimizer_max_iterations")

    restored = Parameters.__new__(Parameters)
    restored.__setstate__(old_state)

    assert restored.optimizer_max_iterations == 7


def test_default_limit_matches_seven_on_nonlinear_fit():

    data = read_csv("docs/examples/datasets/d_sin_0_25x1.csv", "target")

    state = {"Tree": [{"node_type": "Sin", "is_weighted": False},
                      {"node_type": "Terminal", "feature": "x1", "is_weighted": True}],
             "is_fitted_": False}

    default = program.Regressor(state).fit(data)
    seven = program.Regressor(state).fit(data, optimizer_max_iterations=7)
    ten = program.Regressor(state).fit(data, optimizer_max_iterations=10)

    # Default matches 7 iterations
    np.testing.assert_allclose(default.get_weights(), seven.get_weights())

    # Optimizing more will give better models
    assert np.mean((ten.predict(data) - data.y) ** 2) < np.mean((seven.predict(data) - data.y) ** 2)


def test_program_and_individual_fit_obey_iteration_limit():
    x, y, data = regression_data()

    unchanged = weighted_regressor().fit(data, optimizer_max_iterations=0)
    np.testing.assert_allclose(unchanged.get_weights(), [1])

    limited = weighted_regressor().fit(data, optimizer_max_iterations=1)
    fitted = weighted_regressor().fit(data, optimizer_max_iterations=15)

    np.testing.assert_allclose(fitted.get_weights(), [4], atol=1e-3)

    assert np.mean((limited.predict(data) - y) ** 2) > np.mean((fitted.predict(data) - y) ** 2)

    arrays = weighted_regressor().fit(x, y, optimizer_max_iterations=0)
    np.testing.assert_allclose(arrays.get_weights(), [1])

    ind = individual.RegressorIndividual(weighted_regressor())

    ind.fit(data, optimizer_max_iterations=0)
    np.testing.assert_allclose(ind.program.get_weights(), [1])

    ind.fit(data, optimizer_max_iterations=15)
    np.testing.assert_allclose(ind.program.get_weights(), [4], atol=1e-3)


def test_ordinal_branch_optimizers_obey_iteration_limit():

    y = np.repeat([0, 1, 2], [12, 12, 6]).astype(np.float32)
    x = np.linspace(0, 1, len(y), dtype=np.float32).reshape(-1, 1)
    data = Dataset(x, y, feature_types=["ArrayF"], c=True)

    params = Parameters()
    params.classification = True
    params.set_n_classes(y)
    params.multiclf_root = "ordimax"

    search = SearchSpace(data, {"Add": 1.0}, False)

    root = search.make_multiclass_classifier(3, 20, params).__getstate__()["Tree"][0]

    leaf = {"node_type": "Constant", "feature": "constF", "W": 0.0}
    state = {"Tree": [root, leaf, leaf], "is_fitted_": False}

    unchanged = program.MultiClassifier(state).fit(data, optimizer_max_iterations=0)

    np.testing.assert_allclose(unchanged.get_weights(), [0, 0])
    fitted = program.MultiClassifier(state).fit(data, optimizer_max_iterations=15)

    q = 1 / (1 + np.exp(-fitted.get_weights()))

    np.testing.assert_allclose(q, [0.6, 0.2], atol=0.02)


def test_zero_iterations_still_fits_splits():
    x = np.linspace(0, 1, 30, dtype=np.float32).reshape(-1, 1)
    y = (x[:, 0] > 0.5).astype(np.float32)
    
    data = Dataset(x, y, feature_types=["ArrayF"])

    params = Parameters()
    params.start_from_decision_trees = True
    
    search = SearchSpace(data, {"SplitBest": 1.0}, False)
    
    root = search.make_regressor(4, 30, params).__getstate__()["Tree"][0]
    
    assert root["node_type"] == "SplitBest"
    
    leaf = {"node_type": "Constant", "feature": "constF", "W": 1.0}
    
    model = program.Regressor({"Tree": [root, leaf, leaf], "is_fitted_": False})
    model.fit(data, optimizer_max_iterations=0)
    
    assert model.__getstate__()["Tree"][0]["W"] == pytest.approx(x[15, 0])
    
    np.testing.assert_allclose(model.get_weights(), [1, 1])


@pytest.mark.parametrize("simplify", [False, True])
def test_partial_fit_uses_updated_optimizer_limit(simplify):
    x, y, _ = regression_data()

    model = BrushRegressor(
        pop_size=2, num_islands=1, n_jobs=1, max_gens=0, validation_size=0,
        optimizer_max_iterations=0, functions={"Add": 1.0}, weights_init=False,
        constants_simplification=simplify, inexact_simplification=False,
        random_state=42,
    ).fit(x, y)

    members = [individual.RegressorIndividual(weighted_regressor()) for _ in range(2)]

    for member in members:
        member.objectives = model.engine_.params.objectives

    model.engine_.set_population(members)
    model.best_estimator_ = members[0]
    model.partial_fit(x, y)

    for member in model.population_:
        np.testing.assert_allclose(member.program.get_weights(), [1])

    model.optimizer_max_iterations = 15
    model.partial_fit(x, y)

    assert model.engine_.params.optimizer_max_iterations == 15

    for member in model.population_:
        np.testing.assert_allclose(member.program.get_weights(), [4], atol=1e-3)


def test_deap_uses_the_configured_limit():
    from pybrush.deap_api import DeapRegressor

    x, y, _ = regression_data()

    model = DeapRegressor(
        pop_size=6, max_gens=1, num_islands=1, n_jobs=1, max_depth=3,
        max_size=20, validation_size=0, weights_init=False, random_state=5,
        functions={"Add": 1.0}, inexact_simplification=False,
        optimizer_max_iterations=0,
    ).fit(x, y)

    ind = individual.RegressorIndividual(weighted_regressor())
    model.toolbox_.assign_fit(ind)
    np.testing.assert_allclose(ind.program.get_weights(), [1])

    model.parameters_.optimizer_max_iterations = 15
    ind = individual.RegressorIndividual(weighted_regressor())
    model.toolbox_.assign_fit(ind)

    np.testing.assert_allclose(ind.program.get_weights(), [4], atol=1e-3)


@pytest.mark.parametrize("value", [-1, 1.5, True, "7"])
def test_invalid_iteration_limit_is_rejected(value):
    x, y, _ = regression_data()
    with pytest.raises(ValueError, match="optimizer_max_iterations"):
        BrushRegressor(optimizer_max_iterations=value).fit(x, y)
