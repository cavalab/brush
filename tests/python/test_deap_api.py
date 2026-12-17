#!/usr/bin/env python3
import pybrush
import pytest
import numpy as np
import pandas as pd
from pmlb import fetch_data
from sklearn.utils import resample
from sklearn.datasets import make_classification

import traceback
import logging

# TODO: prototyping_with_brush.ipynb or something like that
@pytest.fixture
def brush_args():
    return dict(
        max_gens=10, 
        pop_size=20, 
        max_size=50, 
        max_depth=6,
        cx_prob= 1/7,
        # validation_size=0.2,
        num_islands=1,
        mutation_probs = {"point":1/6, "insert":1/6, "delete":1/6, "subtree":1/6,
                            "toggle_weight_on":1/6, "toggle_weight_off":1/6},
    )
    
@pytest.fixture
def DEAP_classification_setup():
    df = pd.read_csv('docs/examples/datasets/d_analcatdata_aids.csv')
    X  = df.drop(columns='target')
    y  = df['target']

    return pybrush.deap_api.DeapClassifier, X, y

@pytest.fixture
def DEAP_multiclass_classification_setup():
    df = pd.read_csv('docs/examples/datasets/d_analcatdata_aids.csv')
    X  = df.drop(columns='target')
    y  = df['target']

    return pybrush.deap_api.DeapClassifier, X, y

@pytest.fixture
def DEAP_regression_setup():
    df = pd.read_csv('docs/examples/datasets/d_enc.csv')
    X  = df.drop(columns='label')
    y  = df['label']

    return pybrush.deap_api.DeapRegressor, X, y


@pytest.fixture
def BRUSH_classification_setup():
    df = pd.read_csv('docs/examples/datasets/d_analcatdata_aids.csv')
    X  = df.drop(columns='target')
    y  = df['target']

    return pybrush.BrushClassifier, X, y

@pytest.fixture
def BRUSH_multiclass_classification_setup():
    df = pd.read_csv('docs/examples/datasets/d_analcatdata_aids.csv')
    X  = df.drop(columns='target')
    y  = df['target']

    return pybrush.BrushClassifier, X, y

@pytest.fixture
def BRUSH_regression_setup():
    df = pd.read_csv('docs/examples/datasets/d_enc.csv')
    X  = df.drop(columns='label')
    y  = df['label']

    return pybrush.BrushRegressor, X, y


@pytest.mark.parametrize('setup,algorithm',
                         [('DEAP_classification_setup', 'nsga2island'),
                          ('DEAP_classification_setup', 'nsga2'      ),
                          ('DEAP_classification_setup', 'gaisland'   ),
                          ('DEAP_classification_setup', 'ga'         ),
                          ('DEAP_regression_setup',     'nsga2island'),
                          ('DEAP_regression_setup',     'nsga2'      ),
                          ('DEAP_regression_setup',     'gaisland'   ),
                          ('DEAP_regression_setup',     'ga'         ),

                          ('BRUSH_classification_setup', 'nsga2island'),
                          ('BRUSH_regression_setup',     'nsga2island')
                          ])
def test_fit(setup, algorithm, brush_args, request):
    """Testing common utilities related to fitting and generic brush estimator.
    """
    
    Estimator, X, y = request.getfixturevalue(setup)

    print(X.info())

    brush_args["algorithm"] = algorithm
    try:
        est = Estimator(**brush_args)
        est.fit(X, y)
        
        # assertion block ------------------------------------------------------
        data_types = est.data_.get_feature_types()
        train_types = est.train_.get_feature_types()
        val_types = est.validation_.get_feature_types()
        assert data_types == train_types == val_types, \
            (f"Feature types not replicated among datasets.\n"
             f"  data_: {data_types}\n"
             f"  train_: {train_types}\n"
             f"  validation_: {val_types}")
        
        data_names = est.data_.get_feature_names()
        train_names = est.train_.get_feature_names()
        val_names = est.validation_.get_feature_names()
        assert data_names == train_names == val_names, \
            (f"Feature names not replicated among datasets.\n"
             f"  data_: {data_names}\n"
             f"  train_: {train_names}\n"
             f"  validation_: {val_names}")
        # assertion block ------------------------------------------------------

        print('best model:', est.best_estimator_.program.get_model())
        
        print('score:',est.score(X,y))
        
    except Exception as e:
        pytest.fail(f"Unexpected Exception caught: {e}")
        logging.error(traceback.format_exc())


@pytest.mark.parametrize('setup',
                         [('DEAP_classification_setup'),
                          ('DEAP_multiclass_classification_setup'),
                          ('BRUSH_classification_setup'),
                          ('BRUSH_multiclass_classification_setup'),
                          ])
def test_predict_proba(setup, brush_args, request):

    Estimator, X, y = request.getfixturevalue(setup)

    est = Estimator(**brush_args)
    est.fit(X, y)

    y_prob = est.predict_proba(X)

    assert len(y_prob.shape) == 2, "predict_proba should be 2-dimensional"
    assert y_prob.shape[1] >= 2, \
        "every class should have its own column (even for binary clf)"


def test_deap_multiclass_probabilities_and_labels():
    X, y = make_classification(
        n_samples=36, n_features=4, n_informative=3, n_redundant=0,
        n_classes=3, n_clusters_per_class=1, random_state=42)
    labels = np.array(["red", "green", "blue"])[y]

    est = pybrush.deap_api.DeapClassifier(
        max_gens=2, pop_size=8, max_size=30, max_depth=4,
        num_islands=1, validation_size=0.0, random_state=42)
    est.fit(X, labels)

    probabilities = est.predict_proba(X)
    prediction = est.predict(X)
    assert probabilities.shape == (X.shape[0], 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert set(prediction).issubset(set(labels))
    assert np.array_equal(est.classes_, np.array(["blue", "green", "red"]))


def test_deap_five_class_probabilities():
    X = np.linspace(-1, 1, 120, dtype=np.float32).reshape(-1, 2)
    y = np.tile(np.arange(1, 6), 12)

    model = pybrush.deap_api.DeapClassifier(
        pop_size=6, max_gens=1, max_depth=3, max_size=20, num_islands=1,
        n_jobs=1, validation_size=0.2, random_state=42, functions={"Add": 1.0},
        class_weights="support", weights_init=False, constants_simplification=False,
        inexact_simplification=False,
    ).fit(X, y)

    probabilities = model.predict_proba(X)
    assert probabilities.shape == (len(X), 5)
    assert np.isfinite(probabilities).all()
    
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_array_equal(model.classes_, np.arange(1, 6))


def test_deap_fits_split_with_class_weights():
    X = np.arange(5, dtype=np.float32).reshape(-1, 1)
    y = np.array([0, 1, 0, 0, 1])
    model = pybrush.deap_api.DeapClassifier(
        pop_size=4, max_gens=1, max_depth=3, max_size=15,
        num_islands=1, n_jobs=1, validation_size=0, random_state=42,
        functions={"Add": 1.0}, feature_types=["ArrayF"],
        class_weights=[1.0, 9.0], weights_init=False,
        constants_simplification=False, inexact_simplification=False,
    ).fit(X, y)
    individual = pybrush.individual.ClassifierIndividual({"Tree": [
        {"node_type": "Logistic", "is_weighted": False},
        {"node_type": "SplitBest"},
        {"node_type": "Constant", "feature": "constF", "W": 1},
        {"node_type": "Constant", "feature": "constF", "W": -1},
    ], "is_fitted_": False})

    model.toolbox_.assign_fit(individual)
    assert "x_0>=1.00" in individual.program.get_model("tree")


# @pytest.mark.parametrize('setup,num_islands',
#                          [('DEAP_classification_setup',  1),
#                           ('DEAP_regression_setup',      1),
#                           ('BRUSH_classification_setup', 1),
#                           ('BRUSH_regression_setup',     1),
                          
#                           ('DEAP_classification_setup',  -1),
#                           ('DEAP_regression_setup',      -1),
#                           ('BRUSH_classification_setup', -1),
#                           ('BRUSH_regression_setup',     -1),
                          
#                           ('DEAP_classification_setup',  2),
#                           ('DEAP_regression_setup',      2),
#                           ('BRUSH_classification_setup', 2),
#                           ('BRUSH_regression_setup',     2)])
# def test_num_islands(setup, num_islands, brush_args, request):
#     Estimator, X, y = request.getfixturevalue(setup)

#     brush_args["algorithm"] = 'nsga2island'
#     brush_args["num_islands"] = num_islands
#     try:
#         est = Estimator(**brush_args)
#         est.fit(X, y)
        
#         print('score:', est.score(X,y))
        
#     except Exception as e:
#         pytest.fail(f"Unexpected Exception caught: {e}")
#         logging.error(traceback.format_exc())
            

# TODO: make this test for BRUSH_classification (it does not use toolbox)
@pytest.mark.parametrize('setup,fixed_node', [
                                            ('DEAP_classification_setup', 'Logistic'),
                                            # ('DEAP_multiclass_classification_setup', 'Softmax'),
                                            ])
def test_fixed_nodes(setup, fixed_node, brush_args, request):
    # Classification has a fixed root that should not change after mutation or crossover

    Estimator, X, y = request.getfixturevalue(setup)

    est = Estimator(**brush_args)
    est.fit(X, y) # Calling fit to make it create the setup toolbox and variation functions

    for i in range(10):
        # Initial population
        pop = est.toolbox_.population(n=100)
        pop_models = []
        for p in pop:
            pop_models.append(p.program.get_model())
            assert fixed_node in p.program.get_model(), \
                (f"An individual for {setup} was criated without {fixed_node} " +
                 f"node on root. Model was {p.program.get_model()}")

        # Clones
        clones = [est.toolbox_.Clone(p) for p in pop]
        for c in clones:
            assert fixed_node in c.program.get_model(), \
                (f"An individual for {setup} was cloned without {fixed_node} " +
                 f"node on root. Model was {c.program.get_model()}")

        # Mutation
        xmen = [est.toolbox_.mutate(c) for c in clones]
        xmen = [x for x in xmen if x is not None]
        assert len(xmen) > 0, "Mutation didn't worked for any individual"
        for x in xmen:
            assert fixed_node in x.program.get_model(), \
                (f"An individual for {setup} was mutated without {fixed_node} " +
                 f"node on root. Model was {x.program.get_model()}")
        
        # Crossover
        cxmen = []
        [cxmen.append(est.toolbox_.mate(c1, c2))
         for (c1, c2) in zip(clones[::2], clones[1::2])]
        cxmen = [x for x in cxmen if x is not None]
        assert len(cxmen) > 0, "Crossover didn't worked for any individual"
        for cx in cxmen:
            assert fixed_node in cx.program.get_model(), \
                (f"An individual for {setup} was crossovered without {fixed_node} " +
                 f"node on root. Model was {cx.program.get_model()}")
            
        # Originals still the same
        for p, p_original_model in zip(pop, pop_models):
            assert p.program.get_model() == p_original_model, \
                "Variation operator changed the original model."

