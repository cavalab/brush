"""
Estimator interface for GP implementations.

This interface defines all the hyperparameters for Brush estimators and
provides documentation for the hyperparameters.
"""

import numpy as np
import pandas as pd
from scipy.special import expit
from pandas.api.types import is_float_dtype, is_bool_dtype, is_integer_dtype, is_string_dtype
from sklearn.utils.validation import check_is_fitted
from pybrush import Parameters, Dataset
from typing import Union, List, Dict
from collections.abc import Callable

class OrdinalClassifierMixin:
    def predict_ordinal_logits(self, X):
        """Return raw Ordimax threshold logits, one column per class except the last.

        Column i is the branch for continuing above ``classes_[i]``, conditional
        on reaching that branch. These uncalibrated logits retain information even
        when the corresponding probabilities round to zero or one.
        """
        check_is_fitted(self, ["parameters_", "best_estimator_", "classes_"])
        if self.parameters_.n_classes < 3 or self.parameters_.multiclf_root != "ordimax":
            raise ValueError("Ordinal logits require a fitted multiclass Ordimax model")
        data = self._make_data(X, feature_names=self.feature_names_,
                               feature_types=self.feature_types_)
        return np.asarray(self.best_estimator_.program.predict_ordinal_logits(data))

    def predict_cumulative_proba(self, X):
        """Return cumulative continuation probabilities above each ordered class.

        Column i is the product of the first i+1 conditional branch
        probabilities and corresponds to ``P(y > classes_[i])`` under the
        continuation model. These estimates are not automatically calibrated.
        """
        logits = np.clip(self.predict_ordinal_logits(X).astype(np.float64), -80, 80)
        return np.cumprod(expit(logits), axis=1)


class EstimatorInterface():
    """
    Interface class for all estimators in pybrush.

    Parameters
    ----------
    mode : str, default 'classification'
        The mode of the estimator. Used by subclasses
    pop_size : int, default 100
        Population size.
    max_gens : int, default 100
        Maximum iterations of the algorithm.
    optimizer_max_iterations : int, default 7
        Maximum iterations for each weight optimization. Set to 0 to skip
        weight optimization; split nodes are still fitted. Ordinal models
        apply the limit separately to each threshold branch.
    max_time: int, optional (default: -1)
        Maximum time terminational criterion in seconds. If -1, not used.
    max_stall: int, optional (default: 0)
        How many generations to continue after the validation loss has
        stalled. If 0, not used.
    verbosity : int, default 0
        Controls level of printouts. Set 0 to disable all printouts,
        1 for basic information, and 2 or more for detailed information.
        For the native Brush estimators, when batching is enabled, print the
        current epoch and batch, including the first batch used to fit the
        initial population. Detailed output includes elapsed time and an
        estimate based on the last ten generations, the generation limit, and
        any time limit. Early stopping can end a run sooner.
    max_depth : int, default 10
        Maximum depth of GP trees in the GP program. Use 0 for no limit.
    max_size : int, default 100
        Maximum number of nodes in a tree. Use 0 for no limit.
    num_islands : int, default 5
        Number of independent islands to use in evolutionary framework. 
        This also corresponds to the number of parallel threads in the c++
        engine.
    mig_prob : float, default 0.05
        Probability of occuring a migration between two random islands at the
        end of a generation, must be between 0 and 1.
    cx_prob : float, default 1/7
        Probability of applying the crossover variation when generating the offspring,
        must be between 0 and 1.
        Given that there are `n` mutations, and either crossover or mutation is 
        used to generate each individual in the offspring (but not both at the
        same time), we want to have by default an uniform probability between
        crossover and every possible mutation. By setting `cx_prob=1/(n+1)`, and
        `1/n` for each mutation, we can achieve an uniform distribution.
    mutation_probs : dict, default {"point":1/6, "insert":1/6, "delete":1/6, "subtree":1/6, "toggle_weight_on":1/6, "toggle_weight_off":1/6}
        A dictionary with keys naming the types of mutation and floating point 
        values specifying the fraction of total mutations to do with that method.
        The probability of having a mutation is `(1-cx_prob)` and, in case the mutation
        is applied, then each mutation option is sampled based on the probabilities
        defined in `mutation_probs`. The set of probabilities should add up to 1.0.
        A non-positive value will disable the mutation, even if the multi armed
        bandit strategy is turned on (the mutation will be hidden from the bandit 
        at initialization).
    functions: dict[str,float] or list[str], default {}
        A dictionary with keys naming the function set and values giving the probability
        of sampling them, or a list of functions which will be weighted uniformly.
        If empty, all available functions are included in the search space.
        ``And`` and ``Or`` combine two Boolean conditions per sample; ``All`` and
        ``Any`` combine two to 64 Boolean conditions per sample, and can grow
        or shrink through mutation. ``Geq`` fits unfixed literal thresholds
        using the training split criterion. These operators can be used in the
        condition of a ``SplitOn`` node.
    feature_types : list or dict, optional
        Explicit feature types (``ArrayF``, ``ArrayI``, or ``ArrayB``), either
        in column order or keyed by DataFrame column name. Unspecified columns
        are inferred: binary values become ``ArrayB``, integral columns with at
        most ten distinct values become ``ArrayI``, and other numeric columns
        become ``ArrayF``. Use ``ArrayI`` for encoded categories of any cardinality.
        Boolean features reject NaN and infinity; handle missing values before
        using them.
        DataFrame string and categorical columns are encoded consistently at
        prediction time. For ``SplitBest``, unseen categories follow the other
        branch. It searches all category partitions up to ten values; for larger
        sets it considers target-ordered partitions and individual categories.
    initialization : {"uniform", "max_size"}, default "uniform" 
        Distribution of sizes on the initial population. If `max_size`, then every
        expression is created with `max_size` nodes. If `uniform`, size will be
        uniformly distributed between 1 and `max_size`.
    objectives : list[str], default ["scorer", "linear_complexity"]
        list with one or more objectives to use. The first objective is the main.
        If `"scorer"` is used, then the metric in `scorer` will be used as objective.
        Possible values are "scorer", "size", "complexity", "linear_complexity",
        and "depth". The first objective will be used as criteria for Pareto
        sorting when creating the archive, and the recursive complexity will be
        used as secondary objective.
    scorer : str, default None
        The metric to use for the "scorer" objective. If None, it will be set to
        "mse" for regression, "log" for binary classification, and "multi_log"
        for multiclass classification.
        Available options are `["mse"]` for regression, and
        `["log", "accuracy", "balanced_accuracy", "average_precision_score",
        "precision", "recall", "roc_auc"]` for binary classification (with
        `"multi_log"` replacing `"log"` for multiclass classification). For
        multiclass problems, `"precision"` and `"recall"` are macro averages, and
        `"roc_auc"` and `"average_precision_score"` are macro one-vs-rest averages.
        The scorer drives selection, survival, and the archive, but it is not
        used to fit parameters: weights are always optimized with the log loss,
        and split thresholds with the gini impurity. You can change the scorer
        between calls to `partial_fit`.
    algorithm : {"nsga2island", "nsga2", "gaisland", "ga"}, default "nsga2"
        Which Evolutionary Algorithm framework to use to evolve the population.
        This is used only in DeapEstimators.
    weights_init : bool, default True
        Whether the search space should initialize the sampling weights of terminal nodes
        based on the correlation with the output y. If `False`, then all terminal nodes
        will have the same probability of 1.0. This parameter is ignored if the bandit
        strategy is used, and weights will be learned dynamically during the run.
    validation_size : float, default 0.2
        Percentage of samples to use as a hold-out partition. These samples are used
        to calculate statistics during evolution, but not used to train the models.
        The `best_estimator_` will be selected using this partition. If zero, then
        the same data used for training is used for validation.
    constants_simplification: boolean, optional (default: True)
        Whether if the program should check for constant sub-trees and replace
        them with a single terminal with constant value or not.
    inexact_simplification: boolean, optional (default: True)
        Whether if the program should use the inexact simplification proposed in:

        Guilherme Seidyo Imai Aldeia, Fabrício Olivetti de França, and William
        G. La Cava. 2024. Inexact Simplification of Symbolic Regression Expressions
        with Locality-sensitive Hashing. In Genetic and Evolutionary Computation
        Conference (GECCO '24), July 14-18, 2024, Melbourne, VIC, Australia. ACM,
        New York, NY, USA, 9 pages. https://doi.org/10.1145/3638529.3654147

        The inexact simplification algorithm works by mapping similar expressions
        to the same hash, and retrieving the simplest one when doing the
        simplification of an expression.
    start_from_decision_trees: boolean, optional (default: false)
        Whether the initial population should only contain decision trees
        (that is, trees using only SplitOn and SplitBest operators).
    batch_size : float, default 1.0
        Percentage of training data to sample every generation. If `1.0`, then
        all data is used. Regression batches are stratified by four
        equal-frequency target (`y`) quartiles: each batch receives as equal a
        share as its size allows from every nonempty quartile and consumes every training row
        without replacement before shuffling a new epoch. For classification,
        every batch contains at least one example of each class. If the requested
        batch would be smaller than the number of
        classes, it is enlarged to that number. Remaining slots follow the
        original training-set class prevalence. Every training row is used at
        least once per epoch; after a minority class has exhausted its unique
        rows, examples from that class are sampled again so it remains present
        while the other classes finish their pass. Validation rows are never
        batched. In the native engine, new or changed expressions are fitted on
        their first batch; surviving expressions are rescored on subsequent
        batches without reoptimizing their weights or split thresholds. The
        final batch of an epoch may be smaller than requested to
        avoid immediately repeating the last unseen row of another class. Very
        small values can improve execution time, but also lead to underfit.
    sel : str, default 'lexicase'
        The selection method to perform parent selection. When using lexicase,
        the selection is done as if it was a single-objective problem, based on 
        absolute error for regression, and log loss for classification.
    surv : str, default 'nsga2'
        The survival method for selecting the next generation from parents and offspring.
    save_population: str, optional (default "")
        string containing the path to save the final population. Ignored if
        not provided.
    load_population: str, optional (default "")
        string containing the path to load the initial population. Ignored
        if not provided.
    final_model_selection : str or function, optional (default "")
        specifies how the final model should be selected. If a function is 
        passed, then it will be applied over the population to select the
        final model. If a string is passed, then it should be one of the
        available options:
        * `""`: the model selected by the C++ engine is used. The C++ picks the
        model with best `scorer` objective value on the inner validation
        partition. If `validation_size` is set to zero, then the training 
        partition is used;
        * `"smallest_complexity"`: the non-dominated individual with the 
        smallest complexity, and more than one node in size (asserting it is
        a non-constant solution);
        * `"best_validation_ci"`: The less complex solution that is within
        the 95% confidence interval of the best solution's validation loss, with
        the confidence interval estimated with the inner validation partition of
        the data passed to `fit` or `partial_fit`;

        A `partial_fit` with `max_gens=0` retains the previously selected model
        and does not run final model selection. It still updates the population
        fitness and Pareto archive.

        If a custom function is passed, then it should hhave the signature
        `Callable[[List[Dict], List[Dict]], Dict]]`, which means that it takes
        as arguments two lists of dicts (the entire population and the 
        pareto front represented as a list of individuals serialized as
        dictionaries, respectively), and returns a single individual (one 
        individual from any of the lists).
    bandit : str, optional (default: "dynamic_thompson")
        The bandit strategy to use for the estimator. Options are `"dummy"` that
        does not change the probabilities; `"thompson"` that uses static Thompson
        sampling to update sampling probabilities for terminals in search space with
        a static implementation; and `"dynamic_thompson" that implements a Thompson 
        strategy that weights more recent rewards and applies exponential decay
        to older observed rewards.
    shuffle_split: boolean, optional (default False)
        whether if the engine should shuffle the data before splitting it
        into train and validation partitions. Ignored if `validation_size`
        is set to zero.
    class_weights : str or list[float], optional (default: "support")
        List of weights to assign to each class in classification problems. 
        The length of the list should match the number of classes. If empty, all
        classes are assumed to have equal weight. This can be useful to handle
        imbalanced datasets by assigning weights to underrepresented classes.
        The sample weights will be based on the class weights.
        For unbalanced learning, `"unbalanced"` will ignore class weights.
        By default, brush implements weight by support. 
        For user-defined values, a list with class weights for each class is
        expected.
        If `scorer` is `"balanced_accuracy"`, this setting is ignored
    multiclf_root : {"softmax", "ordimax"}, default "softmax"
        Multiclass output root. "ordimax" treats the sorted class labels as
        ordered, fitting one binary classifier for each threshold y > class.
        Class probabilities accumulate the preceding continuation probabilities.
        Binary classifiers use their usual root.
    regression_root : {"standard", "point_sum"}, default "standard"
        With "point_sum", regressors evolve Boolean rules under an integer
        additive score root. Coefficients and an integer intercept are fitted
        by discrete coordinate descent on squared error; this is a local search.
        The fitted intercept is limited to ±1,000,000.
    point_sum_terms : int, default 4
        Number of Boolean rule slots in a point-sum regression model (1 to 64).
        A zero coefficient allows a slot to contribute no points.
    point_sum_max_abs : int, default 5
        Maximum absolute value of fitted rule coefficients (1 to 1000).
    logfile: str, optional (default: "")
        If specified, writes CSV logs of the run. "" means don't log.
        Files are appended to (every call to `fit` has its own `run_id`):
        `<logfile>` (one row per generation, including the best expression),
        `<logfile>_islands.csv` (per-island statistics),
        `<logfile>_simplifications.csv` (every replacement made by the
        simplifiers), `<logfile>_runs.jsonl` (seed and parameters of each run)
        and, with `inexact_simplification`, `<logfile>_simplification_table`.
        See the "Logging the evolution" guide.
    random_state: int or None, default None
        If int, then the value is used to seed the c++ random generator; if None,
        then a seed will be generated using a non-deterministic generator. A
        fixed integer makes repeated runs reproducible for the same Brush build,
        data, and parameter configuration, including multi-island runs.
    """

    def __init__(self,
        mode: str = 'classification',
        pop_size: int = 100,
        max_gens: int = 100,
        max_time: int = -1,
        max_stall: int = 0,
        verbosity: int = 0,
        max_depth: int = 10,
        max_size: int = 100,
        num_islands: int = 5,
        n_jobs: int = 1,
        mig_prob: float = 0.05,
        cx_prob: float = 1/7,
        mutation_probs: Dict[str, float] = {"point":1/6, "insert":1/6, "delete":1/6, "subtree":1/6,
                          "toggle_weight_on":1/6, "toggle_weight_off":1/6},
        functions: Union[List[str], Dict[str, float]] = {},
        initialization: str = "uniform",
        objectives: List[str] = ["scorer", "linear_complexity"],
        scorer: str = None,
        algorithm: str = "nsga2",
        weights_init: bool = True,
        validation_size: float = 0.2,
        constants_simplification=True,
        inexact_simplification=True,
        start_from_decision_trees=False,
        batch_size: float = 1.0,
        sel: str = "lexicase",
        surv: str = "nsga2",
        final_model_selection: Union[str, Callable[[List[Dict], List[Dict]], Dict]] = "",
        save_population: str = "",
        load_population: str = "",
        bandit: str = 'dynamic_thompson',
        shuffle_split: bool = False,
        logfile: str = "",
        random_state: int = None,
        class_weights: Union[str, List[float]] = "support",
        feature_types: Union[List[str], Dict[str, str]] = None,
        multiclf_root: str = "softmax",
        optimizer_max_iterations: int = 7,
        regression_root: str = "standard",
        point_sum_terms: int = 4,
        point_sum_max_abs: int = 5,
    ) -> None:
        self.pop_size = pop_size
        self.max_gens = max_gens
        self.max_stall = max_stall
        self.max_time = max_time
        self.verbosity = verbosity
        self.algorithm = algorithm
        self.mode = mode
        self.max_depth = max_depth
        self.max_size = max_size
        self.num_islands = num_islands
        self.mig_prob = mig_prob
        self.n_jobs = n_jobs
        self.cx_prob = cx_prob
        self.bandit = bandit
        self.logfile = logfile
        self.final_model_selection = final_model_selection
        self.save_population = save_population
        self.load_population = load_population
        self.mutation_probs = mutation_probs
        self.functions = functions
        self.objectives = objectives
        self.constants_simplification=constants_simplification
        self.inexact_simplification=inexact_simplification
        self.start_from_decision_trees=start_from_decision_trees
        self.scorer = scorer
        self.shuffle_split = shuffle_split
        self.initialization = initialization
        self.random_state = random_state
        self.batch_size = batch_size
        self.sel = sel
        self.surv = surv
        self.weights_init = weights_init
        self.validation_size = validation_size
        self.class_weights = class_weights
        self.feature_types = feature_types
        self.multiclf_root = multiclf_root
        self.optimizer_max_iterations = optimizer_max_iterations
        self.regression_root = regression_root
        self.point_sum_terms = point_sum_terms
        self.point_sum_max_abs = point_sum_max_abs

    def _prepare_feature_types(self, X):
        self.feature_names_ = []
        self.feature_types_ = []
        self.category_levels_ = {}
        if isinstance(X, pd.DataFrame):
            self.feature_names_ = X.columns.to_list()
            for name, dtype in X.dtypes.items():
                if isinstance(dtype, pd.CategoricalDtype) or is_string_dtype(dtype):
                    if X[name].isna().any():
                        raise ValueError(f"Missing values are not supported in feature {name!r}")
                    self.category_levels_[name] = list(pd.Categorical(X[name]).categories)
                    self.feature_types_.append('ArrayI')
                elif is_bool_dtype(dtype) or is_integer_dtype(dtype) or is_float_dtype(dtype):
                    # Dataset applies the same value-based inference for both input forms.
                    self.feature_types_.append('')
                else:
                    raise ValueError(f"Unsupported data type for feature {name!r}")
        else:
            self.feature_names_ = [f"x_{i}" for i in range(X.shape[1])]

        feature_types = getattr(self, "feature_types", None)
        if feature_types is not None:
            if isinstance(feature_types, dict):
                unknown = set(feature_types) - set(self.feature_names_)
                if unknown:
                    raise ValueError(f"Unknown feature names in feature_types: {unknown}")
                defaults = self.feature_types_ or [''] * len(self.feature_names_)
                self.feature_types_ = [feature_types.get(name, default)
                                       for name, default in zip(self.feature_names_, defaults)]
            else:
                self.feature_types_ = list(feature_types)
                if len(self.feature_types_) != len(self.feature_names_):
                    raise ValueError("feature_types must contain one entry per feature")
            if any(t not in ('', 'ArrayF', 'ArrayI', 'ArrayB') for t in self.feature_types_):
                raise ValueError("feature_types entries must be ArrayF, ArrayI, or ArrayB")

    def _encode_categories(self, X):
        array_input = isinstance(X, np.ndarray)
        category_levels = getattr(self, "category_levels_", {})
        if array_input and category_levels:
            if X.ndim != 2 or X.shape[1] != len(self.feature_names_):
                raise ValueError("Input must have the same number of features as the training data")
            X = pd.DataFrame(X, columns=self.feature_names_)
        if not isinstance(X, pd.DataFrame):
            return X
        if X.columns.to_list() != getattr(self, "feature_names_", X.columns.to_list()):
            raise ValueError("Feature names and order must match the training data")
        encoded = X.copy()
        for name, levels in category_levels.items():
            if X[name].isna().any():
                raise ValueError(f"Missing values are not supported in feature {name!r}")
            # Reserve -1 for categories not observed during fit.
            encoded[name] = pd.Index(levels).get_indexer(X[name]).astype(np.int32)
        return encoded.to_numpy() if array_input else encoded

    def _wrap_parameters(self, y, **extra_kwargs):
        """
        Creates a `Parameters` class to send to c++ backend the settings for
        the algorithm to use.
        """
        
        if isinstance(self.functions, list):
            self.functions_ = {k:1.0 for k in self.functions}
        else:
            self.functions_ = self.functions

        params = Parameters()

        if (isinstance(self.optimizer_max_iterations, (bool, np.bool_))
                or not isinstance(self.optimizer_max_iterations, (int, np.integer))
                or self.optimizer_max_iterations < 0):

            raise ValueError("optimizer_max_iterations must be a non-negative integer")

        params.optimizer_max_iterations = int(self.optimizer_max_iterations)

        if self.multiclf_root not in ("softmax", "ordimax"):
            raise ValueError("multiclf_root must be 'softmax' or 'ordimax'")

        params.multiclf_root = self.multiclf_root

        if self.regression_root not in ("standard", "point_sum"):
            raise ValueError("regression_root must be 'standard' or 'point_sum'")
        if self.mode != "regression" and self.regression_root != "standard":
            raise ValueError("point_sum is currently available for regression only")
        for name, value, upper in (("point_sum_terms", self.point_sum_terms, 64),
                                   ("point_sum_max_abs", self.point_sum_max_abs, 1000)):
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, np.integer))
                    or not 1 <= value <= upper):
                raise ValueError(f"{name} must be an integer between 1 and {upper}")
        if self.regression_root == "point_sum":
            if self.max_depth < 2 or self.max_size < self.point_sum_terms + 1:
                raise ValueError("PointSum requires max_depth >= 2 and max_size >= point_sum_terms + 1")
        params.regression_root = self.regression_root
        params.point_sum_terms = int(self.point_sum_terms)
        params.point_sum_max_abs = int(self.point_sum_max_abs)

        # Setting up the classification or regression problem
        if self.mode == "classification":
            params.classification = True
            params.set_n_classes(y)

            if isinstance(self.class_weights, list):
                if len(self.class_weights) == params.n_classes:
                    params.set_class_weights(self.class_weights)
                    params.set_class_weights_type("user_defined")
                else:
                    raise ValueError(f"Invalid class weights {self.class_weights}. "
                            f"Expected {params.n_classes} values, got "
                            f"{len(self.class_weights)}.")
            elif self.class_weights in ['support']:
                params.set_class_weights_type(self.class_weights)
            elif self.class_weights != 'unbalanced':
                raise ValueError(f"Invalid class weights {self.class_weights}. "
                        "Valid objectives are: 'support', or a list ",
                        "with values for each class in your y")

            # Will set sample weights based on class weights
            params.set_sample_weights(y)

        for obj in self.objectives:
            if obj not in ['scorer', 'size', 'complexity', 'linear_complexity', 'depth']:
                raise ValueError(f"Invalid objective {obj}. "
                                 "Valid objectives are: 'scorer', 'size', "
                                 "'complexity', 'linear_complexity', and 'depth'.")
                          
        params.objectives = self.objectives
        params.n_jobs = self.n_jobs

        # logging
        params.verbosity = self.verbosity
        params.logfile = self.logfile
        params.save_population = self.save_population
        params.load_population = self.load_population

        # Simplification
        params.constants_simplification = self.constants_simplification
        params.inexact_simplification = self.inexact_simplification

        # Evolutionary loop
        params.pop_size = self.pop_size
        params.max_gens = self.max_gens
        params.num_islands = self.num_islands
        params.mig_prob = self.mig_prob
        params.max_depth = self.max_depth
        params.max_size = self.max_size
        params.cx_prob = self.cx_prob
        params.sel = self.sel
        params.surv = self.surv

        # Stop criteria 
        params.max_stall = self.max_stall
        params.max_time = self.max_time

        # Initial population
        params.start_from_decision_trees = self.start_from_decision_trees

        # Sampling probabilities
        params.weights_init = self.weights_init
        params.bandit = self.bandit
        params.mutation_probs = self.mutation_probs

        # Data management
        params.shuffle_split = self.shuffle_split
        params.functions = self.functions_
        params.validation_size = self.validation_size
        params.batch_size = self.batch_size
        params.feature_names = self.feature_names_
        params.feature_types = self.feature_types_
    
        # Scorer is the metric associated with "scorer" objective. To optimize
        # something else, set it in the objectives list.
        if self.scorer is None:
            scorer = "mse"
            if self.mode == "classification":
                scorer = "log" if params.n_classes == 2 else "multi_log"
            self.scorer = scorer
        else:
            if self.mode == "regression":
                assert self.scorer in ['mse'], \
                    "Invalid scorer for the regression mode"
            elif params.n_classes == 2:
                assert self.scorer in ['log', 'balanced_accuracy', 'accuracy',
                                       'average_precision_score', 'precision',
                                       'recall', 'roc_auc'], \
                    "Invalid scorer for binary classification"
            else:
                assert self.scorer in ['multi_log', 'balanced_accuracy', 'accuracy',
                                       'average_precision_score', 'precision',
                                       'recall', 'roc_auc'], \
                    "Invalid scorer for multiclass classification"
                
        params.scorer = self.scorer
       
        if self.random_state is not None:
            seed = 0
            if isinstance(self.random_state, np.random.Generator):
                seed = self.random_state.integers(1_000_000)
            elif isinstance(self.random_state, int):
                seed = self.random_state
            else:
                raise ValueError("random_state must be either a numpy random generator or an integer")

            params.random_state = seed

        for k, v in extra_kwargs.items():
            setattr(params, k, v)

        return params

    
    def _make_data(self, X, y=None,
                    feature_names=[], feature_types=[],
                    validation_size=0.0, shuffle_split=False, _encoded=False):
        """
        Prepare the data for training or prediction.

        Parameters:
        - X: array-like or pandas DataFrame, shape (n_samples, n_features)
            The input features.
        - y: array-like or pandas Series, shape (n_samples,), optional (default=None)
            The target variable.
        - feature_names: list, optional (default=[])
            The names of the features.
        - validation_size: float, optional (default=0.0)
            The proportion of the data to be used for validation.
        - shuffle_split: bool, optional (default=False)
            Whether to shuffle and split the data.

        Returns:
        - dataset: Dataset
            The prepared dataset object containing the input features, target variable,
            feature names, and validation size.
        """
                
        # This function should not split the data (since it may be used in `predict`).
        # Partitioning is done by `fit`. Feature names should be inferred
        # before calling `_make_data` (so predict can be made with np arrays or
        # pd dataframes).

        if not _encoded:
            X = self._encode_categories(X)
        if isinstance(y, pd.Series):
            y = y.values
        if isinstance(X, pd.DataFrame):
            X = X.values

        assert isinstance(X, np.ndarray)

        if y is None:
            return Dataset(X=X,
                    feature_names=feature_names,
                    feature_types=feature_types,
                    validation_size=validation_size,
                    shuffle_split=shuffle_split,
                    c=(self.mode=='classification') )

        return Dataset(X=X, y=y,
            feature_names=feature_names,
            feature_types=feature_types,
            validation_size=validation_size,
            shuffle_split=shuffle_split,
            c=(self.mode=='classification'))

    # Serializing only the stuff to make new predictions
    def __getstate__(self):
        state = self.__dict__.copy()

        # Serialization of data is not yet supported. TODO.
        del state["data_"]
        del state["train_"]
        del state["validation_"]
        del state["search_space_"]

        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # self.data_ = None
        # self.train_ = None
        # self.validation_ = None
        # self.search_space_ = None
