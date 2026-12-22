#include "testsHeader.h"

#include "../../src/vary/search_space.h"
#include "../../src/program/program.h"

// #include "../../src/program/dispatch_table.h"
#include "../../src/data/io.h"
#include <fstream>
#include "../../src/engine.h"
#include "../../src/util/progress.h"
#include "../../src/selection/selection.h"
#include "../../src/selection/selection_operator.h"
#include "../../src/selection/nsga2.h"
#include "../../src/selection/lexicase.h"
#include "../../src/eval/evaluation.h"
#include "../../src/pop/archive.h"
#include "../../src/pop/population.h"
#include "../../src/simplification/constants.h"
#include "../../src/simplification/inexact.h"

// TODO: test predict from archive
// TODO: rename it to test_engine 
// TODO: test serialization of archive (get archive and save to json)
// TODO: test logger, verbose, print stats, etc.

TEST(Progress, FormatsElapsedAndRemainingDurations)
{
    EXPECT_EQ(Brush::Util::format_duration(0), "00:00:00");
    EXPECT_EQ(Brush::Util::format_duration(59.6), "00:01:00");
    EXPECT_EQ(Brush::Util::format_duration(3661), "01:01:01");
    EXPECT_EQ(Brush::Util::format_duration(360001), "100:00:01");
}

TEST(Progress, EstimatesFromRecentGenerationsAndStopLimits)
{
    Brush::Util::RecentGenerationTimes times;
    EXPECT_FALSE(times.remaining(3).has_value());
    ASSERT_TRUE(times.remaining(0).has_value());
    EXPECT_DOUBLE_EQ(*times.remaining(0), 0.0);

    times.record(1.0);
    times.record(3.0);
    EXPECT_DOUBLE_EQ(*times.remaining(3), 6.0);
    EXPECT_DOUBLE_EQ(*times.remaining(3, 3.0), 4.0);
    EXPECT_DOUBLE_EQ(*times.remaining(3, 0.0), 0.0);

    Brush::Util::RecentGenerationTimes window;
    for (int i = 1; i <= 11; ++i)
        window.record(i);
    EXPECT_DOUBLE_EQ(*window.remaining(2), 13.0); // average of 2 through 11
}

TEST(Engine, RejectsTooManyClassesBeforePopulationInitialization)
{
    for (bool too_many_in_data : {false, true}) {
        const int observed = too_many_in_data ? 6 : 5;
        ArrayXXf X(observed, 1);
        ArrayXf y(observed);
        for (int i = 0; i < observed; ++i) {
            X(i, 0) = static_cast<float>(i);
            y(i) = static_cast<float>(i);
        }
        Dataset data(X, y, {}, {}, {"ArrayF"}, true);
        Parameters params;
        params.classification = true;
        params.n_classes = too_many_in_data ? 3 : 6;
        SearchSpace search_space;
        Engine<PT::MulticlassClassifier> engine(params, search_space);
        try {
            engine.fit(data);
            FAIL() << "Expected unsupported class count to be rejected";
        } catch (const std::runtime_error& error) {
            EXPECT_NE(string(error.what()).find("at most 5 classes; received 6 classes"), string::npos);
        }
        EXPECT_TRUE(engine.pop.individuals.empty());
        EXPECT_FALSE(engine.get_is_fitted());
    }
}

TEST(Engine, EngineWorks)
{
    MatrixXf X(10,2);
    ArrayXf y(10);
    X << 0.85595296, 0.55417453, 0.8641915 , 0.99481109, 0.99123376,
         0.9742618 , 0.70894019, 0.94940306, 0.99748867, 0.54205151,

         0.5170537 , 0.8324005 , 0.50316305, 0.10173936, 0.13211973,
         0.2254195 , 0.70526861, 0.31406024, 0.07082619, 0.84034526;

    y << 3.55634251, 3.13854087, 3.55887523, 3.29462895, 3.33443517,
         3.4378868 , 3.41092345, 3.5087468 , 3.25110243, 3.11382179;

    Dataset data(X,y);
    SearchSpace ss(data);

    Parameters params;
    params.set_random_state(42);
    params.set_pop_size(100);
    params.set_max_gens(10);
    params.set_mig_prob(0.0);

     // TODO: archive tests
     
    // TODO: test termination criterion --- max stall, generations, time  

    params.set_verbosity(2); // TODO: verbosity tests

     // checking if validation size works
    params.set_validation_size(0.2);

    std::cout << "n jobs = 1" << std::endl;
    params.set_n_jobs(1);
    Brush::RegressorEngine est5(params, ss);
    est5.run(data); // this will not use validation size from parameters
    std::cout << "best individual using run(data)" << std::endl;
    std::cout << est5.best_ind.program.get_model() << std::endl;
   
    est5.fit(X, y); // this will use validation size from parameters
    std::cout << "best individual using fit(X, y)" << std::endl;
    std::cout << est5.best_ind.program.get_model() << std::endl;
    
    std::cout << "n jobs = 2" << std::endl;
    params.set_n_jobs(2);
    Brush::RegressorEngine est2(params, ss);
    est2.run(data);

    std::cout << "n jobs = -1" << std::endl;
    params.set_n_jobs(-1);
    Brush::RegressorEngine est3(params, ss);
    est3.run(data);

    std::cout << "n jobs = 0" << std::endl;
    params.set_n_jobs(0);
    Brush::RegressorEngine est4(params, ss);
    est4.run(data);

    std::cout << "testing migration" << std::endl;
    
    params.set_mig_prob(0.5);

    std::cout << "n jobs = 1" << std::endl;
    params.set_n_jobs(1);
    Brush::RegressorEngine est6(params, ss);
    est6.run(data);
    
    std::cout << "n jobs = 2" << std::endl;

    // start from clean log files: appending to a log written by an older
    // version (different columns) is an error. we start by cleaning up previous files
    const string logfile = "./tests/cpp/__logfile.csv";
    const vector<string> log_suffixes = {"", "_islands.csv", "_simplifications.csv",
                                         "_runs.jsonl", "_simplification_table"};
    for (const auto& suffix : log_suffixes)
        std::remove((logfile + suffix).c_str());

    params.set_logfile(logfile);
    params.set_n_jobs(2);
    Brush::RegressorEngine est7(params, ss);
    est7.run(data);
    params.set_logfile("");

    // one header plus one row per generation
    {
        std::ifstream in(logfile);
        ASSERT_TRUE(in.is_open());
        string line;
        std::getline(in, line);
        ASSERT_EQ(line.rfind("run_id,random_state,generation,", 0), 0);
        size_t rows = 0;
        while (std::getline(in, line))
            ++rows;
        ASSERT_EQ(rows, params.get_max_gens());
    }
    for (const auto& suffix : {"_islands.csv", "_simplifications.csv", "_runs.jsonl"})
        ASSERT_TRUE(std::ifstream(logfile + suffix).is_open()) << logfile + suffix;

    std::cout << "n jobs = -1" << std::endl;
    params.set_n_jobs(-1);
    Brush::RegressorEngine est8(params, ss);
    est8.run(data);

    std::cout << "n jobs = 0" << std::endl;
    params.set_n_jobs(0);
    Brush::RegressorEngine est9(params, ss);
    est9.run(data);

     // when popsize is not divisible by num_islands
    std::cout << "popsize not divisible by num_islands" << std::endl;
    params.set_pop_size(15);
    params.set_max_gens(10);
    params.set_num_islands(4); // fewer individuals in one island
    params.set_n_jobs(1);
    Brush::RegressorEngine est_not_div1(params, ss);
    est_not_div1.run(data);

    // TODO: use logger in the tests
    std::cout << "popsize not divisible by num_islands" << std::endl;
    params.set_pop_size(10);
    params.set_max_gens(10);
    params.set_num_islands(3); // extra individuals in one island
    params.set_n_jobs(1);
    Brush::RegressorEngine est_not_div2(params, ss);
    est_not_div2.run(data);

    // TODO: validation loss
}

TEST(Engine, FixedSeedProducesIdenticalRuns)
{
    MatrixXf X(12, 2);
    ArrayXf y(12);
    X << 0.0f, 1.0f, 1.0f, 0.0f, 2.0f, 1.0f, 3.0f, 0.0f,
         4.0f, 1.0f, 5.0f, 0.0f, 6.0f, 1.0f, 7.0f, 0.0f,
         8.0f, 1.0f, 9.0f, 0.0f, 10.0f, 1.0f, 11.0f, 0.0f;
    y << 1.0f, 2.0f, 2.5f, 3.5f, 4.0f, 5.0f, 5.5f, 6.5f,
         7.0f, 8.0f, 8.5f, 9.5f;

    Dataset data(X, y);
    SearchSpace first_space(data);
    SearchSpace second_space(data);
    Parameters params;
    params.set_random_state(42);
    params.set_pop_size(12);
    params.set_max_gens(4);
    params.set_num_islands(2);
    params.set_n_jobs(2);
    params.set_mig_prob(0.0f);
    params.set_verbosity(0);

    Brush::RegressorEngine first(params, first_space);
    first.run(data);
    Brush::RegressorEngine second(params, second_space);
    second.run(data);

    ASSERT_EQ(first.best_ind.program.get_model(), second.best_ind.program.get_model());
    ASSERT_EQ(first.best_ind.fitness.get_wvalues(), second.best_ind.fitness.get_wvalues());
    ASSERT_EQ(first.get_population_as_json(), second.get_population_as_json());
}

#include <vector>
#include <string>

class EngineTest : public ::testing::TestWithParam<std::string> {};

TEST_P(EngineTest, ClassificationEngineWorks)
{
    std::string bandit_type = GetParam();
    Dataset data = Data::read_csv("docs/examples/datasets/d_analcatdata_aids.csv", "target");
    
    SearchSpace ss(data);

    ASSERT_TRUE(data.classification);

    Parameters params;
    params.set_random_state(42);
    params.set_pop_size(10);

    // TODO: this set_class_weights is not working properly. check that
    // We MUST set these three parameters to run a classification problem
    params.set_n_classes(data.y);
    // params.set_class_weights(data.y);
    params.set_sample_weights(data.y);

    params.set_max_gens(1000);
    params.set_bandit(bandit_type);
    params.set_num_islands(1);
    params.set_mig_prob(0.0);

    params.set_verbosity(2);

    // Test with log loss score
    params.set_scorer("log");
    std::cout << "Bandit type: " << bandit_type << std::endl;
    std::cout << "Metric: log" << std::endl;
    Brush::ClassifierEngine est(params, ss);
    est.run(data);

    // Test with average precision score
    params.set_scorer("average_precision_score");
    std::cout << "Bandit type: " << bandit_type << std::endl;
    std::cout << "Metric: average_precision_score" << std::endl;
    Brush::ClassifierEngine est2(params, ss);
    est2.run(data);

    // Test with accuracy score
    params.set_scorer("accuracy");
    std::cout << "Bandit type: " << bandit_type << std::endl;
    std::cout << "Metric: accuracy" << std::endl;
    Brush::ClassifierEngine est3(params, ss);
    est3.run(data);

    // Test with f1 score
    params.set_scorer("balanced_accuracy");
    std::cout << "Bandit type: " << bandit_type << std::endl;
    std::cout << "Metric: balanced_accuracy" << std::endl;
    Brush::ClassifierEngine est4(params, ss);
    est4.run(data);

    // Test the scorers that are only used for selection (never for fitting weights)
    for (const auto& scorer : {"precision", "recall", "roc_auc"}) {
        params.set_scorer(scorer);
        std::cout << "Bandit type: " << bandit_type << std::endl;
        std::cout << "Metric: " << scorer << std::endl;
        Brush::ClassifierEngine est5(params, ss);
        est5.run(data);
    }

    std::cout << "Parameters probs:" << std::endl;
    std::cout << "cx: " << est.params.get_cx_prob() << std::endl;
    for (const auto& [name, prob] : est.params.get_mutation_probs())
        std::cout << name << ": " << prob << std::endl;

    std::cout << "Search Space:" << std::endl;
    est.ss.print();
}

INSTANTIATE_TEST_SUITE_P(
    BanditTypes,
    EngineTest,
    ::testing::Values(
        "dummy",
        "thompson",
        "dynamic_thompson"
    )
);

TEST(Engine, SavingLoadingFixedNodes)
{
    // runs a classification problem for 100 generations, save it to a file,
    // then load it, then run for 100 more generations, and checks if all
    // individuals in the population have the logistic node as its root.

    Dataset data = Data::read_csv("docs/examples/datasets/d_analcatdata_aids.csv", "target");

    SearchSpace ss(data);

    Parameters params;
    params.set_random_state(42);
    params.set_verbosity(2);
    params.set_scorer("log");
    params.set_cx_prob(0.0);
    params.set_save_population("./tests/cpp/__pop_clf.json");

    Brush::ClassifierEngine est(params, ss);
    est.run(data);

    cout << "Checking if all individuals in the population have the logistic node as its root after saving the population to a file" << endl;
    for (auto& ind : est.archive.individuals)
    {
        std::cout << "-----" << std::endl << ind.program.get_model() << 
                     ". last variation was: " << ind.variation << endl;

        Node cx_child_root = *(ind.program.Tree.begin());

        cout << "Root has a prob change of: " <<
            std::to_string(cx_child_root.get_prob_change()) << std::endl;

        ASSERT_TRUE(cx_child_root.node_type == NodeType::Logistic);
        ASSERT_TRUE(cx_child_root.get_prob_change()==0.0);
        ASSERT_TRUE(cx_child_root.node_is_fixed==true);
    }

    // TODO: why if I set cx_prob to 0.0 it does not work? (maybe because Im using the same params object for the two engines? do i need to remove save_pop file first?)
    
    Parameters params2;
    params2.set_random_state(42);
    params2.set_verbosity(2);
    params2.set_scorer("log");
    params2.set_load_population("./tests/cpp/__pop_clf.json");
    
    Brush::ClassifierEngine est2(params2, ss);
    est2.run(data);

    cout << "Checking if all individuals in the population have the logistic node as its root after loading a previously saved pop to resume execution" << endl;
    for (auto& ind : est2.archive.individuals)
    {
        std::cout << "-----" << std::endl << ind.program.get_model() << 
                     ". last variation was: " << ind.variation << endl;

        Node cx_child_root = *(ind.program.Tree.begin());

        cout << "Root has a prob change of: " <<
            std::to_string(cx_child_root.get_prob_change()) << std::endl;

        ASSERT_TRUE(cx_child_root.node_type == NodeType::Logistic);
        ASSERT_TRUE(cx_child_root.get_prob_change()==0.0);
        ASSERT_TRUE(cx_child_root.node_is_fixed==true);
    }
}


TEST(Engine, MaxStall)
{
    MatrixXf X(10,2);
    ArrayXf y(10);
    X << 0.85595296, 0.55417453, 0.8641915 , 0.99481109, 0.99123376,
         0.9742618 , 0.70894019, 0.94940306, 0.99748867, 0.54205151,

         0.5170537 , 0.8324005 , 0.50316305, 0.10173936, 0.13211973,
         0.2254195 , 0.70526861, 0.31406024, 0.07082619, 0.84034526;

    y << 3.55634251, 3.13854087, 3.55887523, 3.29462895, 3.33443517,
         3.4378868 , 3.41092345, 3.5087468 , 3.25110243, 3.11382179;

    Dataset data(X,y);
    SearchSpace ss(data);

    Parameters params;
    params.set_random_state(42);
    params.set_pop_size(100);
    params.set_max_gens(10000000);
    params.set_mig_prob(0.0);
    params.set_max_stall(10);
    params.set_verbosity(1); // change here for more information. Im keeping it short to avoid long logs

    cout << "Testing max stall termination criterion" << endl;
    cout << "using 10B generations. The test should not freeze." << endl;
    Brush::RegressorEngine est(params, ss);
    est.run(data);
}


// test working with population files
// create a population for 2 generations, save it, then load it again. Do
// it several times so we can test different initializations
TEST(Engine, engine_save_load_pop_works)
{
    // This dataset was causing RuntimeError: [json.exception.type_error.302] type must be number, but is null.
    // I decided to use it for testing then
    Dataset data = Data::read_csv("./docs/examples/datasets/d_analcatdata_aids.csv", "target");

    SearchSpace ss(data);

    std::unordered_map<string, float> f = {
        {"SplitBest", 1.0},
        {"Add", 1.0},
        {"Mul", 1.0},
        {"Sin", 1.0},
        {"Cos", 1.0},
        {"Exp", 1.0},
        {"Logabs", 1.0}
    };

    Parameters params_save;
    params_save.set_random_state(42);
    params_save.set_functions(f);
    params_save.set_pop_size(200);
    params_save.set_max_gens(10);
    params_save.set_scorer("log");
    params_save.set_verbosity(1);
    params_save.set_save_population("./tests/cpp/__pop_analcatdata_aids.json");

    Parameters params_load;
    params_load.set_random_state(42);
    params_load.set_functions(f);
    params_load.set_pop_size(200);
    params_load.set_max_gens(10);
    params_load.set_scorer("average_precision_score");
    params_load.set_verbosity(1);
    params_load.set_load_population("./tests/cpp/__pop_analcatdata_aids.json");

    for (int run = 0; run < 10; ++run) {
        Brush::ClassifierEngine est_save(params_save, ss);
        est_save.fit(data);
        
        Brush::ClassifierEngine est_load(params_load, ss);
        est_load.fit(data);
    }
}

// brute forcing errors with d_enc dataset. This is extremely slow, and I use
// it to test very rare events.
TEST(Engine, DEnc)
{
    // Dataset data = Data::read_csv("./docs/examples/datasets/d_enc.csv", "label");
    Dataset data = Data::read_csv("./docs/examples/datasets/d_example_patients.csv", "target");

    SearchSpace ss(data);

    std::vector<std::string> bandits = {"dummy", "thompson", "dynamic_thompson"};

    for (const auto& bandit : bandits) {
        std::cout << "Running bandit: " << bandit << std::endl;
        for (int run = 0; run < 2; ++run) {
            Parameters params;
            params.set_random_state(42);
            params.set_pop_size(100);
            params.set_max_gens(50);
            params.set_max_stall(100); // avoid early stopping
            params.set_max_depth(10);
            params.set_objectives({"scorer", "linear_complexity"});
            params.set_bandit(bandit);
            params.set_weights_init(false);
            
            // params.set_constants_simplification(false);
            // params.set_inexact_simplification(false);

            params.set_verbosity(1);

            Brush::RegressorEngine est(params, ss);
            est.fit(data);

            std::cout << "model: " << est.best_ind.program.get_model() << std::endl;
        }
    }
}
