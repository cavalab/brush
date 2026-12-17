#include "testsHeader.h"

// TODO: move these include statements to testHeader
#include "../../src/vary/search_space.h"
#include "../../src/program/program.h"
#include "../../src/program/dispatch_table.h"
#include "../../src/data/io.h"

TEST(Program, MakeRegressor)
{
        
    Dataset data = Data::read_csv("docs/examples/datasets/d_enc.csv","label");

    SearchSpace SS;
    SS.init(data);
    Parameters params;
    params.set_random_state(42);

    // Program<ArrayXf> DXtree;
    for (int d = 1; d < 10; ++d)
        for (int s = 1; s < 10; ++s)
        {
            params.max_size  = s;
            params.max_depth = d;

            RegressorProgram PRG = SS.make_regressor(0, 0, params);
            fmt::print(
                "=================================================\n"
                "Tree model for depth = {}, size= {}: {}\n",
                d, s, PRG.get_model("compact", true)
            );

            auto clone = PRG.copy();
            fmt::print(
                "Copy of the original model: {}\n"
                "=================================================\n",
                clone.get_model("compact", true)
            );

            ASSERT_TRUE( PRG.get_model("compact", true)==clone.get_model("compact", true) );

            fmt::print("Models have the same representation\n");

            // weights didnt changed
            vector<float> PRG_weights(PRG.Tree.size());
            std::transform(PRG.Tree.begin(), PRG.Tree.end(), PRG_weights.begin(),
                        [&](const auto& n){ return n.get_prob_change();});

            vector<float> clone_weights(clone.Tree.size());
            std::transform(clone.Tree.begin(), clone.Tree.end(), clone_weights.begin(),
                        [&](const auto& n){ return n.get_prob_change();});
                        
            ASSERT_TRUE( PRG_weights.size()==clone_weights.size() );
            fmt::print("Models have the same number of node weights\n");

            for (size_t i=0; i<PRG_weights.size(); ++i){
                fmt::print("Weight {}: original {}, clone {}\n", i, 
                           PRG_weights.at(i), clone_weights.at(i) );
                ASSERT_TRUE( PRG_weights.at(i) == clone_weights.at(i) );
            }
            fmt::print("Models have the same node weights probabilities\n");
        }
}

TEST(Program, DotLabelsOrderedTemporalOperands)
{
    const json definition = {{"Tree", {
        {{"node_type", "Add"}, {"is_weighted", false}},
        {{"node_type", "Terminal"}, {"feature", "left_feature"},
         {"is_weighted", true}, {"W", 2.0}},
        {{"node_type", "Terminal"}, {"feature", "right_feature"},
         {"is_weighted", false}}
    }}, {"is_fitted_", false}};

    for (auto type : {NodeType::Before, NodeType::After, NodeType::During,
                      NodeType::CustomBinaryOp}) {

        RegressorProgram program = definition;
        program.Tree.begin()->node_type = type;
        
        const auto dot = program.get_dot_model();

        EXPECT_NE(dot.find("-> \"left_feature\" [label=\"left (weight 2.00)\""), string::npos);
        EXPECT_NE(dot.find("-> \"right_feature\" [label=\"right\""), string::npos);
    }
}

TEST(Program, DotLabelsOrderedMatrixArguments)
{
    RepresenterProgram program;
    Node root(NodeType::Sin, Signature<ArrayXXf(ArrayXf, ArrayXf, ArrayXf)>{});
    root.set_is_weighted(false);

    auto top = program.Tree.insert(program.Tree.begin(), root);

    for (const auto& name : {"first", "second", "third"}) {
        Node child(NodeType::Terminal, Signature<ArrayXf()>{}, false, name);
        child.set_is_weighted(false);
        program.Tree.append_child(top, child);
    }

    const auto dot = program.get_dot_model();

    EXPECT_NE(dot.find("-> \"first\" [label=\"arg 1\""), string::npos);
    EXPECT_NE(dot.find("-> \"second\" [label=\"arg 2\""), string::npos);
    EXPECT_NE(dot.find("-> \"third\" [label=\"arg 3\""), string::npos);
}

TEST(Program, FitRegressor)
{
    Parameters params;
    params.set_random_state(42);

    Dataset data = Data::read_csv("docs/examples/datasets/d_enc.csv","label");

    SearchSpace SS;
    SS.init(data);

    dtable_fit.print();
    dtable_predict.print();

    // for (int t = 0; t < 10; ++t) {
        for (int d = 1; d < 10; ++d) { 
            for (int s = 1; s < 100; s+=10) {
                params.max_size  = s;
                params.max_depth = d;

                RegressorProgram PRG = SS.make_regressor(0, 0, params);
                fmt::print(
                    "=================================================\n"
                    "Tree model for depth = {}, size= {}\n"
                    "=================================================\n",
                    d, s
                );
                
                // Get model string before fitting
                auto model_before = PRG.get_model("compact", true);
                fmt::print("Before fit: {}\n", model_before);
                
                // Fit the program
                PRG.fit(data);
                
                // Get model string after fitting
                auto model_after = PRG.get_model("compact", true);
                fmt::print("After fit:  {}\n", model_after);
                
                // Get predictions and score after fitting
                auto y_pred = PRG.predict(data);
                float mse = ((data.y - y_pred).square()).mean();
                fmt::print("MSE after fit: {:.6f}\n", mse);
            }
        }
    // }
}

TEST(Program, PredictWithWeights)
{
    Parameters params;
    params.set_random_state(42);
        
    Dataset data = Data::read_csv("docs/examples/datasets/d_enc.csv","label");

    ASSERT_FALSE(data.classification);

    SearchSpace SS;
    SS.init(data);
    
    dtable_fit.print();
    dtable_predict.print();

    // for (int t = 0; t < 10; ++t) {
        for (int d = 1; d < 10; ++d) { 
            for (int s = 1; s < 10; s+=10) {
                params.max_size  = s;
                params.max_depth = d;

                RegressorProgram PRG = SS.make_regressor(0, 0, params);
                fmt::print(
                    "=================================================\n"
                    "Tree model for depth = {}, size= {}: {}\n"
                    "=================================================\n",
                    d, s, PRG.get_model("compact", true)
                );

                PRG.fit(data);
                auto y = PRG.predict(data);
                for (int i = 0; i < std::min(10, static_cast<int>(y.size())); ++i) {
                    fmt::print("Prediction {}: {}\n", i, y(i));
                }

                auto weights = PRG.get_weights();
                fmt::print("Weights size: {}\n", weights.size());

                auto yweights = PRG.predict_with_weights(data, weights);
                
                for (int i = 0; i < std::min(10, static_cast<int>(yweights.size())); ++i) {
                    fmt::print("Prediction {}: {}\n", i, yweights(i));
                }

                for (int i = 0; i < y.size(); ++i){
                    if (std::isnan(y(i)))
                        ASSERT_TRUE(std::isnan(y(i)));
                    else
                        ASSERT_FLOAT_EQ(y(i), yweights(i));
                }
            }
        }
    // }
}

TEST(Program, FitClassifier)
{
    Parameters params;
    params.set_random_state(42);
        
    Dataset data = Data::read_csv("docs/examples/datasets/d_analcatdata_aids.csv", "target");
    
    ASSERT_TRUE(data.classification);
    SearchSpace SS;

    SS.init(data);

    for (int d = 1; d < 10; ++d) { 
        for (int s = 1; s < 100; s+=10) {

            params.max_depth = d;
            params.max_size  = s;

            fmt::print( "Calling make_classifier...\n");
            auto PRG = SS.make_classifier(0, 0, params);

            fmt::print(
                "=================================================\n"
                "Tree model for depth = {}, size= {}\n"
                "=================================================\n",
                d, s
            );

            // Get model string before fitting
            auto model_before = PRG.get_model("compact", true);
            fmt::print("Before fit: {}\n", model_before);

            fmt::print( "Fitting the model...\n");
            PRG.fit(data);
            
            // Get model string after fitting
            auto model_after = PRG.get_model("compact", true);
            fmt::print("After fit:  {}\n", model_after);
            
            // Calculate accuracy after fitting
            auto y_pred = PRG.predict(data);
            int correct = 0;
            for (int i = 0; i < data.y.size(); ++i) {
                if (std::abs(y_pred(i) - data.y(i)) < 0.5) {
                    correct++;
                }
            }
            float accuracy = static_cast<float>(correct) / data.y.size();
            fmt::print("Accuracy after fit: {:.4f}\n", accuracy);
            
            fmt::print( "predict proba...\n");
            auto yproba = PRG.predict_proba(data);
        }
    }
}

TEST(Program, Serialization)
{
    Parameters params;
    params.set_random_state(42);

    // test mutation
    // TODO: set random seed
    MatrixXf X(10,2);
    ArrayXf y(10);
    X << 0.85595296, 0.55417453, 0.8641915 , 0.99481109, 0.99123376,
         0.9742618 , 0.70894019, 0.94940306, 0.99748867, 0.54205151,
         0.5170537 , 0.8324005 , 0.50316305, 0.10173936, 0.13211973,
         0.2254195 , 0.70526861, 0.31406024, 0.07082619, 0.84034526;
    y << 3.55634251, 3.13854087, 3.55887523, 3.29462895, 3.33443517,
             3.4378868 , 3.41092345, 3.5087468 , 3.25110243, 3.11382179;
    Dataset data(X,y);

    SearchSpace SS;
    SS.init(data);

    for (int d = 1; d < 10; ++d)
    {
        for (int s = 1; s < 10; ++s)
        {
            params.max_size  = s;
            params.max_depth = d;

            RegressorProgram PRG = SS.make_regressor(0, 0, params);
            fmt::print(
                "=================================================\n"
                "depth = {}, size= {}\n"
                "Initial Model: {}\n",
                d, s, 
                PRG.get_model("compact", true)
            );
            PRG.fit(data);
            ArrayXf y_pred = PRG.predict(data);
            json PRGjson = PRG;
            fmt::print( "json of initial model: {}\n", PRGjson.dump(2));

            // auto newPRG = PRGjson.get<RegressorProgram>();
            RegressorProgram newPRG = PRGjson;
            json newPRGjson = newPRG;

            fmt::print( "json of loaded model: {}\n", newPRGjson.dump(2));
            fmt::print("Initial Model: {}\n",PRG.get_model("compact", true));
            fmt::print("Loaded  Model: {}\n",newPRG.get_model("compact", true));
            
            ASSERT_TRUE(
                std::equal(PRG.Tree.begin(), PRG.Tree.end(), newPRG.Tree.begin())
            );
            newPRG.set_search_space(SS);
            newPRG.fit(data);
            ArrayXf new_y_pred = newPRG.predict(data);

        }
    }
}

TEST(Operators, ProgramSizeAndDepthPARAMS)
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

    Parameters params;
    params.set_random_state(42);

    SearchSpace SS;
    SS.init(data);

    // prod operator  --> arity 4: prod(T1, T2, T3, T4)
    // split best     --> has 6 symbols: if(terminal > value, T_case_true, T_case_false),
    //                    and size 6, but the `> value` corresponds to the weight of the node.
    int max_arity = 4;

    for (int d = 1; d < 6; ++d)
    {
        for (int s = 10; s < 20; ++s)
        {
            params.max_size  = s;
            params.max_depth = d;

            fmt::print("d={},s={}\n",d,s);
            fmt::print("make_regressor\n");
            RegressorProgram PRG = SS.make_regressor(0, 0, params);
            
            fmt::print(
                "depth = {}, size= {}\n"
                "Generated Model: {}\n"
                "Model depth    : {}\n"
                "Model size     : {}\n"
                "=================================================\n",
                d, s, 
                PRG.get_model("compact", true), PRG.depth(), PRG.size()
            );

            // Terminals are weighted by default, while operators not. Since we
            // include the weights in the calculation of the size of the program,
            // and PTC2 uses the tree size (not the program size), it is not 
            // expected that initial trees will strictly respect `max_size`.
            ASSERT_TRUE(PRG.size() > 0); // size is always positive
            
            // PTC2: maximum size is s+max(arity). Since in Brush terminals are
            // weighted by default, we set it to 3*max(arity)
            ASSERT_TRUE(PRG.size() <= s+max_arity*3); 

            ASSERT_TRUE(PRG.depth() <= d+1);
            ASSERT_TRUE(PRG.depth() > 0); // depth is always positive
        }
    }
}

TEST(Program, ComparisonAndBooleanOperators)
{
    Parameters params;
    params.set_random_state(42);
    
    // dataset with float and integer features
    MatrixXf X(10,6);
    X <<  2.5,  1.5,  0.5, 15, 12, 0,
          3.7, -2.3,  1.0, 11, 10, 0,
         -1.2,  4.1, -0.5, 17, 11, 0,
         -1.0,  2.5,  3.0, 12, 12, 1,
          4.0, -1.0,  0.0, 13, 11, 1,
          1.0,  1.0,  1.0, 15, 15, 0,
         -2.0,  0.5,  2.5, 11, 12, 1,
          3.5,  4.0, -3.0, 14, 14, 0,
          0.0,  0.0,  0.0, 10, 10, 1,
          2.0,  2.0,  2.0, 16, 13, 1;

    ArrayXf y(10); 
    y << 1, 0, 1, 1, 0, 1, 0, 1, 0, 1;
    
    Dataset dt(X, y);
    fmt::print("\n=== Dataset Info ===\n");
    dt.print();
    
    // search space with only comparison and boolean operators
    params.functions = {
        {"Equals",   1.0},  // ArrayXb(ArrayXi, ArrayXi)
        {"Geq",      1.0},  // ArrayXb(ArrayXf, ArrayXf)
        {"And",      1.0},  // ArrayXb(ArrayXb, ArrayXb)
        {"Or",       1.0},  // ArrayXb(ArrayXb, ArrayXb)
        {"Not",      1.0},  // ArrayXb(ArrayXb)
        {"SplitOn",  1.0}   
    };
    
    SearchSpace SS;
    SS.init(dt, params.functions);

    fmt::print("\n=== SS===\n");
    SS.print();
    
    params.max_depth = 10;
    params.max_size = 50;
    
    // Generate several programs to see these operators in action
    for (int trial = 0; trial < 100; ++trial) {
        RegressorProgram PRG = SS.make_regressor(0, 0, params);
        
        fmt::print("--- Trial {} ---\n", trial);
        
        // Show model before and after fit
        auto model_before = PRG.get_model("compact", true);
        fmt::print("Before fit: {}\n", model_before);
        
        PRG.fit(dt);
        
        auto model_after = PRG.get_model("compact", true);
        fmt::print("After fit:  {}\n", model_after);
        
        ASSERT_GT(PRG.depth(), 0);
        ASSERT_GT(PRG.size(), 0);
    }
}
