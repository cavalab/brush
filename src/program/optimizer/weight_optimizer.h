/* Brush
copyright 2020 William La Cava
license: GNU/GPL v3

Code below heavily inspired by heal-research/operon, Copyright 2019-2022 Heal Research
*/
#ifndef WEIGHT_OPTIMIZER_H
#define WEIGHT_OPTIMIZER_H

#include <ceres/dynamic_autodiff_cost_function.h>
#include <ceres/dynamic_numeric_diff_cost_function.h>
#include <ceres/loss_function.h>
#include <ceres/solver.h>
#include <ceres/tiny_solver.h>

#include "tiny_cost_function.h"

namespace Brush
{

struct OptimizerSummary {
    double InitialCost;
    double FinalCost;
    int Iterations;
    int FunctionEvaluations;
    int JacobianEvaluations;
    bool Success;
};

// TinySolver minimizes squared residuals; their squares are the weighted
// binary log losses. weight_labels retains the original class for an ordinal
// threshold whose target has been converted to zero or one.
template<typename T>
void BinaryLogLossResiduals(const Array<T, Dynamic, 1>& probabilities,
                            const ArrayXf& targets, const ArrayXf& weight_labels,
                            const vector<float>& class_weights, T* residuals)
{
    constexpr float eps = 1e-6f;
    for (Eigen::Index i = 0; i < probabilities.size(); ++i)
    {
        const float weight = class_weights.empty() ? 1.0f
            : class_weights.at(static_cast<int>(weight_labels(i)));
        // sqrt(0) has an undefined derivative for Jet values.
        if (weight == 0.0f) {
            residuals[i] = T(0);
            continue;
        }
        const T p = std::min(T(1.0f - eps), std::max(T(eps), probabilities(i)));
        const T target = T(targets(i));
        const T loss = -(target * log(p) + (T(1) - target) * log(T(1) - p));
        residuals[i] = sqrt(T(weight) * loss);
    }
}

template<typename PT>
struct ResidualEvaluator {
    typedef float Scalar; 
    ResidualEvaluator(PT& program, Dataset const& dataset,
                      const vector<float>& class_weights = {})
        : program_(program)
        , dataset_(dataset)
        , numParameters_(program.get_n_weights())
        , y_true_(dataset.y)
        , class_weights_(class_weights)
    {}

    template<typename T>
    auto operator()(Eigen::DenseBase<T>& parameters, Eigen::DenseBase<T>& residuals) const noexcept -> void
    {
        return (*this)(parameters.data(), residuals.data());
    }

    template <typename T>
    auto operator()(T const* parameters, T* residuals) const -> bool
    {
        const T ** new_weights = &parameters; 
        auto residualMap = Eigen::Map<Array<T, Dynamic, 1>>(
            residuals, GetDataset().get_n_samples());

        if constexpr (PT::program_type == ProgramType::MulticlassClassifier)
        {
            using MatrixType = Array<T, Dynamic, Dynamic>;
            auto probabilities = GetProgram().template predict_with_weights<MatrixType>(
                GetDataset(), new_weights);
            for (int i = 0; i < GetDataset().get_n_samples(); ++i)
            {
                const int label = static_cast<int>(GetTarget()(i));
                const T probability = probabilities(i, label);
                const float weight = class_weights_.empty() ? 1.0f
                    : class_weights_.at(label);
                // TinySolver minimizes squared residuals, so sqrt(loss)
                // makes its objective the weighted multinomial log loss.
                residualMap(i) = sqrt(T(weight) * -log(probability));
            }
        }
        else
        {
            using ArrayType = Array<T, Dynamic, 1>;
            ArrayType y_pred = GetProgram().template predict_with_weights<ArrayType>(
                GetDataset(), new_weights);

            if (GetDataset().classification)
            {
                const auto& weight_labels = GetDataset().weight_labels.size()
                    ? GetDataset().weight_labels : GetTarget();
                BinaryLogLossResiduals(y_pred, GetTarget(), weight_labels,
                                       class_weights_, residuals);
            }
            else
            {
                residualMap = y_pred - GetTarget();
            }
        }

        return true;
    }

    [[nodiscard]] auto NumParameters() const -> size_t { return numParameters_; }
    [[nodiscard]] auto NumResiduals() const -> size_t { return y_true_.get().size(); }
    inline PT& GetProgram() const { return program_.get(); };
    inline const Dataset& GetDataset() const { return dataset_.get(); };
    inline const ArrayXf& GetTarget() const { return y_true_.get(); };

private:
    std::reference_wrapper<PT> program_;
    std::reference_wrapper<Dataset const> dataset_;
    std::reference_wrapper<ArrayXf const> y_true_;
    vector<float> class_weights_;
    size_t numParameters_; // cache the number of parameters in the tree
};

// Each ordinal branch is a binary problem on the rows routed to it. Its
// optimization changes only that branch's weights.
struct OrdinalResidualEvaluator {
    typedef float Scalar;
    TreeNode* branch;
    const Dataset& dataset;
    const ArrayXf& targets;
    const vector<float>& class_weights;
    size_t num_parameters;

    template<typename T>
    bool operator()(const T* parameters, T* residuals) const
    {
        const T* cursor = parameters;
        Array<T, Dynamic, 1> logits = branch->template predict<Array<T, Dynamic, 1>>(dataset, &cursor);
        const Array<T, Dynamic, 1> probabilities =
            (T(1) / (T(1) + (-logits.max(T(-80)).min(T(80))).exp())).eval();
        BinaryLogLossResiduals(probabilities, targets, dataset.y, class_weights, residuals);
        return true;
    }
    size_t NumParameters() const { return num_parameters; }
    size_t NumResiduals() const { return dataset.get_n_samples(); }
};

// TODO: see this struct and try to understand how to make non-templated classes
struct WeightOptimizer
{
    // Fitting an ordinal model must interleave node fitting, weight fitting,
    // and routing: later split thresholds depend on the earlier decisions.
    void update_ordinal(TreeNode* root, const Dataset& dataset,
                        const vector<float>& class_weights,
                        int optimizer_max_iterations, bool fit_nodes)
    {
        const size_t branch_count = root->data.arg_types.size();
        auto* child = root->first_child;
        for (size_t i = 0; i < branch_count; ++i) {
            if (!child)
                HANDLE_ERROR_THROW("Ordimax is missing a threshold branch");
            child = child->next_sibling;
        }
        std::optional<Dataset> routed_dataset;
        const Dataset* current_dataset = &dataset;
        size_t threshold = 0;
        for (auto* branch = root->first_child;
             threshold < branch_count; branch = branch->next_sibling, ++threshold) {
            if (fit_nodes) {
                Dataset binary(*current_dataset);
                binary.weight_labels = current_dataset->y;
                binary.y = (current_dataset->y > float(threshold)).cast<float>();
                binary.classification = true;
                branch->template fit<ArrayXf>(binary, class_weights);
            }

            if (optimizer_max_iterations > 0) {
                vector<Node*> nodes;
                auto collect = [&](auto&& self, TreeNode* node) -> void {
                    for (auto* child = node->first_child; child; child = child->next_sibling)
                        self(self, child);
                    if (HasOptimizableWeight(node->data))
                        nodes.push_back(&node->data);
                };
                collect(collect, branch);
                if (!nodes.empty()) {
                    const ArrayXf targets = (current_dataset->y > float(threshold)).cast<float>();
                    OrdinalResidualEvaluator evaluator{branch, *current_dataset, targets, class_weights, nodes.size()};
                    using CFType = Brush::TinyCostFunction<OrdinalResidualEvaluator>;
                    CFType cost_function(evaluator);
                    ceres::TinySolver<CFType> solver;
                    typename decltype(solver)::Parameters parameters(nodes.size());
                    for (size_t i = 0; i < nodes.size(); ++i)
                        parameters(i) = nodes[i]->W;
                    solver.options.max_num_iterations = optimizer_max_iterations;
                    solver.Solve(cost_function, &parameters);
                    if (parameters.allFinite() && std::isfinite(solver.summary.initial_cost)
                        && std::isfinite(solver.summary.final_cost)
                        && solver.summary.final_cost < solver.summary.initial_cost)
                        for (size_t i = 0; i < nodes.size(); ++i)
                            nodes[i]->W = parameters(i);
                }
            }

            if (threshold + 1 < branch_count) {
                ArrayXf logits = branch->template predict<ArrayXf>(*current_dataset);
                logits = logits.max(-80.0f).min(80.0f);
                const ArrayXf probabilities = Function<NodeType::Logistic>{}(logits);
                const ArrayXb higher = probabilities > 0.5f;
                if (!higher.any())
                    break;
                if (!higher.all()) {
                    const auto rows = Util::mask_to_index(higher);
                    routed_dataset = (*current_dataset)(rows);
                    current_dataset = &*routed_dataset;
                }
            }
        }
    }

    /// @brief Update program weights using non-linear least squares.
    /// @tparam PT the program type 
    /// @param program the program 
    /// @param dataset the dataset 
    template<typename PT>
    void update(PT& program, const Dataset& dataset,
                const vector<float>& class_weights = {},
                int optimizer_max_iterations = Parameters::DEFAULT_OPTIMIZER_MAX_ITERATIONS)
    {
        if (optimizer_max_iterations < 0)
            HANDLE_ERROR_THROW("optimizer_max_iterations must be non-negative");
        if (optimizer_max_iterations == 0)
            return;
        if constexpr (PT::program_type == ProgramType::MulticlassClassifier) {
            if (program.Tree.begin()->node_type == NodeType::Ordimax) {
                update_ordinal(program.Tree.begin().node, dataset, class_weights,
                               optimizer_max_iterations, false);
                return;
            }
        }
        if (program.get_n_weights() == 0)
            return;
            
        // fmt::print("number of weights: {}\n",program.get_n_weights());
        using CFType = Brush::TinyCostFunction<ResidualEvaluator<PT>> ; 
        ResidualEvaluator<PT> evaluator(program, dataset, class_weights);
        CFType cost_function(evaluator);
        ceres::TinySolver<CFType> solver;
        solver.options.max_num_iterations = optimizer_max_iterations;

        typename decltype(solver)::Parameters parameters = program.get_weights(); 
        solver.Solve(cost_function, &parameters);
    
        // fmt::print("Summary:\nInitial cost: {}\nFinal Cost: {}\nIterations: {}\n",
        //     solver.summary.initial_cost,
        //     solver.summary.final_cost,
        //     solver.summary.iterations
        // );
        // Validate optimizer results before applying
        bool costs_valid = !std::isnan(solver.summary.final_cost) && 
                          !std::isinf(solver.summary.final_cost) &&
                          !std::isnan(solver.summary.initial_cost) && 
                          !std::isinf(solver.summary.initial_cost);
        
        bool weights_valid = parameters.allFinite();
        
        if (costs_valid && weights_valid && 
            solver.summary.final_cost < solver.summary.initial_cost)
        {
            program.set_weights(parameters);
        }

    }
};

} // namespace Brush
#endif
