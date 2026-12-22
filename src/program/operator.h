#ifndef OPERATOR_H
#define OPERATOR_H

#include "../init.h"
#include "tree_node.h"
#include "../util/utils.h"

namespace Brush{
///////////////////////////////////////////////////////////////////////////////////////
namespace util{
    ////////////////////////////////////////////////////////////////////////////////
    /// @brief get weight 
    /// @tparam T return type
    /// @tparam Scalar scalar type of return type
    /// @param tn tree node
    /// @param weights option pointer to a weight array, used in place of node weight
    /// @return 
    template<typename T, typename Scalar, typename W> 
        requires (!is_one_of_v<Scalar,bool,bJet>)
    Scalar get_weight(const TreeNode& tn, const W** weights=nullptr)
    { 
        Scalar w;
        // Integer constants are discrete values, not optimizer parameters.
        if constexpr (is_one_of_v<Scalar, int, iJet>)
            return Scalar(static_cast<int>(tn.data.W));

        // Prediction case: weight is stored in the node data.
        if (weights == nullptr || tn.data.weight_is_fixed)
        {
            if constexpr (std::is_floating_point_v<decltype(tn.data.W)> || std::is_integral_v<decltype(tn.data.W)>) {
                if (std::isnan(tn.data.W) || tn.data.W == std::numeric_limits<decltype(tn.data.W)>::lowest()) {
                    HANDLE_ERROR_THROW("TreeNode weight (W) is not set or is invalid for node: " + tn.data.name);
                }
            }

            w = Scalar(tn.data.W);
        }
        else
        {
            if (*weights == nullptr) {
                std::string err_msg = "Null pointer dereference: *weights is nullptr. "
                                    "TreeNode ret_type: " + std::to_string(static_cast<int>(tn.data.ret_type)) +
                                    ", name: " + tn.data.name;
                HANDLE_ERROR_THROW("Null pointer dereference: *weights is nullptr. " + err_msg);
            }

            // NLS case 1: floating point weight is stored in weights
            if constexpr (is_same_v<Scalar, W>) 
                w = **weights;

            // NLS case 2: a Jet/Dual weight is stored in weights, but this constant is a 
            // integer type. We need to do some casting
            else if constexpr (is_same_v<Scalar, iJet> && is_same_v<W, fJet>) {
                using WScalar = typename Scalar::Scalar;
                WScalar tmp = WScalar((**weights).a);    
                w = Scalar(tmp);
            }
            // NLS case 3: a Jet/Dual weight is stored in weights, matching Scalar type
            else            
                w = Scalar(**weights);

            *weights = *weights+1;
        }
        return w;
    };
    template<typename T, typename Scalar, typename W> 
        requires (is_one_of_v<Scalar,bool,bJet>)
    Scalar get_weight(const TreeNode& tn, const W** weights=nullptr)
    {
        // we cannot weight a boolean feature. Nevertheless, we need to provide
        // an implementation for get_weight behavior, so the metaprogramming
        // doesn't fail to get a matching signature. 

        if (tn.data.get_is_weighted())
            // Node's init() function avoids the creation of weighted nodes, 
            // and the setter for `is_weighted` prevent enabling weight on 
            // boolean values. 
            HANDLE_ERROR_THROW(fmt::format("boolean terminal is weighted, but "
            "it should not be\n"));

        // std::cout << "Returning weight: Scalar(true) for a boolean node tn " << tn.data.name << std::endl;
        return Scalar(static_cast<bool>(tn.data.W));
    };
}
////////////////////////////////////////////////////////////////////////////////
// Operator class

/// @brief Core computation of a node's function to data. 
/// @tparam S the signature of the node 
/// @tparam NT node type
/// @tparam Fit true: fit, false: predict
/// @tparam E used for node type specialization
template<NodeType NT, typename S, bool Fit, typename E=void> 
struct Operator 
{
    /**
    *   @brief set argument types to those of the signature unless:
    * 
    *   a) the operator is unary and there are more than one arguments
    *   b) the operator is binary and associative  
    * 
    *   In the case of a) or b), arguments to the operator are stacked into an 
    *   array and the operator is applied to that array
    */
    using ArgTypes = conditional_t<
        ((UnaryOp<NT> || NaryOp<NT>) && S::ArgCount > 1),
        Array<typename S::FirstArg::Scalar, -1, S::ArgCount>,
        typename S::ArgTypes>;

    /// @brief return type of the operator
    using RetType = typename S::RetType;

    /// @brief stores the argument count of the operator
    static constexpr size_t ArgCount = S::ArgCount;

    /// utility for returning the type of the Nth argument
    template <std::size_t N>
    using NthType = typename S::template NthType<N>;

    /// set weight type
    using W = typename S::WeightType; 
    
    /// @brief wrapper function for the node function
    static constexpr auto F = [](const auto& ...args) { 
        Function<NT> f; 
        return f(args...); 
    }; 

    Operator() = default;
    ////////////////////////////////////////////////////////////////////////////////
    // Utilities to grab child outputs.

    /// get a std::array or eigen array of kids
    template<typename T=ArgTypes> requires(is_std_array_v<T> || is_eigen_array_v<T>) 
    T get_kids(const Dataset& d, TreeNode& tn, const W** weights, const vector<float>& class_weights) const
    {
        T child_outputs;
        using arg_type = std::conditional_t<is_std_array_v<T>,
            typename T::value_type, Array<typename S::FirstArg::Scalar, -1, 1>>;
        if constexpr (is_eigen_array_v<T>)
            child_outputs.resize(d.get_n_samples(), Eigen::NoChange);

        TreeNode* sib = tn.first_child;
        for (int i = 0; i < ArgCount; ++i)
        {
            if (sib == nullptr)
                HANDLE_ERROR_THROW("bad sibling ptr in get kids");
            if constexpr (Fit){
                if constexpr(is_std_array_v<T>)
                    child_outputs.at(i) = sib->fit<arg_type>(d, class_weights);
                else
                    child_outputs.col(i) = sib->fit<arg_type>(d, class_weights);
            }
            else{
                if constexpr(is_std_array_v<T>)
                    child_outputs.at(i) = sib->predict<arg_type>(d, weights);
                else
                    child_outputs.col(i) = sib->predict<arg_type>(d, weights);
            }
            sib = sib->next_sibling;
        }
        return child_outputs;
    };

    /// gets one kid for a tuple of kids
    template<int I>
    NthType<I> get_kid(const Dataset& d, TreeNode& tn, const W** weights, const vector<float>& class_weights) const
    {
        TreeNode* sib = tn.first_child;
        for (int i = 0; i < I; ++i)
        {
            sib= sib->next_sibling;
        }
        if constexpr(Fit)
            return sib->fit<NthType<I>>(d, class_weights);
        else
            return sib->predict<NthType<I>>(d,weights);
    };

    /**
     * @brief Makes and returns a tuple of child outputs
     * 
     * @tparam T a tuple  
     * @tparam Is integer sequence 
     * @param d dataset
     * @param tn a tree node
     * @return a tuple with elements corresponding to each child node
     */
    template<typename T, size_t ...Is> requires(is_tuple_v<T>) 
    T get_kids_seq(const Dataset& d, TreeNode& tn, const W** weights, const vector<float>& class_weights, std::index_sequence<Is...>) const
    { 
        return std::make_tuple(get_kid<Is>(d,tn,weights,class_weights)...);
    };

    /// @brief get a std::tuple of kids. Used when child arguments are different types.
    /// @tparam T argument types 
    /// @param d the dataset
    /// @param tn the tree node
    /// @param weights option pointer to a weight array, used in place of node weight
    /// @return a tuple of the child arguments
    template<typename T=ArgTypes> requires(is_tuple_v<T>) 
    T get_kids(const Dataset& d, TreeNode& tn, const W** weights, const vector<float>& class_weights) const
    {
        return get_kids_seq<T>(d, tn, weights, class_weights, std::make_index_sequence<ArgCount>{});
    };

    ///////////////////////////////////////////////////////////////////////////

    /// @brief Apply node function in a functional style
    /// @tparam T argument types
    /// @param inputs the child node outputs
    /// @return return values applying F to the inputs
    template<typename T=ArgTypes> requires ( is_std_array_v<T> || is_tuple_v<T>)
    RetType apply(const T& inputs) const
    {
        return std::apply(F, inputs);
    }

    /// @brief Apply the node function like a function
    /// @tparam T argument types
    /// @param inputs the child node outputs
    /// @return return values applying F to the inputs
    template<typename T=ArgTypes> requires ( is_eigen_array_v<T> && !is_std_array_v<T>)
    RetType apply(const T& inputs) const
    {
        return F(inputs);
    }

    /// @brief evaluate the operator on the data. main entry point. 
    /// @tparam T argument types
    /// @tparam Scalar the underlying scalar type of the return type
    /// @param d dataset
    /// @param tn tree node
    /// @param weights option pointer to a weight array, used in place of node weight
    /// @return output values from applying operator function 
    template<typename T=ArgTypes, typename Scalar=RetType::Scalar>
    RetType eval(const Dataset& d, TreeNode& tn, const W** weights=nullptr, const vector<float>& class_weights = {}) const
    {
        auto inputs = get_kids(d, tn, weights, class_weights);
        if constexpr (is_one_of_v<Scalar,float,fJet>)
        {
            // Nodes like Floor and Ceil can have is_weighted set (it only
            // checks the return type), but get_weights/set_weights skip them.
            // Consuming a weight here would shift every following weight and
            // read past the end of the optimizer's parameter array.
            if (tn.data.get_is_weighted() && IsWeighable(NT))
            {
                auto w = util::get_weight<RetType,Scalar,W>(tn, weights);
                return this->apply(inputs)*w;
            }
        }
        return this->apply(inputs);
    };

    // overloaded version for offset sum
    template<typename T=ArgTypes, typename Scalar=RetType::Scalar>
    requires is_in_v<NT, NodeType::OffsetSum>
    RetType eval(const Dataset& d, TreeNode& tn, const W** weights=nullptr, const vector<float>& class_weights = {}) const
    {
        auto inputs = get_kids(d, tn, weights, class_weights);
        if constexpr (is_one_of_v<Scalar,float,fJet>)
        {
            if (tn.data.get_is_weighted())
            {
                auto w = util::get_weight<RetType,Scalar,W>(tn, weights);
                return this->apply(inputs) + w;
            }
        }
        return this->apply(inputs);
    };
};

//////////////////////////////////////////////////////////////////////////////////
// Multiclass Program::fit handles ordinal branches sequentially. This
// operator evaluates their logits and combines the resulting class scores.
template<typename S, bool Fit>
struct Operator<NodeType::Ordimax, S, Fit>
{
    using RetType = typename S::RetType;
    using Arg = typename S::FirstArg;
    using W = typename S::WeightType;

    RetType eval(const Dataset& d, TreeNode& tn, const W** weights = nullptr,
                 const vector<float>& class_weights = {}) const
    {
        Array<typename Arg::Scalar, Dynamic, Dynamic> logits(d.get_n_samples(), S::ArgCount);
        TreeNode* child = tn.first_child;
        for (int threshold = 0; threshold < S::ArgCount; ++threshold) {
            if (!child)
                HANDLE_ERROR_THROW("Ordimax is missing a threshold branch");
            if constexpr (Fit) {
                Dataset binary(d);
                binary.weight_labels = d.y;
                binary.y = (d.y > float(threshold)).template cast<float>();
                binary.classification = true;
                logits.col(threshold) = child->template fit<Arg>(binary, class_weights);
            } else {
                logits.col(threshold) = child->template predict<Arg>(d, weights);
            }
            child = child->next_sibling;
        }
        return Function<NodeType::Ordimax>{}(logits);
    }
};

// An integer additive score over Boolean rules. During fitting, coordinate
// descent minimizes squared error by changing only one integer at a time;
// coefficients never enter the floating-point optimizer's weight array.
template<typename S, bool Fit>
struct Operator<NodeType::PointSum, S, Fit>
{
    using RetType = typename S::RetType;
    using Scalar = typename RetType::Scalar;
    using Arg = typename S::FirstArg;
    using W = typename S::WeightType;

    RetType eval(const Dataset& d, TreeNode& tn, const W** weights = nullptr,
                 const vector<float>& class_weights = {}) const
    {
        const size_t count = tn.data.arg_types.size();

        if (count < 1 || count > MAX_POINT_SUM_ARGS
            || tn.data.point_coefficients.size() != count)
            HANDLE_ERROR_THROW("PointSum needs one coefficient per Boolean child");

        ArrayXXf rules(d.get_n_samples(), count);

        auto* child = tn.first_child;
        for (size_t j = 0; j < count; ++j) {

            if (!child)
                HANDLE_ERROR_THROW("PointSum is missing a Boolean child");

            Arg values;
            if constexpr (Fit)
                values = child->template fit<Arg>(d, class_weights);
            else
                values = child->template predict<Arg>(d, weights);

            for (Eigen::Index i = 0; i < values.size(); ++i) {
                if constexpr (std::is_same_v<typename Arg::Scalar, bJet>)
                    rules(i, j) = values(i).a ? 1.0f : 0.0f;
                else
                    rules(i, j) = values(i) ? 1.0f : 0.0f;
            }
            child = child->next_sibling;
        }

        if constexpr (Fit) {
            if (!tn.data.weight_is_fixed && d.get_n_samples() > 0) {

                if (d.classification)
                    HANDLE_ERROR_THROW("Fitting PointSum coefficients currently requires regression targets");

                    if (!d.y.isFinite().all())
                    HANDLE_ERROR_THROW("PointSum targets must be finite");

                const int limit = tn.data.point_max_abs;
                auto optimize = [&](vector<int> coefficients, int bias) {

                    for (auto& coefficient : coefficients)
                        coefficient = std::clamp(coefficient, -limit, limit);

                    ArrayXf predictions = ArrayXf::Constant(d.get_n_samples(), float(bias));
                    for (size_t j = 0; j < count; ++j)
                        predictions += float(coefficients[j]) * rules.col(j);

                    // The result is a local discrete optimum, not a global guarantee.
                    for (int pass = 0; pass < 32; ++pass) {

                        bool changed = false;
                        const double bias_target = double(bias) + double((d.y - predictions).mean());
                        const int next_bias = int(std::round(std::clamp(bias_target, -1000000.0, 1000000.0)));

                        if (next_bias != bias) {
                            predictions += float(next_bias) - float(bias);
                            bias = next_bias;
                            changed = true;
                        }

                        for (size_t j = 0; j < count; ++j) {
                            const float active = rules.col(j).sum();

                            if (active == 0)
                                continue;

                            const float optimal = float(coefficients[j])
                                + ((d.y - predictions) * rules.col(j)).sum() / active;

                            const int next = int(std::round(std::clamp(optimal, float(-limit), float(limit))));
                            if (next != coefficients[j]) {
                                predictions += float(next - coefficients[j]) * rules.col(j);
                                coefficients[j] = next;
                                changed = true;
                            }
                        }
                        if (!changed)
                            break;
                    }
                    return std::make_tuple((d.y - predictions).square().sum(), bias, coefficients);
                };
                // Two deterministic starts reduce dependence on the initial
                // point values without claiming a global optimum.
                auto best = optimize(tn.data.point_coefficients, tn.data.point_bias);
                auto zero = optimize(vector<int>(count, 0), 0);
                if (std::get<0>(zero) < std::get<0>(best))
                    best = std::move(zero);
                tn.data.point_bias = std::get<1>(best);
                tn.data.point_coefficients = std::move(std::get<2>(best));
            }
        }

        RetType output(d.get_n_samples());

        for (Eigen::Index i = 0; i < output.size(); ++i) {
            float score = float(tn.data.point_bias);

            for (size_t j = 0; j < count; ++j)
                score += float(tn.data.point_coefficients[j]) * rules(i, j);

            output(i) = Scalar(score);
        }

        return output;
    }
};

//////////////////////////////////////////////////////////////////////////////////
/// Terminal Overload
template<typename S, bool Fit>
struct Operator<NodeType::Terminal, S, Fit>
{
    using RetType = typename S::RetType;
    using W = typename S::WeightType; 

    // Standard C++ types
    template<typename T=RetType, typename Scalar=typename T::Scalar> 
        requires (is_one_of_v<Scalar,bool,int,float>)
    RetType eval(const Dataset& d, const TreeNode& tn, const W** weights=nullptr, const vector<float>& class_weights = {}) const
    { 
        if constexpr (is_one_of_v<Scalar,float,fJet>)
        {
            if (tn.data.get_is_weighted())
            {
                auto w = util::get_weight<RetType,Scalar,W>(tn, weights);
                return this->get<RetType>(d, tn.data.get_feature())*w;
            }
        }
        return this->get<RetType>(d,tn.data.get_feature());
    };

    // Jet types
    template <typename T = RetType, typename Scalar=typename T::Scalar>
        requires( is_one_of_v<Scalar, bJet, iJet, fJet>)
    RetType eval(const Dataset &d, const TreeNode &tn, const W **weights = nullptr, const vector<float>& class_weights = {}) const
    {
        using nonJetType = UnJetify_t<RetType>; 
        if constexpr (is_one_of_v<Scalar,float,fJet>)
        {
            if (tn.data.get_is_weighted())
            {
                auto w = util::get_weight<RetType,Scalar,W>(tn, weights);
                return this->get<nonJetType>(d, tn.data.get_feature()).template cast<Scalar>()*w;
            }
        }
        return this->get<nonJetType>(d, tn.data.get_feature()).template cast<Scalar>();
    };

    // Accessing dataset directly
    template<typename T>
    auto get(const Dataset& d, const string& feature) const
    {
        if (std::holds_alternative<T>(d[feature]))
            return std::get<T>(d[feature]); 

        HANDLE_ERROR_THROW(fmt::format("Failed to return type {} for '{}'. The feature's original ret type is {}.\n",
            DataTypeEnum<T>::value,
            feature,
            DataTypeName.at(d.get_feature_type(feature))
        ));

        return T(); 
    }
};

//////////////////////////////////////////////////////////////////////////////////
// Constant Overloads
template<typename S, bool Fit> 
struct Operator<NodeType::Constant, S, Fit>
{
    using RetType = typename S::RetType;
    using W = typename S::WeightType;

    template<typename T=RetType, typename Scalar=T::Scalar, int N=T::NumDimensions> 
    RetType eval(const Dataset& d, TreeNode& tn, const W** weights=nullptr, const vector<float>& class_weights = {}) const
    { 
        // Scalar w = get_weight(tn, weights);
        Scalar w = util::get_weight<RetType,Scalar,W>(tn, weights);

        if constexpr (Fit)
        {
            // there is no need to fit a constant node, get_weight will be called
        }

        if constexpr (N == 1)
            return RetType::Constant(d.get_n_samples(), w); 
        else
            return RetType::Constant(d.get_n_samples(), d.get_n_features(), w); 
    };
    
};

////////////////////////////////////////////////////////////////////////////
// MeanLabel overload
template<typename S, bool Fit> 
struct Operator<NodeType::MeanLabel, S, Fit>
{
    using RetType = typename S::RetType;
    using W = typename S::WeightType; 

    RetType fit(const Dataset& d, TreeNode& tn) const {
        // we take the mode of the labels if it is a classification problem
        if (d.classification)
        {
            std::unordered_map<float, int> counters;
            for (float val : d.y) {
                if (counters.find(val) != counters.end()) {
                    counters[val] += 1;
                }
                else
                {
                    counters[val] = 1;
                }
            }

            auto mode = std::max_element(
                counters.begin(), counters.end(),
                [](const auto& a, const auto& b) { return a.second < b.second; }
            );

            tn.data.W = mode->first;
        }
        else
        {
            tn.data.W = d.y.mean();
        }
            
        return predict(d, tn);
    };

    template<typename T=RetType, typename Scalar=T::Scalar, int N=T::NumDimensions> 
    RetType predict(const Dataset& d, TreeNode& tn, const W** weights=nullptr) const 
    { 
        Scalar w = util::get_weight<RetType,Scalar,W>(tn);
        if constexpr (N == 1)
            return RetType::Constant(d.get_n_samples(), w); 
        else
            return RetType::Constant(d.get_n_samples(), d.get_n_features(), w); 
    };

    RetType eval(const Dataset& d, TreeNode& tn, const W** weights=nullptr, const vector<float>& class_weights = {}) const {
        if constexpr (Fit)
            return fit(d,tn); 
        else
            return predict(d,tn,weights);
    };
};

////////////////////////////////////////////////////////////////////////////
// Operator overloads 
//  Split
#include "split.h"

// Evaluate Boolean groups using their runtime child count. Every child must be
// evaluated in order, including when the result is already known, so weight
// pointers and fitting side effects remain aligned with the tree.
template<NodeType NT, typename S, bool Fit>
struct Operator<NT, S, Fit, enable_if_t<is_in_v<NT, NodeType::Any, NodeType::All>>>
{
    using RetType = typename S::RetType;
    using Scalar = typename RetType::Scalar;
    using W = typename S::WeightType;

    RetType eval(const Dataset& d, TreeNode& tn, const W** weights = nullptr,
                 const vector<float>& class_weights = {}) const
    {
        RetType result(d.get_n_samples());
        for (Eigen::Index i = 0; i < result.size(); ++i)
            result(i) = Scalar(NT == NodeType::All);

        auto* child = tn.first_child;
        for (size_t arg = 0; arg < tn.data.arg_types.size(); ++arg) {
            if (!child)
                HANDLE_ERROR_THROW("Any or All is missing a child");
            RetType values;
            if constexpr (Fit)
                values = child->template fit<RetType>(d, class_weights);
            else
                values = child->template predict<RetType>(d, weights);
            for (Eigen::Index i = 0; i < result.size(); ++i) {
                if constexpr (std::is_same_v<Scalar, bJet>) {
                    if constexpr (NT == NodeType::Any)
                        result(i).a = result(i).a || values(i).a;
                    else
                        result(i).a = result(i).a && values(i).a;
                    result(i).v.setZero();
                } else if constexpr (NT == NodeType::Any) {
                    result(i) = result(i) || values(i);
                } else {
                    result(i) = result(i) && values(i);
                }
            }
            child = child->next_sibling;
        }
        return result;
    }
};

// Fit a literal comparison threshold using the same supervised split search
// as SplitBest. Comparisons between two expressions retain their old behavior.
template<typename S, bool Fit>
struct Operator<NodeType::Geq, S, Fit>
{
    using RetType = typename S::RetType;
    using Arg = typename S::FirstArg;
    using W = typename S::WeightType;

    RetType eval(const Dataset& d, TreeNode& tn, const W** weights = nullptr,
                 const vector<float>& class_weights = {}) const
    {
        auto* left_node = tn.first_child;
        auto* right_node = left_node ? left_node->next_sibling : nullptr;
        if (!left_node || !right_node)
            HANDLE_ERROR_THROW("Geq requires two children");
        Arg left, right;
        if constexpr (Fit) {
            left = left_node->template fit<Arg>(d, class_weights);
            right = right_node->template fit<Arg>(d, class_weights);
            if constexpr (std::is_same_v<typename Arg::Scalar, float>) {
                const bool left_constant = left_node->data.node_type == NodeType::Constant;
                const bool right_constant = right_node->data.node_type == NodeType::Constant;
                if (left_constant != right_constant) {
                    auto* threshold_node = left_constant ? left_node : right_node;
                    const ArrayXf values = left_constant ? ArrayXf(-right) : ArrayXf(left);
                    if (!threshold_node->data.weight_is_fixed && values.size() > 1
                        && d.y.size() == values.size() && values.isFinite().all()) {
                        const auto [threshold, score] = Split::best_float_threshold(
                            values, d.y, d.classification, class_weights, d.weight_labels);
                        const auto classes = d.classification ? unique(d.y) : vector<float>{};
                        const float unsplit = Split::gain(d.y, d.y, d.classification, classes,
                                                          class_weights, d.weight_labels, d.weight_labels);
                        if (std::isfinite(score) && score < MAX_FLT && score < unsplit) {
                            threshold_node->data.W = left_constant ? -threshold : threshold;
                            if (left_constant)
                                left.setConstant(threshold_node->data.W);
                            else
                                right.setConstant(threshold_node->data.W);
                        }
                    }
                }
            }
        } else {
            left = left_node->template predict<Arg>(d, weights);
            right = right_node->template predict<Arg>(d, weights);
        }
        return Function<NodeType::Geq>{}(left, right);
    }
};
////////////////////////////////////////////////////////////////////////////
// Dispatch functions
template<typename R, NodeType NT, typename S, bool Fit, typename W> 
inline R DispatchOp(const Dataset& d, TreeNode& tn, const W** weights) 
{
    const auto op = Operator<NT,S,Fit>{};
    return op.eval(d, tn, weights);
};

template<typename R, NodeType NT, typename S, bool Fit> 
inline R DispatchOp(const Dataset& d, TreeNode& tn, const vector<float>& class_weights)
{
    const auto op = Operator<NT,S,Fit>{};
    return op.eval(d, tn, nullptr, class_weights);
};

} // Brush

#endif
