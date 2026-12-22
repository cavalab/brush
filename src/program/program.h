/* Brush

copyright 2020 William La Cava
license: GNU/GPL v3
*/
#ifndef PROGRAM_H
#define PROGRAM_H
//external includes


#include <string>
#include "assert.h"

// internal includes

// #include "data/data.h"
#include "../init.h"
#include "tree_node.h"
#include "node.h"
#include "../vary/search_space.h"
#include "../params.h"
#include "../util/utils.h"
#include "functions.h"
// #include "../variation.h"
// #include "weight_optimizer.h"


using std::cout;
using std::string;
using Brush::Data::Dataset;
using Brush::SearchSpace;

namespace Brush {


typedef tree<Node>::pre_order_iterator Iter; 
typedef tree<Node>::post_order_iterator PostIter; 

using PT = ProgramType;

// for unsupervised learning, classification and regression. 

/**
 * @brief An individual program, a.k.a. model. 
 * 
 * @tparam PType one of the ProgramType enum values. 
 */
template<PT PType> struct Program 
{
    /// @brief an enum storing the program type. 
    static constexpr PT program_type = PType;

    /// @brief the return type of the tree when calling :func:`predict`. 
    using RetType = typename std::conditional_t<PType == PT::Regressor, ArrayXf,
        std::conditional_t<PType == PT::BinaryClassifier, ArrayXb,
        std::conditional_t<PType == PT::MulticlassClassifier, ArrayXi,
        std::conditional_t<PType == PT::Representer, ArrayXXf, ArrayXf
        >>>>;

    /// the type of output from the tree object
    using TreeType = std::conditional_t<PType == PT::BinaryClassifier, ArrayXf,
        std::conditional_t<PType == PT::MulticlassClassifier, ArrayXXf, 
        RetType>>;

    /// whether fit has been called
    bool is_fitted_ = false;

    /// fitness 
    // Fitness fitness;
    
    /// the underlying tree
    tree<Node> Tree; 
    
    /// reference to search space
    std::optional<std::reference_wrapper<SearchSpace>> SSref;

    Program() = default;
    Program(const std::reference_wrapper<SearchSpace> s, const tree<Node> t)
        : Tree(t), is_fitted_(false)
    {
        SSref = std::optional<std::reference_wrapper<SearchSpace>>{s};
    }

    Program<PType> copy() { return Program<PType>(*this); }

    inline void set_search_space(const std::reference_wrapper<SearchSpace> s)
    {
        SSref = std::optional<std::reference_wrapper<SearchSpace>>{s};
    }

    /// @brief count the (recursive) complexity of the program.
    /// @return int complexity.
    int complexity() const{
        auto head = Tree.begin(); 
        
        return head.node->get_complexity();
    }

    /// @brief count the linear complexity of the program.
    /// @return int complexity.
    int linear_complexity() const{
        auto head = Tree.begin(); 
        
        return head.node->get_linear_complexity();
    }

    /// @brief count the tree size of the program, including the weights in weighted nodes.
    /// @param include_weight whether to include the node's weight in the count.
    /// @return int number of nodes.
    int size(bool include_weight=true) const{
        auto head = Tree.begin(); 
        
        return head.node->get_size(include_weight);
    }

    /// @brief count the size of a given subtree, optionally including the
    /// weights in weighted nodes. This function is not exposed to the python wrapper.
    /// @param top root node of the subtree.
    /// @param include_weight whether to include the node's weight in the count.
    /// @return int number of nodes.
    int size_at(Iter& top, bool include_weight=true) const{

        return top.node->get_size(include_weight);
    }

    /// @brief count the tree depth of the program. The depth is not influenced by weighted nodes.
    /// @return int tree depth.
    int depth() const{
        //tree.hh count the number of edges. We need to ensure that a single-node
        //tree has depth>0
        return 1+Tree.max_depth();
    }

    /// @brief count the depth of a given subtree. The depth is not influenced by
    /// weighted nodes. This function is not exposed to the python wrapper.
    /// @param top root node of the subtree.
    /// @return int tree depth.
    int depth_at(Iter& top) const{
        return 1+Tree.max_depth(top);
    }

    /// @brief count the depth until reaching the given subtree. The depth is
    /// not influenced by weighted nodes. This function is not exposed to the python wrapper.
    /// @param top root node of the subtree.
    /// @return int tree depth.
    int depth_to_reach(Iter& top) const{
        return 1+Tree.depth(top);
    }

    Program<PType>& fit(const Dataset& d)
    {
        return fit(d, {});
    }

    /// Fit the program with optional per-class weights for classification.
    Program<PType>& fit(const Dataset& d,
                        const vector<float>& class_weights)
    {
        return fit(d, class_weights, Parameters::DEFAULT_OPTIMIZER_MAX_ITERATIONS);
    }

    Program<PType>& fit(const Dataset& d, const vector<float>& class_weights,
                        int optimizer_max_iterations)
    {
        if (optimizer_max_iterations < 0)
            HANDLE_ERROR_THROW("optimizer_max_iterations must be non-negative");

        if constexpr (PType == PT::MulticlassClassifier) {
            if (Tree.begin()->node_type == NodeType::Ordimax) {
                fit_ordinal(d, class_weights, optimizer_max_iterations);
                this->is_fitted_ = true;

                return *this;
            }
        }

        TreeType out =  Tree.begin().node->template fit<TreeType>(d, class_weights);

        this->is_fitted_ = true;

        update_weights(d, class_weights, optimizer_max_iterations);

        // this->valid = true;
        return *this;
    };

    /**
     * @brief Replace the current program with a new program, invalidating fitness.
     * 
     * @param new_program The new program to replace the current one with
     * @return reference to this program
     */
    Program<PType>& replace_program(const Program<PType>& new_program)
    {
        this->Tree = new_program.Tree;
        this->is_fitted_ = false;
        
        // Update search space reference if the new program has one, otherwise keep current
        if (new_program.SSref.has_value())
            this->SSref = new_program.SSref;
        // If new_program doesn't have a search space, keep this->SSref as is
        
        return *this;
    };

    /**
     * @brief Replace the current program from a JSON representation, invalidating fitness.
     * 
     * @param j JSON object containing the serialized program
     * @return reference to this program
     */
    Program<PType>& replace_program(const json& j)
    {
        Program<PType> new_program = j;
        return replace_program(new_program);
    };

    template <typename R, typename W>
    R predict_with_weights(const Dataset &d, const W** weights)
    {
        if (!is_fitted_)
            HANDLE_ERROR_THROW("Program is not fitted. Call 'fit' first.\n");

        return Tree.begin().node->template predict<R>(d, weights);
    };

    auto predict_with_weights(const Dataset &d, const ArrayXf& weights)
    {
        float const * wptr = weights.data(); 
        return this->predict_with_weights<RetType>(d, &wptr);
    };

    /**
     * @brief the standard predict function.
     * Returns the output of the Tree directly. 
     * 
     * @tparam R return type, default 
     * @param d dataset
     * @return 
     */
    template <typename R = RetType>
    TreeType predict(const Dataset &d) requires(is_same_v<R, TreeType>)
    {
        if (!is_fitted_)
            HANDLE_ERROR_THROW("Program is not fitted. Call 'fit' first.\n");

        return Tree.begin().node->template predict<TreeType>(d);
    };

    /// @brief Specialized predict function for binary classification. 
    /// @tparam R: return type, typically left blank 
    /// @param d : data
    /// @return out: binary labels
    template <typename R = RetType>
    ArrayXb predict(const Dataset &d)   requires(is_same_v<R, ArrayXb>)
    {
        if (!is_fitted_)
            HANDLE_ERROR_THROW("Program is not fitted. Call 'fit' first.\n");
            
        return (Tree.begin().node->template predict<TreeType>(d) > 0.5);
    };

    /// @brief Specialized predict function for multiclass classification. 
    /// @tparam R: return type, typically left blank 
    /// @param d : data
    /// @return out: integer labels
    template <typename R = RetType>
    ArrayXi predict(const Dataset &d)   requires(is_same_v<R, ArrayXi>)
    {
        if (!is_fitted_)
            HANDLE_ERROR_THROW("Program is not fitted. Call 'fit' first.\n");

        TreeType out = Tree.begin().node->template predict<TreeType>(d);
        auto argmax = Function<NodeType::ArgMax>{};
        return argmax(out);
    };

    // template <typename R = RetType>
    template <PT P = PType>
        requires((P == PT::BinaryClassifier) || (P == PT::MulticlassClassifier))
    TreeType predict_proba(const Dataset &d) 
    { 
        return predict<TreeType>(d); 
    };

    /// Raw Ordimax threshold logits, before sigmoid or class-probability
    /// accumulation. Column i corresponds to the transition above class i.
    template <PT P = PType>
        requires(P == PT::MulticlassClassifier)
    ArrayXXf predict_ordinal_logits(const Dataset& d)
    {
        if (!is_fitted_)
            HANDLE_ERROR_THROW("Program is not fitted. Call 'fit' first.");
        if (Tree.empty() || Tree.begin()->node_type != NodeType::Ordimax)
            HANDLE_ERROR_THROW("Ordinal logits require an Ordimax multiclass root");
        const size_t count = Tree.begin()->arg_types.size();
        ArrayXXf logits(d.get_n_samples(), count);
        auto* child = Tree.begin().node->first_child;
        for (size_t i = 0; i < count; ++i) {
            if (!child)
                HANDLE_ERROR_THROW("Ordimax is missing a threshold branch");
            logits.col(i) = child->template predict<ArrayXf>(d);
            child = child->next_sibling;
        }
        return logits;
    }

    /// @brief Convenience function to call fit directly from X,y data.
    /// @param X : Input features
    /// @param y : Labels
    /// @return : reference to program 
    Program<PType>& fit(const Ref<const ArrayXXf>& X, const Ref<const ArrayXf>& y)
    {
        return fit(X, y, Parameters::DEFAULT_OPTIMIZER_MAX_ITERATIONS);
    };

    Program<PType>& fit(const Ref<const ArrayXXf>& X, const Ref<const ArrayXf>& y,
                        int optimizer_max_iterations)
    {
        Dataset d(X,y);
        return fit(d, {}, optimizer_max_iterations);
    };

    /// @brief Convenience function to call predict directly from X data.
    /// @param X : Input features
    /// @return : predictions 
    RetType predict(const Ref<const ArrayXXf>& X)
    {
        Dataset d(X);
        return predict(d);
    };

    /**
     * @brief Predict probabilities from X.
     * 
     * Requires a BinaryClassifier or MulticlassClassifier.
     * 
     * @tparam P parameter for type checking, typically left blank. 
     */
    template <PT P = PType>
        requires((P == PT::BinaryClassifier) || (P == PT::MulticlassClassifier))
    TreeType predict_proba(const Ref<const ArrayXXf>& X) 
    {
        Dataset d(X);
        return predict_proba(d);
    };

    /**
     * @brief Updates the program's weights using non-linear least squares.
     * 
     * @param d the dataset
     */
    void update_weights(const Dataset& d,
                        const vector<float>& class_weights,
                        int optimizer_max_iterations = Parameters::DEFAULT_OPTIMIZER_MAX_ITERATIONS);

    /// Fit ordinal branches and their weights in routing order.
    void fit_ordinal(const Dataset& d, const vector<float>& class_weights,
                     int optimizer_max_iterations);

    /// @brief returns the number of weights in the program.
    int get_n_weights() const
    {
        int count=0;
        // check tree nodes for weights
        for (PostIter i = Tree.begin_post(); i != Tree.end_post(); ++i)
        {
            const auto& node = i.node->data;

            // we do not want to include fixed weights, because they should not be changed.
            // get_n_weights, get_weights, and set_weights, are functions used in 
            // parameter optimization --- we can simply make weights invisible to parameter
            // optimization, and they will not be changed (so they remain fixed).
            if (HasOptimizableWeight(node))
                ++count;
        }
        return count;
    }

    /**
     * @brief Get the weights of the tree as an array
     * 
     * @return ArrayXf of weights in the program, encoded in post-fix order. 
     */
    ArrayXf get_weights()
    {
        ArrayXf weights(get_n_weights()); 
        int i = 0;
        for (PostIter t = Tree.begin_post(); t != Tree.end_post(); ++t)
        {
            const auto& node = t.node->data; 

            if (HasOptimizableWeight(node))
            {
                weights(i) = node.W;
                ++i;
            }
        }
        return weights;
    }

    /**
     * @brief Set the weights in the tree from an array of weights. 
     * 
     * @param weights an array of weights. The number of the weights in the tree 
     *  must match the length of `weights`.
     */
    void set_weights(const ArrayXf& weights)
    {
        // take the weights set them in the tree. 
        // return the weights of the tree as an array 
        if (weights.size() != get_n_weights())
            HANDLE_ERROR_THROW("Tried to set_weights of incorrect size");

        int j = 0;
        for (PostIter i = Tree.begin_post(); i != Tree.end_post(); ++i)
        {
            auto& node = i.node->data; 

            if (HasOptimizableWeight(node))
            {
                node.W = weights(j);
                ++j;
            }
        }
    }

    /**
     * @brief Iterates over the program, locking the nodes until it reaches
     * a certain depth.
     * If the node is a SplitBest and leaves are kept, then the split feature is fixed.
     * 
     * @param end_depth the depth to stop locking nodes. Default 0.
     * @param keep_leaves_unlocked whether to skip leaves and leave them unlocked. 
     * @param keep_current_weights whether to keep current weights at the spot they appear. 
     * Default true.  
     */
    void lock_nodes(int end_depth=0, bool keep_leaves_unlocked=true, bool keep_current_weights=false)
    {
        // This also support unlocking the ndoes by setting 0, true, false.
        // OBS for unlocking the node: Do not change prob_change here, because some
        // nodes are meant to never be replaced (e.g. logistic root).
        // unlocking and changing probabilities are different things.
        // every `if` performing a lock should have its counterpart `else` performing
        // unlocking.
        
        // iterate over the nodes, locking them if their depth does not exceed end_depth.
        if (end_depth<0) {
            return;
        }

        // we need the iterator to calculate the depth, but 
        // the lambda below iterate using nodes. So we are creating an iterator
        // and using it to access depth.
        auto tree_iter = Tree.begin();

        std::for_each(Tree.begin(), Tree.end(),
            [&](auto& n){ 
                auto d = Tree.depth(tree_iter);
                std::advance(tree_iter, 1);

                // weights (this will work for all nodes)
                if ((n.get_is_weighted() || n.node_type == NodeType::PointSum) && d<end_depth)
                    n.weight_is_fixed = keep_current_weights;
                else{
                    n.weight_is_fixed = false;
                }

                // leaves (terminals, constants, and splitbest variables)
                if (IsLeaf(n.node_type)) {
                    if (d<end_depth && !keep_leaves_unlocked)
                        n.node_is_fixed = true; // leaves should be locked based on depth 
                    else {
                        // either we are outside end_depth or leaves should be unlocked.
                        // this `else` also helps unlocking th enode
                        n.node_is_fixed = false;
                    }

                    return; // stop here
                }

                // non-terminal nodes
                if (d<end_depth) // This if-else could be a single line, but im trying to make it readable
                    n.node_is_fixed = true;
                else // this else clausure helps unlocking the node
                    n.node_is_fixed = false;

                // special case - split best nodes.
                // If we are skipping leaves, then the split feature is unlocked;
                // Otherwise, then we lock based on depth.
                if (n.node_type==NodeType::SplitBest)
                {
                    if (keep_leaves_unlocked)
                    {
                        n.set_keep_split_feature(false);
                    }
                    else // leaves can be locked
                    {
                        // check if we should lock based on depth
                        n.set_keep_split_feature(d+1<end_depth);
                    }
                }
            }
        );
    }

    /**
     * @brief Get the model as a string
     * 
     * @param fmt one of "compact", "tree", or "dot". Default "compact".  
     * 
     *  - *compact* : the program as an equation. 
     *  - *tree* : the program as a (small batch, artisinal) tree. 
     *  - *dot* : the program in the dot language for downstream visualization.
     * 
     * @param pretty currently unused. 
     * @return string the model in string form.  
     */
    string get_model(string fmt="compact", bool pretty=false) const
    {
        auto head = Tree.begin(); 
        if (fmt=="tree")
            return head.node->get_tree_model(pretty);
        else if (fmt=="dot")
            return get_dot_model(); ;
        return head.node->get_model(pretty);
    }

    /**
     * @brief Get the model as a dot object
     * 
     * @param extras extra code passed to the beginning of the dot code. 
     * @return string the model in dot language. 
     */
    string get_dot_model(string extras="") const
    {
        // TODO: make node IDs stable (hash or index) and labels reflect nodetype names. 
        // ref: https://stackoverflow.com/questions/10579041/graphviz-create-new-node-with-this-same-label#10579155
        string out = "digraph G {\n";
        if (! extras.empty())
            out += fmt::format("{}\n", extras);

        auto get_id = [](const auto& n){
            if (Is<NodeType::Terminal>(n->data.node_type)) 
                return n->data.get_name(false);

            return fmt::format("{}",fmt::ptr(n)).substr(2);
        };
        // bool first = true;
        std::map<string, unsigned int> node_count;
        int i = 0;
        for (Iter iter = Tree.begin(); iter!=Tree.end(); iter++)
        {
            const auto& parent = iter.node;
            // const auto& parent_data = iter.node->data;

            string parent_id = get_id(parent);
            // if (Is<NodeType::Terminal>(parent_data.node_type)) 
            //     parent_id = parent_data.get_name(false);
            // else{
            //     parent_id = fmt::format("{}",fmt::ptr(iter.node)).substr(2);
            // }
            // // parent_id = parent_id.substr(2);

            // This is for the root --------------------------------------------
            // if the first node is weighted, make a dummy output node so that the 
            // first node's weight can be shown
            if (i==0 && parent->data.get_is_weighted() && IsWeighable(parent->data.node_type))
            {
                // making the weight red if fixed
                string font_color = "";
                if (parent->data.weight_is_fixed) {
                    font_color = ", fontcolor=lightcoral";
                }

                out += "y [shape=box];\n";
                out += fmt::format("y -> \"{}\" [label=\"{:.2f}\"{}];\n", 
                        // parent_data.get_name(false),
                        parent_id,
                        parent->data.W,
                        font_color
                        );
            }

            // add the node
            bool is_constant = Is<NodeType::Constant, NodeType::MeanLabel>(parent->data.node_type);
            string node_label = parent->data.get_name(is_constant);

            if (Is<NodeType::SplitBest>(parent->data.node_type)) {
                std::string feature = parent->data.get_feature();
                std::string threshold = fmt::format("{:.2f}", parent->data.W);

                // Append markers for fixed flags
                if (parent->data.keep_split_feature)
                    feature += "^";  // split feature fixed
                if (parent->data.weight_is_fixed)
                    threshold += "*"; // split weight fixed

                if (parent->data.get_feature_type() == DataType::ArrayB)
                    node_label = fmt::format("{}?", feature);
                else if (parent->data.get_feature_type() == DataType::ArrayI
                         && !parent->data.split_categories.empty())
                    node_label = fmt::format("{} in {{{}}}?", feature,
                                             fmt::join(parent->data.split_categories, ","));
                else
                    node_label = fmt::format("{} {} {}?", feature,
                        parent->data.get_feature_type() == DataType::ArrayI ? "==" : ">=", threshold);
            }
            if (Is<NodeType::OffsetSum>(parent->data.node_type)){
                node_label = fmt::format("Add"); 
            }
            
            const bool is_geq = Is<NodeType::Geq>(parent->data.node_type);
            string node_style = parent->data.get_prob_change() > 0.0 || is_geq
                ? "" : ", style=filled, fillcolor=lightcoral";
            out += fmt::format("\"{}\" [label=\"{}\"{}];\n", parent_id, node_label, node_style);

            // add edges to the node's children
            auto kid = iter.node->first_child;
            for (int j = 0; j < iter.number_of_children(); ++j)
            {
                string edge_label="";
                string head_label="";
                string tail_label="";
                bool use_head_tail_labels = false;
                
                string kid_id = get_id(kid);
                // string kid_id = fmt::format("{}",fmt::ptr(kid));
                // kid_id = kid_id.substr(2);

                if (kid->data.get_is_weighted() && IsWeighable(kid->data.node_type)
                && Isnt<NodeType::Constant, NodeType::MeanLabel, 
                        NodeType::OffsetSum, NodeType::SplitBest>(kid->data.node_type))
                {
                    edge_label = fmt::format("{:.2f}",kid->data.W);
                }
                // Keep any existing child weight visible alongside the role.
                auto label_with_weight = [&](const string& role) {
                    return edge_label.empty() ? role
                        : fmt::format("{} (weight {})", role, edge_label);
                };

                if (Is<NodeType::SplitOn>(parent->data.node_type)){
                    use_head_tail_labels=true;
                    if (j == 0)
                        tail_label = "condition";
                    else if (j==1)
                        tail_label = "Y"; 
                    else
                        tail_label = "N";

                    head_label=edge_label;
                }
                else if (Is<NodeType::SplitBest>(parent->data.node_type)){
                    use_head_tail_labels=true;
                    if (j == 0){
                        tail_label = "Y"; 
                    }
                    else
                        tail_label = "N";

                    head_label = edge_label;
                }
                else if (Is<NodeType::Softmax>(parent->data.node_type)){
                    // Each child supplies logits for one output class.
                    edge_label = label_with_weight(fmt::format("class {}", j));
                }
                else if (Is<NodeType::Ordimax>(parent->data.node_type)){
                    edge_label = label_with_weight(fmt::format("y > class {}", j));
                }
                else if (Is<NodeType::PointSum>(parent->data.node_type)){
                    edge_label = fmt::format("{} points", parent->data.point_coefficients.at(j));
                }
                else if (is_geq) {
                    // Use compact, uncolored comparison roles. A weighted
                    // operand keeps its weight as a separate edge label.
                    head_label = edge_label;
                    edge_label = j == 0 ? "L" : "R";
                }
                else if (iter.number_of_children() > 1
                         && Isnt<NodeType::Add, NodeType::Mul, NodeType::And,
                                 NodeType::Or, NodeType::Any, NodeType::All,
                                 NodeType::Equals, NodeType::Min, NodeType::Max,
                                 NodeType::Mean, NodeType::Median, NodeType::Prod,
                                 NodeType::Sum>(parent->data.node_type)) {
                    // Graph layout can reorder children. Label operand roles
                    // for every operator whose argument order may matter.
                    const string role = iter.number_of_children() == 2
                        ? (j == 0 ? "left" : "right")
                        : fmt::format("arg {}", j + 1);
                    edge_label = label_with_weight(role);
                }

                // drawing the edges
                string font_color = "";
                if (kid->data.weight_is_fixed && !is_geq
                    && Isnt<NodeType::Geq>(kid->data.node_type)) {
                    font_color = ", fontcolor=lightcoral";
                }

                if (use_head_tail_labels){
                    out += fmt::format("\"{}\" -> \"{}\" [headlabel=\"{}\",taillabel=\"{}\"{}];\n", 
                            parent_id,
                            kid_id,
                            head_label,
                            tail_label,
                            font_color
                            );
                }
                else if (is_geq && !head_label.empty()) {
                    out += fmt::format("\"{}\" -> \"{}\" [label=\"{}\", headlabel=\"{}\"];\n",
                            parent_id, kid_id, edge_label, head_label);
                }
                else{
                    out += fmt::format("\"{}\" -> \"{}\" [label=\"{}\"{}];\n", 
                            parent_id,
                            kid_id,
                            edge_label,
                            font_color
                            );
                }
                kid = kid->next_sibling;
            }
        
            // adding the offset as the last child
            if (Is<NodeType::OffsetSum>(parent->data.node_type)){
                // drawing the edge
                out += fmt::format("\"{}\" -> \"{}\" [label=\"\"];\n", 
                        parent_id,
                        parent_id+"Offset"
                        );
                        
                // drawing the node
                out += fmt::format("\"{}\" [label=\"{:.2f}\"{}];\n",
                        parent_id+"Offset",
                        parent->data.W,
                        node_style
                        ); 
            }
                 
            ++i;
        }

        out += "label=\"^ split feature fixed, * split threshold fixed\";\nlabelloc=bottom;\nfontsize=10;";
        out += "}\n";

        return out;
    }

    /// @brief turns program tree into a linear program. 
    /// @return a vector of nodes encoding the program in reverse polish notation
    vector<Node> linearize() const {
        vector<Node> linear_program;
        for (PostIter i = Tree.begin_post(); i != Tree.end_post(); ++i)
            linear_program.push_back(i.node->data);
        return linear_program;
    }
}; // Program
} // Brush

////////////////////////////////////////////////////////////////////////////////
// weight optimization
#include "optimizer/weight_optimizer.h"
// #include "../variation.h"
namespace Brush{

template<ProgramType PType>
void Program<PType>::fit_ordinal(const Dataset& d,
                                 const vector<float>& class_weights,
                                 int optimizer_max_iterations)
{
    WeightOptimizer().update_ordinal(Tree.begin().node, d, class_weights,
                                     optimizer_max_iterations, true);
}

template<ProgramType PType> 
void Program<PType>::update_weights(const Dataset& d,
                                    const vector<float>& class_weights,
                                    int optimizer_max_iterations)
{
    // Updates the weights within a tree. 
    // make an optimizer
    auto WO = WeightOptimizer(); 
    // get new weights from optimization.
    WO.update((*this), d, class_weights, optimizer_max_iterations);
};


////////////////////////////////////////////////////////////////////////////////
// serialization
// serialization for program
template<ProgramType PType>
void to_json(json &j, const Program<PType> &p)
{
    j = json{{"Tree",p.Tree}, {"is_fitted_", p.is_fitted_}}; 
}

template<ProgramType PType>
void from_json(const json &j, Program<PType>& p)
{
    j.at("Tree").get_to(p.Tree);
    j.at("is_fitted_").get_to(p.is_fitted_);
}

}//namespace Brush



#endif
