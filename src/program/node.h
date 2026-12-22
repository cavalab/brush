/* Brush
copyright 2020 William La Cava
license: GNU/GPL v3

Node class design heavily inspired by Operon, (c) Heal Research
https://github.com/heal-research/operon/
*/

#ifndef NODE_H
#define NODE_H

#include "../data/data.h"
#include "nodetype.h"
#include "../util/utils.h"
#include <iostream>
// #include "nodes/base.h"
// #include "nodes/dx.h"
// #include "nodes/split.h"
// #include "nodes/terminal.h"
////////////////////////////////////////////////////////////////////////////////

/*
Node overhaul:

- Incorporating new design principles, learning much from operon:
    - make Node trivial, so that it is easily copied around. 
    - use Enums and maps to define node information. This kind of abandons the 
      object oriented approach taken thus far, but it should make extensibility 
      easier and performance better in the long run. 
    - Leverage ceres for parameter optimization. No more defining analytical 
      derivatives for every function. Let ceres do that. 
        - sidenote: not sure ceres can handle the data flow of split nodes. 
          need to figure out. 
        - this also suggests turning TimeSeries back into EigenSparse matrices.
    - forget all the runtime node generation. It saves space at the cost of 
      unclear code. I might as well just define all the nodes that are available, 
      plainly. At run-time this will be faster. 
    - keep an eye towards extensibility by defining a custom node registration 
      function that works.
*/

using Brush::DataType;
using Brush::Data::Dataset;

namespace Brush{

template <DataType... T>
inline auto Isnt(DataType dt) -> bool { return !((dt == T) || ...); }

template<DataType DT>
inline auto IsWeighable() noexcept -> bool { 
        return Isnt<DataType::ArrayB,
                    DataType::ArrayI,
                    DataType::MatrixB,
                    DataType::MatrixI,
                    DataType::TimeSeriesB,
                    DataType::TimeSeriesI,
                    DataType::ArrayBJet,
                    DataType::ArrayIJet,
                    DataType::MatrixBJet,
                    DataType::MatrixIJet,
                    DataType::TimeSeriesBJet,
                    DataType::TimeSeriesIJet
                    >(DT);                
}
inline auto IsWeighable(DataType dt) noexcept -> bool { 
        return Isnt<DataType::ArrayB,
                    DataType::ArrayI,
                    DataType::MatrixB,
                    DataType::MatrixI,
                    DataType::TimeSeriesB,
                    DataType::TimeSeriesI,
                    DataType::ArrayBJet,
                    DataType::ArrayIJet,
                    DataType::MatrixBJet,
                    DataType::MatrixIJet,
                    DataType::TimeSeriesBJet,
                    DataType::TimeSeriesIJet
                    >(dt);                
}

struct uint32_vector_hasher {
    std::size_t operator()(std::vector<uint32_t> const& vec) const {
      std::size_t seed = vec.size();
      for(auto& i : vec) {
        seed ^= i + 0x9e3779b9 + (seed << 6) + (seed >> 2);
      }
      return seed;
    }
    std::size_t operator()(std::vector<Brush::DataType> const& vec) const {
      std::size_t seed = vec.size();
      for(auto& i : vec) {
        seed ^= uint32_t(i) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
      }
      return seed;
    }
};

/**
 * @brief class holding the data for a node in a tree.
 * 
 */
struct Node {

    /// full name of the node, with types
    string name;
    /// @brief the node type
    NodeType node_type;

    /// @brief return data type
    DataType ret_type;
    /// @brief argument data types
    std::vector<DataType> arg_types;
    /// @brief a hash of the signature
    std::size_t sig_hash;
    /// @brief a hash of the dual of the signature (for NLS)
    std::size_t sig_dual_hash;

    // TODO: node_is_fixed, weight_is_fixed, and is_weighted accessed via getters/setters

    // The three flags below will help determine how to handle the node during mutation,
    // and can also be changed by the locking mechanism. prob_change is user-defined and
    // also interact with the flags

    /// @brief whether the node is replaceable. Weights are still optimized.
    bool node_is_fixed;
    /// @brief whether the weight should be kept during variation. Notice that weight_is_fixed alows us to fix the weight of certain nodes.
    bool weight_is_fixed;
    /// @brief whether this node is weighted (ignored in nodes that must have weights, such as meanLabel, constants, splits)
    bool is_weighted;
    /// @brief chance of node being selected for variation. This will take into account if the node is fixed, but not the weight
    /// (a fixed weight just gets propagated). Can be affected by node_is_fixed. should not be accessed directly.
    float prob_change; 

    /// @brief the weights of the node. also used for splitting thresholds.
    float W; 
    
    /// whether to center the operator in pretty printing
    // Retained for backwards-compatible program JSON. This has not being implemented yet
    // While doing some random_state tests, i realized that this feature was being set to true sometimes, undesirable. So we make sure to initialize it as false always
    bool center_op = false;
    
    // /// @brief a node hash / unique ID for the node, except weights
    // size_t node_hash; 
    /// @brief tuple type for hashing
    using HashTuple = std::tuple< 
        UnderlyingNodeType,     // node type
        size_t,                 // sig_hash
        bool,                   // is_weighted
        string,                 // feature
        bool,                   // node_is_fixed
        bool,                   // weight_is_fixed
        int                     // rounded W
        // float                   // prob_change
    >;

    // Node(){init();}; 
    Node() = default;

    /// @brief Constructor used by search space 
    /// @tparam S signature 
    /// @param type node type
    /// @param feature_name name of the terminal 
    /// @param signature signature 
    template<typename S>
    explicit Node(NodeType type, S signature, bool weighted=false, string feature_name="") noexcept
        : node_type(type)
        , name(NodeTypeName[type])
        , ret_type(S::get_ret_type())
        , arg_types(S::get_arg_types())
        , sig_hash(S::hash())
        , sig_dual_hash(S::Dual::hash())
        , is_weighted(weighted)
        , feature(feature_name)
    {
        init();
    }

    template<typename S>
    void set_signature()
    {
        ret_type = S::get_ret_type();
        arg_types = S::get_arg_types(); 
        sig_hash = S::hash();
        sig_dual_hash = S::Dual::hash();
        // set_node_hash();
    }

    void set_boolean_group_arity(size_t arity)
    {
        if (node_type != NodeType::Any && node_type != NodeType::All)
            HANDLE_ERROR_THROW("Only Any and All have Boolean group arity");
        switch (arity) {
            case 2: set_signature<NarySignature_t<ArrayXb, ArrayXb, 2>>(); break;
            case 3: set_signature<NarySignature_t<ArrayXb, ArrayXb, 3>>(); break;
            case 4: set_signature<NarySignature_t<ArrayXb, ArrayXb, 4>>(); break;
            case 5: set_signature<NarySignature_t<ArrayXb, ArrayXb, 5>>(); break;
            default:
                if (arity < 2 || arity > MAX_BOOLEAN_GROUP_ARGS)
                    HANDLE_ERROR_THROW("Any and All require between 2 and 64 arguments");
                ret_type = DataType::ArrayB;
                arg_types.assign(arity, DataType::ArrayB);
                sig_hash = boolean_group_signature_hash(arity, false);
                sig_dual_hash = boolean_group_signature_hash(arity, true);
        }
    }

    void set_point_sum_arity(size_t arity)
    {
        if (node_type != NodeType::PointSum || arity < 1 || arity > MAX_POINT_SUM_ARGS)
            HANDLE_ERROR_THROW("PointSum requires between 1 and 64 Boolean arguments");
        ret_type = DataType::ArrayF;
        arg_types.assign(arity, DataType::ArrayB);
        sig_hash = point_sum_signature_hash(arity, false);
        sig_dual_hash = point_sum_signature_hash(arity, true);
        point_coefficients.resize(arity, 1);
    }

    void init(){
        center_op = false;

        // starting weights with neutral element of the operation. offsetsum
        // is the only node that does not multiply the weight --- instead, it adds it,
        // so we need to handle it differently
        W = (node_type == NodeType::OffsetSum) ? 0.0 : 1.0;

        // set_node_hash();

        // everything is unlocked. Special nodes (like the logistic root)
        // should be fixed during its creation (check `vary` source code)
        node_is_fixed=false;
        weight_is_fixed=false;

        set_prob_change(1.0);

        // TODO: confirm that this is really necessary (intializing this variable) and transform this line into a ternary if so
        // cant weight an boolean terminal
        this->is_weighted = IsWeighable(this->ret_type);
    }

    /// @brief gets a string version of the node for printing.
    /// @param include_weight whether to include the node's weight in the output. Multiplications by one are omitted.
    /// @return string version of the node.
    string get_name(bool include_weight=true) const noexcept; 
    string get_model(const vector<string>&) const noexcept; 

    // get return type and argument types. 
    inline DataType get_ret_type() const { return ret_type; }; 
    inline std::size_t args_type() const { return sig_hash; };
    inline auto get_arg_types() const { return arg_types; };
    inline size_t get_arg_count() const { return arg_types.size(); };

    // void set_node_hash(){
    //     node_hash = std::hash<HashTuple>{}(HashTuple{
    //             NodeTypes::GetIndex(node_type),
    //             sig_hash,
    //             is_weighted,
    //             feature,
    //             fixed,
    //             W,
    //             prob_change
    //     });
    //     // fmt::print("nodetype:{}; hash tuple:{}; node_hash={}\n", node_type, tmp, node_hash);
    // }
    size_t get_node_hash(bool include_const=true) const {
        // we ignore the constant only on simplification, because it will be tuned anyways

        auto hash = std::hash<HashTuple>{}(HashTuple{
                NodeTypes::GetIndex(node_type),
                sig_hash,
                get_is_weighted(),
                feature,
                node_is_fixed,
                weight_is_fixed,
                // include weights only if we want exact matches.
                // but we will indicate that constants are on using get is weighted,
                // just so we differentiate whether the weight exists or is ignored
                include_const ? int(W * 100) : (get_is_weighted() ? 1 : 0)
        });
        for (int category : split_categories)
            hash ^= std::hash<int>{}(category) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        if (node_type == NodeType::PointSum) {
            // Point coefficients affect semantics even when float constants
            // are ignored by the simplifier.
            hash ^= std::hash<int>{}(point_bias) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
            for (int coefficient : point_coefficients)
                hash ^= std::hash<int>{}(coefficient) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        }
        return hash;
    }
    ////////////////////////////////////////////////////////////////////////////////
    //comparison operators
    inline auto operator==(const Node& rhs) const noexcept -> bool
    {
        // obs: this is declared as a member operator, so the lhs is implicit.
        // If i were to declare this outsize class definition, then I would have
        // to include lhs in the function signature
        
        /* return CalculatedHashValue == rhs.CalculatedHashValue; */
        return get_node_hash() == rhs.get_node_hash();
        /* return (*this) == rhs; */
    }

    inline auto operator!=(const Node& rhs) const noexcept -> bool
    {
        return !((*this) == rhs);
    }

    inline auto operator<(const Node& rhs) const noexcept -> bool
    {
        /* return std::tie(HashValue, CalculatedHashValue) < std::tie(rhs.HashValue, rhs.CalculatedHashValue); */
        return get_node_hash() < rhs.get_node_hash(); 
        return (*this) < rhs;
    }

    inline auto operator<=(const Node& rhs) const noexcept -> bool
    {
        return ((*this) == rhs || (*this) < rhs);
    }

    inline auto operator>(const Node& rhs) const noexcept -> bool
    {
        return !((*this) <= rhs);
    }

    inline auto operator>=(const Node& rhs) const noexcept -> bool
    {
        return !((*this) < rhs);
    }

    ////////////////////////////////////////////////////////////////////////////////
    // getters and setters
    //TODO revisit
    float get_prob_change() const { return node_is_fixed ? 0.0 : this->prob_change;};
    void set_prob_change(float w){ this->prob_change = w;};
    float get_prob_keep() const { return node_is_fixed ? 1.0 : 1.0-this->prob_change;};

    inline void set_feature(string f){ feature = f; };
    inline string get_feature() const { return feature; };
    
    inline void set_feature_type(DataType ft){ this->feature_type = ft; };
    inline DataType get_feature_type() const { return this->feature_type; };

    inline void set_keep_split_feature(bool keep){ this->keep_split_feature = keep; };
    inline bool get_keep_split_feature() const { return this->keep_split_feature; };

    // Some types does not support weights, so we completely ignore the weights
    // if is not weighable
    inline bool get_is_weighted() const {
        if (IsWeighable(this->ret_type)) 
            return this->is_weighted;
        return false;
    };
    inline void set_is_weighted(bool is_weighted){
        if (IsWeighable(this->ret_type)) 
            this->is_weighted = is_weighted;
    };

    // private:
    /// @brief feature name for terminals or splitting nodes
    string feature; 
    
    /// @brief feature type for terminals or splitting nodes
    DataType feature_type = DataType::ArrayF; 

    // For categorical SplitBest nodes, the values routed to the first branch.
    // Empty preserves the historical single-category threshold representation.
    vector<int> split_categories;

    // Discrete score parameters are deliberately separate from the floating
    // point optimizer's W. Coefficients correspond to children in order.
    vector<int> point_coefficients;
    int point_bias = 0;
    int point_max_abs = 5;

    /// @brief fix the SplitBest feature when the node is fixed
    bool keep_split_feature = false; // TODO: unittests for keep_split_feature
};

template <NodeType... T>
inline auto Is(NodeType nt) -> bool { return ((nt == T) || ...); }

template <NodeType... T>
inline auto Isnt(NodeType nt) -> bool { return !((nt == T) || ...); }

// TODO: I think there are places where I can replace some logic with IsLeaf --> Check that.
// TODO: create IsConstant, and add Constant and MeanLabel to it.
inline auto IsLeaf(NodeType nt) noexcept -> bool { 
    return Is<NodeType::Constant, NodeType::Terminal, NodeType::MeanLabel>(nt); 
}

inline auto IsCommutative(NodeType nt) noexcept -> bool { 
    return Is<NodeType::Add,
              NodeType::Mul,
              NodeType::Min,
              NodeType::Max,
              NodeType::And, 
              NodeType::Or,
              NodeType::Any,
              NodeType::All
              >(nt); 
}

inline auto IsDifferentiable(NodeType nt) noexcept -> bool { 
    return Isnt<
                NodeType::Ceil,
                NodeType::Floor,
                NodeType::Before,       
                NodeType::After,          
                NodeType::During,
                NodeType::Count,
                NodeType::PointSum,
                NodeType::And, 
                NodeType::Or,
                NodeType::Any,
                NodeType::All,
                NodeType::Not // TODO: should I include OffsetSum here? If I do so, then I should change the logic in the optimizer to not optimize the weight of OffsetSum nodes.
                >(nt);                
}
template<NodeType NT>
inline auto IsWeighable() noexcept -> bool { 
        return Isnt<
                    NodeType::Ceil,
                    NodeType::Floor,
                    NodeType::Before,       
                    NodeType::After,          
                    NodeType::During,
                    NodeType::Count,
                    NodeType::PointSum,
                    NodeType::SplitOn,
                    NodeType::SplitBest,
                    NodeType::And, 
                    NodeType::Or,
                    NodeType::Any,
                    NodeType::All,
                    NodeType::Not,
                    NodeType::MeanLabel
                    >(NT);                
}
inline auto IsWeighable(NodeType nt) noexcept -> bool { 
        return Isnt<
                    NodeType::Ceil,
                    NodeType::Floor,
                    NodeType::Before,       
                    NodeType::After,          
                    NodeType::During,
                    NodeType::Count,
                    NodeType::PointSum,
                    NodeType::SplitOn,
                    NodeType::SplitBest,
                    NodeType::And, 
                    NodeType::Or,
                    NodeType::Any,
                    NodeType::All,
                    NodeType::Not,
                    NodeType::MeanLabel
                    >(nt);                
}

// Keep parameter enumeration and evaluation in agreement. Constants always
// use their value; integer and boolean values are not optimized by Ceres.
inline bool HasOptimizableWeight(const Node& node) noexcept {
    if (node.weight_is_fixed || !IsWeighable(node.ret_type))
        return false;
    if (Is<NodeType::Constant>(node.node_type))
        return true;
    if (Is<NodeType::OffsetSum>(node.node_type))
        return node.get_is_weighted();
    return node.get_is_weighted() && IsWeighable(node.node_type);
}

ostream& operator<<(ostream& os, const Node& n);
ostream& operator<<(ostream& os, const NodeType& nt);

void from_json(const json &j, Node& p);
void to_json(json& j, const Node& p);
} // namespace Brush

// format overload for Nodes
template <> struct fmt::formatter<Brush::Node>: formatter<string_view> {
  // parse is inherited from formatter<string_view>.
  template <typename FormatContext>
  auto format(Brush::Node x, FormatContext& ctx) const {
    return formatter<string_view>::format(x.get_name(), ctx);
  }
};



#endif
