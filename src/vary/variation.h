/* Brush

copyright 2020 William La Cava
license: GNU/GPL v3
*/
#ifndef VARIATION_H
#define VARIATION_H

#include "../ind/individual.h"

#include "../bandit/bandit.h"
#include "../bandit/bandit_operator.h"
#include "../bandit/dummy.h"

#include "../pop/population.h"
#include "../eval/evaluation.h"
#include "../simplification/constants.h"
#include "../simplification/inexact.h"

#include <map>
#include <optional>

using namespace Brush::Pop;
using namespace Brush::MAB;
using namespace Brush::Eval;
using namespace Brush::Simpl;

/**
 * @brief Namespace for variation functions like crossover and mutation. 
 * 
 */
namespace Brush {
namespace Var {

/*!
 * @class Variation
 * @brief Class representing the variation operators in Brush.
 * 
 * The Variation class is responsible for performing individual-level variations
 * and handling the variation of a population in Brush. It contains methods for
 * crossing individuals, mutating individuals, and varying a population.
 */
template<ProgramType T>
class Variation {
public:
    /**
     * @brief Default constructor.
     */
    Variation() = default;
    
    /**
     * @brief Constructor that initializes the Variation object with parameters and search space.
     * 
     * @param params The parameters for the variation operator.
     * @param ss The search space for the variation operator.
     */
    Variation(Parameters& params, SearchSpace& ss, Dataset &d)
        : parameters(params)
        , search_space(ss)
        , data(d)
    {
        init();
    };

    /**
     * @brief Destructor.
     */
    ~Variation() {};

    static string terminal_arm(const Node& node) {
        if (node.node_type == NodeType::Constant) {
            if (node.ret_type == DataType::ArrayI) return "Constant:ArrayI";
            if (node.ret_type == DataType::ArrayB) return "Constant:ArrayB";
        }
        return NodeTypeName.at(node.node_type) + ":" + node.get_feature();
    }

    /**
     * @brief Initializes the Variation object with parameters and search space.
     * 
     * @param params The parameters for the variation operator.
     * @param ss The search space for the variation operator.
     */
    void init(){
        // initializing variation bandit with the probabilities of non-null variation
        map<string, float> variation_probs;
        for (const auto& mutation : parameters.get_mutation_probs())
            // TODO: I need to figure out a better way of avoiding options that were not positive. Make sure that this does not break the code
            if (mutation.second > 0.0)
                variation_probs[mutation.first] = mutation.second;

        if (parameters.cx_prob > 0.0)
            variation_probs["cx"] = parameters.cx_prob;
        
        this->variation_bandit = Bandit(parameters.bandit, variation_probs);

        // TODO: should I set C parameter based on pop size or leave it fixed?
        // TODO: update string comparisons to use .compare method
        // if (parameters.bandit.compare("dynamic_thompson")==0)
        //     this->variation_bandit.pbandit.set_C(parameters.pop_size);

        // initializing one bandit for each terminal type
        for (const auto& entry : this->search_space.terminal_weights) {
            // entry is a tuple <dataType, vector<float>> where the vector is the weights
            
            // TODO: I dont think we need this find here
            if (terminal_bandits.find(entry.first) == terminal_bandits.end())
            {
                map<string, float> terminal_probs;
                for (int i = 0; i < entry.second.size(); i++)
                    // TODO: do not insert if coefficient is smaller than zero. Fix bandits to work with that
                    if (entry.second[i] > 0.0)
                    {
                        auto node_name = terminal_arm(search_space.terminal_map.at(entry.first).at(i));
                        terminal_probs[node_name] += entry.second[i];
                    }
                    
                if (terminal_probs.size()>0)
                    terminal_bandits[entry.first] = Bandit(parameters.bandit,
                                                                   terminal_probs);
            }
        }

        // one bandit for each return type. If we look at implementation of 
        // sample op, the thing that matters is the most nested probabilities, so we will
        // learn only that
        for (auto& [ret_type, arg_w_map]: search_space.node_map) 
        {
            // if (op_bandits.find(ret_type) == op_bandits.end())
            //     op_bandits.at(ret_type) = map<size_t, Bandit>();

            for (const auto& [args_type, node_map] : arg_w_map)
            {
                // if (op_bandits.at(ret_type).find(args_type) != op_bandits.at(ret_type).end())
                //     continue

                // TODO: this could be made much easier using user_ops
                map<string, float> node_probs;

                for (const auto& [node_type, node]: node_map)
                {
                    auto weight = search_space.node_map_weights.at(ret_type).at(args_type).at(node_type);
                    
                    if (weight > 0.0)
                    {
                        // Attempt to emplace; if the key exists, do nothing
                        auto [it, inserted] = node_probs.try_emplace(node.name, weight);

                        // If the key already existed, update its value
                        if (!inserted) {
                            it->second = weight;
                        }
                    }
                }

                if (node_probs.size() > 0)
                    op_bandits[ret_type][args_type] = Bandit(parameters.bandit,
                                                                     node_probs);
            }
        }

        // ensuring all terminals exists as a simplification option
        // Only initialize simplification tables if inexact_simplification is enabled
        if (parameters.inexact_simplification) {
            // All hashes must use the same rows and fit the simplifier's
            // 1000-row limit, including when training uses smaller batches.
            Dataset training = data.get_training_data();
            const auto count = std::min(1000, training.get_n_samples());
            vector<size_t> indices(training.get_n_samples());
            std::iota(indices.begin(), indices.end(), 0);
            if (indices.size() > static_cast<size_t>(count)) {
                r.shuffle(indices.begin(), indices.end());
                indices.resize(count);
            }
            simplification_data = training(indices);
            inexact_simplifier.init(256, *simplification_data, 1);
            for (const auto& entry : this->search_space.terminal_weights) {
                map<string, float> terminal_probs;
                for (int i = 0; i < entry.second.size(); i++)
                    if (entry.second[i] > 0.0)
                    {
                        Node node = search_space.terminal_map.at(entry.first).at(i);

                        tree<Node> dummy_tree;
                        dummy_tree.insert(dummy_tree.begin(), node);
                        auto it = dummy_tree.begin();
                        inexact_simplifier.index<T>(it, *simplification_data);
                    }
            }
        }
    };

    /**
     * @brief Performs croearch_spaceover operation on two individuals.
     * 
     * @param mom The first parent individual.
     * @param dad The second parent individual.
     * @return An optional containing the offspring individual if the crossover 
     * is successful, or an empty optional otherwise.
     */
    std::optional<Individual<T>> cross(
        const Individual<T>& mom, const Individual<T>& dad);

    /**
     * @brief Performs mutation operation on an individual.
     * 
     * @param parent The parent individual.
     * @return An optional containing the mutated individual if the mutation is
     * successful, or an empty optional otherwise.
     */
    std::optional<Individual<T>> mutate(
        const Individual<T>& parent, string choice="");

    /**
     * @brief Handles variation of a population.
     * 
     * @param pop The population to be varied.
     * @param island The island index.
     * @param parents The indices of the parent individuals.
     * @param p The parameters for the variation operator.
     */
    void vary(Population<T>& pop, int island, const vector<size_t>& parents);

    /**
     * Updates the probability distribution sampling for variation and nodes based on the given rewards.
     *
     * @param pop The population to update the selection strategy for.
     * @param rewards The rewards obtained from the evaluation of individuals.
     */
    void update_ss();

    void reward_variation(const string& choice, const Individual<T>& ind, float reward)
    {
        if (choice.empty())
            return;
        const bool succeeded = ind.get_variation() == choice;
        variation_bandit.update(choice, succeeded ? reward : 0.0f);
        if (!succeeded)
            return;
        for (const auto& node : ind.get_sampled_nodes()) {
            if (node.get_arg_count() == 0) {
                auto it = terminal_bandits.find(node.get_ret_type());
                if (it != terminal_bandits.end())
                    it->second.update(terminal_arm(node), reward);
            } else {
                auto ret = op_bandits.find(node.get_ret_type());
                if (ret != op_bandits.end()) {
                    size_t signature = node.args_type();
                    
                    if (Is<NodeType::Any, NodeType::All>(node.node_type) && node.get_arg_count() > 5)
                        signature = Signature<ArrayXb(ArrayXb, ArrayXb)>::hash();

                    auto args = ret->second.find(signature);

                    if (args != ret->second.end())
                        args->second.update(node.name, reward);
                }
            }
        }
    }

    /// Apply the configured simplifiers to an already fitted expression.
    void simplify_individual(Individual<T>& ind, const Dataset& score_data,
                             bool do_simplification)
    {
        SimplificationRecords records;
        SimplificationRecords* records_ptr = parameters.logfile.empty() ? nullptr : &records;
        if (parameters.constants_simplification && do_simplification)
            constants_simplifier.simplify_tree<T>(ind.program, search_space,
                                                  score_data.get_training_data(), records_ptr);
        if (parameters.inexact_simplification) {
            if (do_simplification)
                inexact_simplifier.simplify_tree<T>(ind.program, search_space,
                                                   *simplification_data, records_ptr);
            else
                inexact_simplifier.analyze_tree<T>(ind.program, search_space,
                                                  *simplification_data);
        }
        for (auto& rec : records) {
            rec.generation = parameters.current_gen;
            rec.individual_id = ind.get_id();
            simplification_records.push_back(std::move(rec));
        }
    }

    /**
     * @brief Varies a population and updates the selection strategy based on rewards.
     * 
     * This function performs variation on a population, calculates rewards, and updates
     * the selection strategy based on the obtained rewards.
     * 
     * @param pop The population to be varied and updated.
     * @param island The island index.
     * @param parents The indices of the parent individuals.
     */
    void vary_and_update(Population<T>& pop, int island, const vector<size_t>& parents,
                         const Dataset& data, Evaluation<T>& evaluator, bool do_simplification,
                         Dataset* validation_data=nullptr) {

        // TODO: move implementation to cpp file and keep only declarations here
        // TODO: rewrite this entire function to avoid repetition (this is a frankenstein)
        auto indices = pop.get_island_indexes(island);

        vector<std::shared_ptr<Individual<T>>> aux_individuals;
        for (unsigned i = 0; i < indices.size(); ++i)
        {
            if (pop.individuals.at(indices.at(i)) != nullptr)
            {
                continue; // skipping if it is an individual --- we just want to fill invalid positions
            }

            // pass check for children undergoing variation     
            std::optional<Individual<T>> opt = std::nullopt; // new individual  
                
            // TODO: should this be randomly selected, or should I use each parent sequentially?
            // auto idx = *r.select_randomly(parents.begin(), parents.end());
            auto idx = parents.at(i % parents.size()); // use modulo to cycle through parents
            
            const Individual<T>& mom = pop[idx];

            // if we got here, then the individual is not fully locked and we can proceed with mutation
            vector<Individual<T>> ind_parents = {mom};
            string choice;
            
            // this assumes that islands do not share indexes before doing variation
            unsigned id = parameters.current_gen * parameters.pop_size + indices.at(i);

            Individual<T> ind; // the new individual

            // fully locked individuals should not be replaced by random ones. returning
            // a copy
            if (std::all_of(mom.program.Tree.begin(), mom.program.Tree.end(),
                [](const auto& n) { return n.get_prob_change()<=0.0; }))
            {
                // Notice that if everything is locked then the entire population
                // may be replaced (if the new random individuals dominates the old
                // fixed ones). below we force to repeat individuals
                ind = Individual<T>();
                ind.init(search_space, parameters);

                // Keep the fitted program when variation cannot change it.
                Program<T> copy(mom.program);
                ind.program = copy;
                ind.set_is_fitted(mom.get_is_fitted());
                ind.variation = "clone";
            }
            else
            {
                choice = this->variation_bandit.choose();
                
                if (choice.compare("cx") == 0)
                {
                    // const Individual<T>& dad = pop[
                    //     *r.select_randomly(parents.begin(), parents.end())];
                    const Individual<T>& dad = pop[parents.at((i+1) % parents.size())]; // use modulo to cycle through parents

                    opt = cross(mom, dad);
                    ind_parents.push_back(dad);
                }
                else
                {
                    opt = mutate(mom, choice);  
                }

                if (opt) // variation worked, lets keep this
                {
                    ind = opt.value();
                    ind.set_parents(ind_parents);
                }
                else {  // no optional value was returned. creating a new random individual
                    ind = Individual<T>();
                    ind.init(search_space, parameters);

                    // creates a new random individual
                    // ind.init(search_space, parameters);
                    // ind.variation = "born";
                    // ---------------------------------------------------------------

                    // instead of creating something new (code above), I will apply
                    // subtree mutation, so we can still have the fixed part of programs
                    int tries = 0;
                    while (tries++<=3 && !opt) { // try subtree mutation a few times before giving up
                        opt = this->mutate(mom, "subtree");
                    }

                    // it is very unlikely that subtree will fail, but in case it does, then
                    // we set variation to be a clone so we know it happened
                    if (opt) {
                        ind = opt.value();
                        ind.set_parents(ind_parents);
                        ind.variation = "subtree";
                    } else {
                        // fallback: mark as a subtree attempt that failed to produce a new individual
                        Program<T> copy(mom.program);
                        ind.program = copy;
                        ind.set_is_fitted(mom.get_is_fitted());
                        ind.variation = "clone";
                    }
                }
            }
            
            // for debugging
            // cout << "tried " << choice << ", got " << ind.variation << endl;
            // cout << "mom  : " << mom.program.get_model() << endl;
            // cout << "child: " << ind.program.get_model() << endl;

            // ind.set_objectives(mom.get_objectives()); // it will have an invalid fitness

            ind.set_id(id);
            ind.fitness.set_loss(mom.fitness.get_loss());
            ind.fitness.set_loss_v(mom.fitness.get_loss_v());
            ind.fitness.set_size(mom.fitness.get_size());
            ind.fitness.set_complexity(mom.fitness.get_complexity());
            ind.fitness.set_linear_complexity(mom.fitness.get_linear_complexity());
            ind.fitness.set_depth(mom.fitness.get_depth());

            
            assert(ind.program.size() > 0);
            assert(ind.fitness.valid() == false);

            if (!ind.get_is_fitted() || !ind.program.is_fitted_) {
                ind.program.fit(data.get_training_data(), parameters.class_weights,
                                parameters.optimizer_max_iterations);
                ind.set_is_fitted(true);
            }

            // Simplify constants first, then look for inexact replacements.
            simplify_individual(ind, data, do_simplification);
        
            evaluator.assign_fit(ind, data, parameters, false, validation_data);
            
            // vector<float> deltas(ind.get_objectives().size(), 0.0f);
            vector<float> deltas;

            float delta  = 0.0f;
            float weight = 0.0f;

            for (const auto& obj : ind.get_objectives())
            {   
                // some objectives are unsigned int, which can have weird values if we
                // do subtractions. Instead, for these cases, we calculate a placeholder
                // value indicating only if it was greater or not, so we can deal with 
                // this issue.

                if (obj.compare(parameters.scorer) == 0) {
                    delta = ind.fitness.get_loss() - ind.fitness.get_prev_loss();
                }
                else if (obj.compare("complexity") == 0) {
                    delta = ind.fitness.get_complexity() > ind.fitness.get_prev_complexity() ? 1.0 : -1.0 ;
                }
                else if (obj.compare("linear_complexity") == 0) {
                    delta = ind.fitness.get_linear_complexity() > ind.fitness.get_prev_linear_complexity() ? 1.0 : -1.0;
                }
                else if (obj.compare("size") == 0) {
                    delta = ind.fitness.get_size() > ind.fitness.get_prev_size() ? 1.0 : -1.0;
                }
                else if (obj.compare("depth") == 0) {
                    delta = ind.fitness.get_depth() > ind.fitness.get_prev_depth() ? 1.0 : -1.0;
                }
                else {
                    HANDLE_ERROR_THROW(obj + " is not a known objective");
                }

                auto it = Individual<T>::weightsMap.find(obj);
                if (it == Individual<T>::weightsMap.end()) {
                    HANDLE_ERROR_THROW("Weight not found for objective: " + obj);
                }

                weight = it->second;
                float weighted_delta = delta * weight;
                deltas.push_back(weighted_delta);
            }

            bool allPositive = true;
            bool allNegative = true;
            for (float d : deltas) {
                if (d < 0)
                    allPositive = false;
                if (d > 0)
                    allNegative = false;
            }

            float r = 0.0;
            if (allPositive && !allNegative)
                r = 1.0;

            reward_variation(choice, ind, r);
            
            // aux_individuals.push_back(std::make_shared<Individual<T>>(ind));
            pop.individuals.at(indices.at(i)) = std::make_shared<Individual<T>>(ind);

        }
        
        // updating the population with the new individual
        // int aux_index = 0;
        // for (unsigned i = 0; i < indices.size(); ++i)
        // {
        //     if (pop.individuals.at(indices.at(i)) != nullptr)
        //     {
        //         // the nullptrs should be at the end of the vector
        //        pop.individuals.at(indices.at(i)) = aux_individuals.at(aux_index);
        //        aux_index++;
        //     }
        // }
    }
    
    // these functions below will extract context and use it to choose the nodes to replace
    // bandit_sample_terminal
    std::optional<Node> bandit_sample_terminal(DataType R)
    {
        if (terminal_bandits.find(R) == terminal_bandits.end()) {

            return std::nullopt;
        }

        auto& bandit = terminal_bandits.at(R);
        string terminal_name = bandit.choose();

        vector<Node> matches;
        vector<float> weights;
        const auto& nodes = search_space.terminal_map.at(R);
        const auto& node_weights = search_space.terminal_weights.at(R);
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (terminal_arm(nodes[i]) == terminal_name && node_weights[i] > 0.0f) {
                matches.push_back(nodes[i]);
                weights.push_back(node_weights[i]);
            }
        }
        if (matches.empty())
            return std::nullopt;
        return *r.select_randomly(matches.begin(), matches.end(), weights.begin(), weights.end());
    };

    // bandit_get_node_like
    std::optional<Node> bandit_get_node_like(Node node)
    {
        // TODO: use search_space.terminal_types here (and in search_space get_node_like as well)
        if (Is<NodeType::Terminal, NodeType::Constant, NodeType::MeanLabel>(node.node_type)){

            return bandit_sample_terminal(node.ret_type);
        }

        const bool large_group = Is<NodeType::Any, NodeType::All>(node.node_type)
                              && node.get_arg_count() > 5;

        const size_t signature = large_group
            ? Signature<ArrayXb(ArrayXb, ArrayXb)>::hash() : node.args_type();

        if (op_bandits.find(node.ret_type) == op_bandits.end()) {

            return std::nullopt;
        }
        if (op_bandits.at(node.ret_type).find(signature) == op_bandits.at(node.ret_type).end()) {

            return std::nullopt;
        }

        auto& bandit = op_bandits[node.ret_type][signature];
        string node_name = bandit.choose();

        auto entries = search_space.node_map[node.ret_type][signature];

        for (const auto& [node_type, node_value]: entries)
        {
            if (node_value.name == node_name) {
                if (large_group) {
                    if (!Is<NodeType::Any, NodeType::All>(node_value.node_type))
                        return std::nullopt;

                    Node replacement = node_value;
                    replacement.set_boolean_group_arity(node.get_arg_count());

                    return replacement;
                }
                return node_value;
            }
        }

        return std::nullopt;
    };

    // bandit_sample_op_with_arg
    std::optional<Node> bandit_sample_op_with_arg(DataType ret, DataType arg, int max_args=0)
    {
        auto args_map = search_space.node_map.at(ret);
        vector<size_t> matches;
        vector<float> weights;

        for (const auto& [args_type, name_map]: args_map) {
            for (const auto& [name, node]: name_map) {
                auto node_arg_types = node.get_arg_types();
                
                auto within_size_limit = !(max_args) || (node.get_arg_count() <= max_args);
                
                if (in(node_arg_types, arg)
                && within_size_limit 
                && search_space.node_map_weights.at(ret).at(args_type).at(name) > 0.0f ) {
                    // if it can be sampled
                    matches.push_back(node.args_type());
                }
            }
        }

        if (matches.size()==0)
            return std::nullopt;

        // we randomly select args type. This is what determines which bandit to use
        auto args_type = *r.select_randomly(matches.begin(), 
                                            matches.end() );
        auto& bandit = op_bandits[ret][args_type];
        string node_name = bandit.choose();

        // TODO: this could be more efficient
        auto entries = search_space.node_map[ret][args_type];
        for (const auto& [node_type, node_value]: entries)
        {
            if (node_value.name == node_name) {
                return node_value;
            }
        }

        return std::nullopt;
    };

    // bandit_sample_op
    std::optional<Node> bandit_sample_op(DataType ret)
    {
        if (search_space.node_map.find(ret) == search_space.node_map.end())
            return std::nullopt;

        // any bandit to do the job
        auto& [args_type, bandit] = *r.select_randomly(op_bandits[ret].begin(), 
                                                       op_bandits[ret].end() );

        string node_name = bandit.choose();

        auto entries = search_space.node_map[ret][args_type];
        for (const auto& [node_type, node_value]: entries)
        {
            if (node_value.name == node_name) {
                return node_value;
            }
        }

        return std::nullopt;
    };

    inline void log_simplification_table(Util::CsvWriter& log, const string& run_id) {
        inexact_simplifier.log_simplification_table(log, run_id);
    };

    /// returns the simplifications performed since the last call, and clears them.
    /// Records are only collected when `parameters.logfile` is set.
    inline SimplificationRecords pop_simplification_records() {
        SimplificationRecords out;
        out.swap(simplification_records);
        return out;
    };

    // bandit_sample_subtree // TODO: should I implement this? (its going to be hard).
    // without this one being performed directly by the bandits, we then rely on
    // the sampled probabilities we update after every generation. Since there are lots
    // of samplings, I think it is ok to not update them and just use the distribution they learned.

    // they need to be references because we are going to modify them
    SearchSpace search_space; // The search space for the variation operator.
    Dataset& data;             // the data used to extract context and evaluate the models
    Parameters parameters;    // The parameters for the variation operator
private:
    // bandits will internaly work as an interface between variation and its searchspace.
    // they will sample from the SS (instead of letting the search space do it directly),
    // and also propagate what they learn back to the search space at the end of the execution.
    Bandit variation_bandit;
    map<DataType, Bandit> terminal_bandits; 
    map<DataType, map<size_t, Bandit>> op_bandits;  
    
    // simplification methods
    Constants_simplifier constants_simplifier; 
    Inexact_simplifier inexact_simplifier;
    std::optional<Dataset> simplification_data;
    SimplificationRecords simplification_records; ///< replacements not yet logged
};

class MutationBase {    
public:
    using Iter = tree<Node>::pre_order_iterator;

    template<Brush::ProgramType T>
    static auto find_spots(Program<T>& program, Variation<T>& variator,
                            const Parameters& params)
    {
        vector<float> weights(program.Tree.size());

        // by default, mutation can happen anywhere, based on node weights
        std::transform(program.Tree.begin(), program.Tree.end(), weights.begin(),
                       [&](const auto& n){ return n.get_prob_change();});
        
        // Must have same size as tree, even if all weights <= 0.0
        return weights;
    }

    template<Brush::ProgramType T>
    static auto mutate(Program<T>& program, Iter spot, Variation<T>& variator,
                            const Parameters& params);
};

extern template class Variation<PT::Regressor>;
extern template class Variation<PT::BinaryClassifier>;
extern template class Variation<PT::MulticlassClassifier>;
extern template class Variation<PT::Representer>;

} //namespace Var
} //namespace Brush
#endif
