/* Brush
copyright 2020 William La Cava
license: GNU/GPL v3
*/

#ifndef Engine_H
#define Engine_H

#include "util/rnd.h"
#include "init.h"
#include "params.h"
#include "eval/evaluation.h"
#include "vary/variation.h"
#include "pop/population.h"
#include "pop/archive.h"
#include "selection/selection.h"
#include "util/csv.h"

#include "taskflow/taskflow.hpp"
#include <taskflow/algorithm/for_each.hpp>

namespace Brush
{

using namespace Pop;
using namespace Sel;
using namespace Eval;
using namespace Var;
using namespace nlohmann;

template <ProgramType T>
/**
 * @brief The `Engine` class represents the core engine of the brush library.
 * 
 * It encapsulates the functionality for training and predicting with programs
 * in a genetic programming framework. The `Engine` class manages the population
 * of programs, selection algorithms, evaluation code, variation operators, and
 * survival algorithms. It also provides methods for training the model, making
 * predictions, and accessing runtime statistics.
 * 
 * The `Engine` class is parameterized by the program type `T`, which determines
 * the type of programs that can be evolved and evaluated by the engine.
 */
class Engine{
public:
    Engine()
    {
        this->params = Parameters();
        this->ss = SearchSpace();
    };

    Engine(Parameters& p, SearchSpace& s)
    {
        this->params = p;
        this->ss = s;
        // TODO: make variation to have a default constructor
        // this->variator(Variation<T>(params, ss)) ;
    };
    
    ~Engine(){};

    // outputs a progress bar, filled according to @param percentage.
    void print_progress(float percentage, const string& batch_label = "");
    void calculate_stats();
    void print_stats(float fraction, const string& batch_label = "",
                     std::optional<double> estimated_remaining = std::nullopt,
                     unsigned stall_count = 0);

    // all hyperparameters are controlled by the parameter class. please refer to that to change something
    inline Parameters& get_params(){return params;}
    inline void set_params(Parameters& p){params=p;}

    inline SearchSpace& get_search_space() { return ss; }
    inline void set_search_space(SearchSpace& space) { ss = space; }

    inline bool get_is_fitted(){return is_fitted;}

    /// updates best score by searching in the population for the individual that best fits the given data
    bool update_best();

    Individual<T>& get_best_ind(){return best_ind;};  
    void set_best_ind(const Individual<T>& individual) { best_ind = individual; }
    
    Engine<T> &fit(Dataset& data) {
        run(data);
        return *this;
    };
    Engine<T> &fit(const Ref<const ArrayXXf>& X, const Ref<const ArrayXf>& y)
    {
        // The dataset constructor may shuffle its validation split. Seed before
        // constructing it so the native X/y entry point is reproducible too.
        r.set_seed(params.get_random_state());

        // Using constructor 2 to create the dataset
        Dataset d(X,y,params.feature_names,{},params.feature_types,
                params.classification,params.validation_size,
                params.batch_size, params.shuffle_split);

                return fit(d);
    };

    auto predict(const Dataset& data) { return this->best_ind.predict(data); };
    auto predict(const Ref<const ArrayXXf>& X)
    {
        Dataset d(X);
        return predict(d);
    };

    template <ProgramType P = T>
        requires((P == PT::BinaryClassifier) || (P == PT::MulticlassClassifier))
    auto predict_proba(const Dataset &d) { return this->best_ind.predict_proba(d); };
    template <ProgramType P = T>
        requires((P == PT::BinaryClassifier) || (P == PT::MulticlassClassifier))
    auto predict_proba(const Ref<const ArrayXXf>& X) 
    {
        Dataset d(X);
        return predict_proba(d);
    };

    ///return archive size
    int get_archive_size(){ return this->archive.individuals.size(); };

    ///return archive/population as strings
    vector<json> get_archive_as_json();
    vector<json> get_population_as_json();
    void set_population_from_json(vector<json> pop_vector);

    /// return archive/popularion as individuals ready to use
    vector<Individual<T>> get_archive();
    vector<Individual<T>> get_population();
    void set_population(vector<Individual<T>> pop_vector);
    void invalidate_population_fit();

    // locking and unlocking parts of the solutions
    void lock_nodes(int end_depth=0, bool keep_leaves_unlocked=true, bool keep_current_weights=false);

    // TODO: predict/predict_proba/archive with longitudinal data

    /// train the model
    void run(Dataset &d);
    
    Parameters params;  ///< hyperparameters of brush, which the user can interact
    SearchSpace ss;
    
    Individual<T> best_ind; ///< best individual found during training
    Archive<T> archive;     ///< pareto front archive
    Population<T> pop;      ///< population of programs

    bool is_fitted = false; ///< keeps track of whether fit was called
private:
    Selection<T>  selector;   ///< selection algorithm
    Evaluation<T> evaluator;  ///< evaluation code
    Selection<T>  survivor;   ///< survival algorithm
    
    Log_Stats stats; ///< runtime stats

    Timer timer; ///< start time of training

    /// summary statistics of a subset of the population (e.g. an island)
    struct PopSummary {
        unsigned n_individuals  = 0;
        float    best_score     = 0.0f; ///< best train loss
        float    best_score_v   = 0.0f; ///< best validation loss (may be another individual)
        float    med_score      = 0.0f;
        float    med_score_v    = 0.0f;
        unsigned med_size       = 0;
        unsigned med_complexity = 0;
        unsigned max_size       = 0;
        unsigned max_complexity = 0;
    };
    PopSummary summarize(const vector<size_t>& indices) const;

    // run logs, written when params.logfile is set
    string run_id;                          ///< identifies the rows of one call to fit
    Util::CsvWriter log_generations;        ///< <logfile>
    Util::CsvWriter log_islands;            ///< <logfile>_islands.csv
    Util::CsvWriter log_simplifications;    ///< <logfile>_simplifications.csv

    void open_logs();
    void log_stats(unsigned stall_count, const SimplificationRecords& simplifications);
    void log_simplification_records(const SimplificationRecords& simplifications);
    void close_logs();

    void init();

    /// set flag indicating whether fit has been called
    inline void set_is_fitted(bool f){is_fitted=f;}
};

// TODO: should I serialize data and search space as well?
// Only stuff to make new predictions should be serialized
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Engine<PT::Regressor>, params, best_ind, archive, pop, ss, is_fitted);
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Engine<PT::BinaryClassifier>, params, best_ind, archive, pop, ss, is_fitted);
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Engine<PT::MulticlassClassifier>, params, best_ind, archive, pop, ss, is_fitted);
NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Engine<PT::Representer>, params, best_ind, archive, pop, ss, is_fitted);

extern template class Engine<PT::Regressor>;
extern template class Engine<PT::BinaryClassifier>;
extern template class Engine<PT::MulticlassClassifier>;
extern template class Engine<PT::Representer>;

} // Brush
#endif
