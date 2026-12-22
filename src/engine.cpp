#include "engine.h"
#include "util/progress.h"

#include <iostream>
#include <fstream>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <random>

namespace Brush{

using namespace Pop;
using namespace Sel;
using namespace Eval;
using namespace Var;
using namespace MAB;

namespace {
string batch_progress_label(const Dataset& training)
{
    const auto progress = training.get_batch_progress();
    if (!progress)
        return "";

    const auto width = std::to_string(progress->batches).size();
    return fmt::format("epoch {}, batch {:0{}}/{}", progress->epoch,
                       progress->batch, width, progress->batches);
}
}

/// @brief initialize Feat object for fitting.
template <ProgramType T>
void Engine<T>::init()
{
    r.set_seed(params.get_random_state());

    set_is_fitted(false);

    this->pop        = Population<T>();
    this->evaluator = Evaluation<T>();
    this->selector  = Selection<T>(params.sel, false);
    this->survivor  = Selection<T>(params.surv, true);

    this->archive.set_objectives(params.get_objectives());

    timer.Reset();

    // reset statistics
    this->stats = Log_Stats();
}

template <ProgramType T>
void Engine<T>::print_progress(float percentage, const string& batch_label)
{
    int val = (int) (percentage * 100);
    int lpad = (int) (percentage * PBWIDTH);
    int rpad = PBWIDTH - lpad;

    printf ("\rCompleted %3d%% [%.*s%*s]", val, lpad, PBSTR.c_str(), rpad, "");
    if (!batch_label.empty())
        printf(" (%s)", batch_label.c_str());
    printf("  ");
    
    fflush (stdout);
    
    if(val == 100)
        cout << "\n";
}


template <ProgramType T>
typename Engine<T>::PopSummary Engine<T>::summarize(const vector<size_t>& indices) const
{
    const size_t n = indices.size();

    ArrayXf scores(n);
    ArrayXf scores_v(n);
    ArrayXi sizes(n);
    ArrayXi complexities(n);

    int index = 0; // counter for population size of valid individuals 
    for (const size_t population_index : indices)
    {
        if (population_index >= this->pop.individuals.size()) {
            HANDLE_ERROR_THROW(
                "Invalid population index " + to_string(population_index)
                + " (individuals size=" + to_string(this->pop.individuals.size()) + ")");
        }

        const auto& p = this->pop.individuals.at(population_index);
        
        // Skip nullptr individuals (offspring slots not yet filled)
        if (!p)
            continue;

        float fitness_loss = 0.0f;
        float fitness_loss_v = 0.0f;
        unsigned individual_size = 0;
        unsigned individual_complexity = 0;

        // If the logger fails, it is easier to catch what have gone wrong
        try {
            fitness_loss = p->fitness.get_loss();
            fitness_loss_v = p->fitness.get_loss_v();
            individual_size = p->get_size();
            individual_complexity = p->get_complexity();

        } catch (const std::exception& e) {
            HANDLE_ERROR_THROW(
                "Failed to get fitness/size/complexity from individual at population index "
                + to_string(population_index) + ": " + e.what());

        } catch (...) {
            HANDLE_ERROR_THROW(
                "Failed to get fitness/size/complexity from individual at population index "
                + to_string(population_index) + ": unknown error");

        }

        if (!std::isfinite(fitness_loss) || !std::isfinite(fitness_loss_v)) {
            HANDLE_ERROR_THROW(
                "Invalid non-finite fitness values at population index "
                + to_string(population_index));
        }

        scores(index)       = fitness_loss;
        scores_v(index)     = fitness_loss_v;
        sizes(index)        = individual_size;
        complexities(index) = individual_complexity;
        ++index;
    }

    // index now contains the actual count of non-null individuals
    // Resize arrays to only include valid individuals
    scores.conservativeResize(index);
    scores_v.conservativeResize(index);
    sizes.conservativeResize(index);
    complexities.conservativeResize(index);

    PopSummary s;
    s.n_individuals = index;
    if (index == 0)
        return s;

    // Multiply by weight to make it a maximization problem.
    // Then, multiply again to get rid of signal
    float error_weight = Individual<T>::weightsMap[params.scorer];

    s.best_score     = (scores*error_weight).maxCoeff()*error_weight;
    s.best_score_v   = (scores_v*error_weight).maxCoeff()*error_weight;
    s.med_score      = median(scores);
    s.med_score_v    = median(scores_v);
    s.med_size       = median(sizes);
    s.med_complexity = median(complexities);
    s.max_size       = sizes.maxCoeff();
    s.max_complexity = complexities.maxCoeff();

    return s;
}

template <ProgramType T>
void Engine<T>::calculate_stats()
{
    if (params.num_islands < 0) {
        HANDLE_ERROR_THROW("Invalid params.num_islands: cannot be negative");
    }
    if (static_cast<size_t>(params.num_islands) > pop.island_indexes.size()) {
        HANDLE_ERROR_THROW(
            "params.num_islands is greater than pop.island_indexes size in calculate_stats");
    }

    vector<size_t> indices;
    for (int island=0; island<params.num_islands; ++island)
    {
        const auto& island_indices = pop.island_indexes.at(island);
        indices.insert(indices.end(), island_indices.begin(), island_indices.end());
    }

    PopSummary s = summarize(indices);

    // the best validation score is the one of the best individual, which is
    // not necessarily the smallest validation loss in the population
    float best_score_v = this->best_ind.fitness.get_loss_v();

    if (!std::isfinite(best_score_v)) {
        HANDLE_ERROR_THROW("Invalid non-finite validation loss in best_ind while calculating stats");
    }
    
    // update stats
    stats.update(params.current_gen,
                 timer.Elapsed().count(),
                 s.best_score,
                 best_score_v,
                 s.med_score,
                 s.med_score_v,
                 s.med_size,
                 s.med_complexity,
                 s.max_size,
                 s.max_complexity);
}

namespace {
    /// unique, human readable identifier for a run. It does not use Brush's
    /// random generator, so logging never changes the results of a seeded run.
    string make_run_id()
    {
        auto now = std::chrono::system_clock::now();
        std::time_t t = std::chrono::system_clock::to_time_t(now);
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            now.time_since_epoch()).count() % 1000;

        std::tm tm{};
        localtime_r(&t, &tm);

        std::random_device rd;
        char buf[48];
        std::snprintf(buf, sizeof(buf), "%04d%02d%02dT%02d%02d%02d.%03d-%04x",
            tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
            tm.tm_hour, tm.tm_min, tm.tm_sec, static_cast<int>(ms),
            static_cast<unsigned>(rd() & 0xffff));
        return buf;
    }
}

template <ProgramType T>
void Engine<T>::open_logs()
{
    run_id = make_run_id();

    // run metadata: one json object per line, one line per call to fit
    {
        std::ofstream runs(params.logfile + "_runs.jsonl", std::ofstream::app);
        if (!runs.is_open())
            HANDLE_ERROR_THROW("Failed to open logfile: " + params.logfile + "_runs.jsonl");

        json j;
        j["run_id"] = run_id;
        j["random_state"] = params.random_state;
        j["params"] = params;
        runs << j.dump() << "\n";
    }

    log_generations.open(params.logfile, {
        "run_id", "random_state", "generation", "time",
        "best_score", "best_score_val", "med_score", "med_score_val",
        "med_size", "med_complexity", "max_size", "max_complexity",
        "best_size", "best_complexity",
        "stall_count", "archive_size", "n_evaluations",
        "best_model"});

    log_islands.open(params.logfile + "_islands.csv", {
        "run_id", "generation", "island", "n_individuals",
        "best_score", "best_score_val", "med_score", "med_score_val",
        "med_size", "med_complexity", "max_size", "max_complexity"});

    log_simplifications.open(params.logfile + "_simplifications.csv", {
        "run_id", "generation", "individual_id", "simplifier", "ret_type",
        "original", "replacement", "distance"});
}

template <ProgramType T>
void Engine<T>::log_stats(unsigned stall_count, const SimplificationRecords& simplifications)
{
    using F = Util::CsvWriter;

    log_generations.write_row({
        run_id,
        F::field(params.random_state),
        F::field(params.current_gen),
        F::field(timer.Elapsed().count()),
        F::field(stats.best_score.back()),
        F::field(stats.best_score_v.back()),
        F::field(stats.med_score.back()),
        F::field(stats.med_score_v.back()),
        F::field(stats.med_size.back()),
        F::field(stats.med_complexity.back()),
        F::field(stats.max_size.back()),
        F::field(stats.max_complexity.back()),
        F::field(best_ind.get_size()),
        F::field(best_ind.get_complexity()),
        F::field(stall_count),
        F::field(archive.individuals.size()),
        F::field(evaluator.n_evaluations),
        best_ind.program.get_model()
    });

    for (int island = 0; island < params.num_islands; ++island)
    {
        PopSummary s = summarize(pop.get_island_indexes(island));
        log_islands.write_row({
            run_id,
            F::field(params.current_gen),
            F::field(island),
            F::field(s.n_individuals),
            F::field(s.best_score),
            F::field(s.best_score_v),
            F::field(s.med_score),
            F::field(s.med_score_v),
            F::field(s.med_size),
            F::field(s.med_complexity),
            F::field(s.max_size),
            F::field(s.max_complexity)
        });
    }

    log_simplification_records(simplifications);
}

template <ProgramType T>
void Engine<T>::log_simplification_records(const SimplificationRecords& simplifications)
{
    using F = Util::CsvWriter;
    for (const auto& rec : simplifications)
    {
        log_simplifications.write_row({
            run_id,
            F::field(rec.generation),
            F::field(rec.individual_id),
            rec.simplifier,
            rec.ret_type,
            rec.original,
            rec.replacement,
            F::field(rec.distance)
        });
    }
}

template <ProgramType T>
void Engine<T>::close_logs()
{
    log_generations.close();
    log_islands.close();
    log_simplifications.close();
}

template <ProgramType T>
void Engine<T>::print_stats(float fraction, const string& batch_label,
                            std::optional<double> estimated_remaining,
                            unsigned stall_count)
{
    const auto elapsed = Util::format_duration(timer.Elapsed().count());
    // progress bar
    string bar, space = "";                                 
    for (unsigned int i = 0; i<50; ++i)
    {
        if (i <= 50*fraction) bar += "/";
        else space += " ";
    }

    std::cout.precision(5);
    std::cout << std::scientific;
    
    if(params.max_time == -1) {
        std::cout << "Generation " << params.current_gen+1 << "/" 
            << params.max_gens;

        if (params.max_stall != 0)
            std::cout << " (stale " << stall_count << "/" << params.max_stall << ")";
    } else {
        std::cout << "Time elapsed " << elapsed
            << "/" << Util::format_duration(params.max_time)
            << " (Generation " << params.current_gen+1;
            
        if (params.max_stall != 0)
            std::cout << ", stale " << stall_count << "/" << params.max_stall;
        std::cout << ")";
    }
    std::cout << " [" + bar + space + "]";

    if (!batch_label.empty())
        std::cout << " (" << batch_label << ")";
    std::cout << "\n";
        
    std::cout << std::fixed
              << "Best model on Val (" << best_ind.program.Tree.size() << " nodes): "
              << best_ind.program.get_model() << "\n"
              << "Train Loss (Med): " << stats.best_score.back() << " (" << stats.med_score.back() << ")\n"
              << "Val Loss (Med): " << stats.best_score_v.back() << " (" << stats.med_score_v.back() << ")\n"
              << "Median Size (Max): " << stats.med_size.back() << " (" << stats.max_size.back() << ")\n"
              << "Median complexity (Max): " << stats.med_complexity.back() << " (" << stats.max_complexity.back() << ")\n"
              << "Elapsed: " << elapsed
              << " | Estimated remaining: "
              << (estimated_remaining ? Util::format_duration(*estimated_remaining) : "--:--:--")
              << "\n\n" << std::flush;
}

template <ProgramType T>
vector<json> Engine<T>::get_archive_as_json()
{
    vector<json> archive_vector; 
    for (const auto& ind : archive.individuals) {
        json j;
        to_json(j, ind);
        archive_vector.push_back(j);
    }

    return archive_vector;
}

// TODO: dont have a get_pop and get_serialized_pop --> make them the same name but overloaded.
// Also fix this in the pybind wrapper
template <ProgramType T>
vector<json> Engine<T>::get_population_as_json()
{
    vector<json> pop_vector;
    for (const auto& ind : pop.individuals) {
        if (ind == nullptr) {
            // HANDLE_ERROR_THROW("get_population found a nullptr individual");
            continue;
        }

        json j;
        to_json(j, *ind);
        pop_vector.push_back(j);
    }

    // Note: pop_vector.size() may be less than pop_size during evolution
    // when offspring slots (nullptrs) haven't been filled by variation yet.
    // This is a valid transient state and should not throw an error.

    return pop_vector;
}

template <ProgramType T>
vector<Individual<T>> Engine<T>::get_archive()
{
    vector<Individual<T>> archive_vector;
    for (const auto& ind : archive.individuals) {
        archive_vector.push_back(ind);
    }

    return archive_vector;
}

template <ProgramType T>
vector<Individual<T>> Engine<T>::get_population()
{
    vector<Individual<T>> pop_vector; 
    for (const auto& ind : pop.individuals) {
        if (ind == nullptr) {
            continue;
        }
        pop_vector.push_back(*ind);
    }

    // Note: pop_vector.size() may be less than pop_size during evolution
    // when offspring slots (nullptrs) haven't been filled by variation yet.
    // This is a valid transient state and should not throw an error.

    return pop_vector;
}

template <ProgramType T>
void Engine<T>::set_population_from_json(vector<json> pop_vector)
{
    vector<Individual<T>> new_pop;

    // load serialized individuals
    for (const auto& ind_j : pop_vector) {
        Individual<T> ind;

        // deserialize individual
        from_json(ind_j, ind);

        // set reference to search space
        ind.program.set_search_space(ss);

        new_pop.push_back(ind);
    }

    // check if size matches
    if(new_pop.size() != params.pop_size)
        HANDLE_ERROR_THROW("set_population size is different from params.pop_size");

    // re-initialize population
    this->pop.init(new_pop, params);
}

template <ProgramType T>
void Engine<T>::set_population(vector<Individual<T>> pop_vector)
{
    vector<Individual<T>> new_pop;
    for (const auto& ind_j : pop_vector) {
        Individual<T> ind;
        ind.program = ind_j.program;
        ind.set_is_fitted(ind_j.get_is_fitted());
        ind.set_objectives(ind_j.get_objectives());

        new_pop.push_back(ind);
    }

    if(new_pop.size() != params.pop_size)
        HANDLE_ERROR_THROW("set_population size is different from params.pop_size");

    this->pop.init(new_pop, params);
}

template <ProgramType T>
void Engine<T>::invalidate_population_fit()
{
    for (int island = 0; island < pop.num_islands; ++island)
        for (auto index : pop.get_island_indexes(island))
            pop.individuals.at(index)->set_is_fitted(false);
    best_ind.set_is_fitted(false);
}


template <ProgramType T>
void Engine<T>::lock_nodes(int end_depth, bool keep_leaves_unlocked, bool keep_current_weights)
{
    // iterate over the population, locking the program's tree nodes
    for (int island=0; island<pop.num_islands; ++island) {
        auto indices = pop.get_island_indexes(island);

        for (unsigned i = 0; i<indices.size(); ++i)
        {
            const auto& ind = pop.individuals.at(indices.at(i));
            
            // Skip nullptr individuals (offspring slots not yet filled)
            if (!ind)
                continue;
                
            ind->program.lock_nodes(end_depth, keep_leaves_unlocked, keep_current_weights);
        }
    }
    if (is_fitted)
        best_ind.program.lock_nodes(end_depth, keep_leaves_unlocked, keep_current_weights);
}

template <ProgramType T>
bool Engine<T>::update_best()
{
    bool updated = false;
    bool passed;

    vector<size_t> merged_islands(0);
    for (int j=0;j<pop.num_islands; ++j)
    {
        auto indices = pop.island_indexes.at(j);
        for (int i=0; i<indices.size(); ++i)
        {
            merged_islands.push_back(indices.at(i));
        }
    }

    for (int i=0; i < merged_islands.size(); ++i) 
    {
        const auto& ind_ptr = pop.individuals.at(merged_islands[i]);
        
        // Skip nullptr individuals (offspring slots not yet filled)
        if (!ind_ptr)
            continue;
            
        const auto& ind = *ind_ptr;

        // TODO: use intermediary variables for wvalues
        // Iterate over the weighted values to compare (everything is a maximization problem here)
        passed = false;
        for (size_t j = 0; j < ind.fitness.get_wvalues().size(); ++j) {
            if (ind.fitness.get_wvalues()[j] > this->best_ind.fitness.get_wvalues()[j]) {
                passed = true;
                break;
            }
            if (ind.fitness.get_wvalues()[j] < this->best_ind.fitness.get_wvalues()[j]) {
                // it is not better, and it is also not equal. So, it is worse. Stop here.
                break;
            }
            // if no break, then its equal, so we keep going
        }

        if (passed)
        {
            this->best_ind = ind; 
            updated = true;
        }
    }

    return updated;
}


template <ProgramType T>
void Engine<T>::run(Dataset &data)
{
    const bool continuing = is_fitted;
    if constexpr (T == PT::BinaryClassifier || T == PT::MulticlassClassifier) {
        // Check the data as well as the configured count: callers of the
        // native engine may supply inconsistent or incomplete parameters.
        std::set<float> observed_classes;
        for (Eigen::Index i = 0; i < data.y.size(); ++i)
            observed_classes.insert(data.y(i));
        const auto n_classes = std::max(static_cast<size_t>(params.n_classes),
                                        observed_classes.size());
        if (n_classes > MAX_ARGS)
            HANDLE_ERROR_THROW(fmt::format(
                "Brush supports at most {} classes; received {} classes. "
                "Training cannot continue.", MAX_ARGS, n_classes));
    }

    // All learning-time state is derived from the training partition.  The
    // original dataset remains the source of the fixed validation partition.
    Dataset training = data.get_training_data();
    training.set_batch_size(params.batch_size);
    Dataset validation = data.get_validation_data();

    // avoid re-initializing stuff so we can perform partial fits
    if (!this->is_fitted){
        //TODO: i need to make sure i initialize everything (pybind needs to have constructors
        // without arguments to work, and i need to handle correcting these values before running)

        // initializing classes that need data references    
        this->ss.init(training, params.functions, params.weights_init);
        
        // TODO: make init to take necessary arguments and perform all initializations inside that function
        this->init();

        if (params.load_population != "") {
            this->pop.load(params.load_population);
        }
        else if (this->pop.individuals.size() == 0)
        {
            // This only works because the Population constructor resizes individuals to zero.
            this->pop.init(this->ss, this->params);
        }
    }
    else {
        // Each continued fit has its own elapsed time and time limit.
        timer.Reset();
    }

    if constexpr (T == ProgramType::Regressor) {
        if (params.regression_root == "point_sum") {
            for (const auto& individual : pop.individuals) {
                if (!individual)
                    continue;
                auto& tree = individual->program.Tree;
                if (tree.empty() || tree.begin()->node_type != NodeType::PointSum)
                    HANDLE_ERROR_THROW("PointSum regression requires a population with PointSum roots");
                // Loaded or continued populations must preserve the score root
                // during variation, even if their JSON left it unlocked.
                tree.begin()->node_is_fixed = true;
                tree.begin()->set_prob_change(0.0f);
            }
        }
    }
    
    // TODO: Should I refit them? or use the values at it is? (the fitness WILL BE recalculated regardless)
    // invalidating all individuals (so they are fitted with current data)
    // for (auto& individual : this->pop.individuals) {
    //     if (individual != nullptr) {
    //         // will force re-fit and calc all fitness information
    //         individual->set_is_fitted(false);
    //     }
    // }

    // This is data dependent so we initialize it everytime, regardless of partial fit
    // TODO: make variator have a default constructor and make it an attribute of engine
    Variation<T> variator = Variation<T>(this->params, this->ss, training);
    
    if (!params.logfile.empty())
        open_logs();

    evaluator.set_scorer(params.scorer);

    // Batch samples are drawn from training data only. Keep the hold-out set
    // separate so it stays fixed for validation throughout the run.
    Dataset batch = training;
    Dataset* fixed_validation = data.use_validation ? &validation : nullptr;

    int threads;
    if (params.n_jobs == -1)
        threads = std::thread::hardware_concurrency();
    else if (params.n_jobs == 0)
        threads = params.num_islands;
    else
        threads = params.n_jobs;

    tf::Executor executor(threads);

    assert( (executor.num_workers() > 0) && "Invalid number of workers");

    tf::Taskflow taskflow;

    // stop criteria 
    unsigned generation = 0;
    unsigned stall_count = 0;
    float fraction = 0;
    Util::RecentGenerationTimes generation_times;
    std::chrono::steady_clock::time_point last_generation_timing;

    auto stop = [&]() {
        bool condition = ( (generation == params.max_gens)
               || (params.max_stall != 0 && stall_count > params.max_stall) 
               || (params.max_time != -1 && timer.Elapsed().count() > params.max_time)
        );

        return condition;
    };

    // TODO: check that I dont use pop.size() (or I use correctly, because it will return the size with the slots for the offspring)
    // vectors to store each island separatedly
    vector<vector<size_t>> island_parents;
    
    island_parents.clear();
    island_parents.resize(pop.num_islands);

    for (int i=0; i< params.num_islands; i++){
        size_t idx_start = std::floor(i*params.pop_size/params.num_islands);
        size_t idx_end   = std::floor((i+1)*params.pop_size/params.num_islands);

        auto delta = idx_end - idx_start;

        island_parents.at(i).clear();
        island_parents.at(i).resize(delta);
    }

    // make sure we have an updated reference to the best individual in the population
    // when resuming the evolution due to a call to partial_fit
    std::optional<size_t> selected_in_population;
    if (continuing && params.max_gens == 0) {
        const json selected_program = best_ind.program;
        for (int island = 0; island < pop.num_islands && !selected_in_population; ++island)
            for (auto index : pop.get_island_indexes(island)) {
                const auto& ind = *pop.individuals.at(index);
                if (ind.id == best_ind.id && json(ind.program) == selected_program) {
                    selected_in_population = index;
                    break;
                }
            }
    }

    // heavily inspired in https://github.com/heal-research/operon/blob/main/source/algorithms/nsga2.cpp
    auto [init, cond, body, back, done] = taskflow.emplace(
        [&](tf::Subflow& subflow) { 
            // Fitting an island mutates program weights.  Keep that phase in
            // a stable order as well, so the first selection sees identical
            // fitness values for repeated seeded runs.
            auto fit_init_pop = subflow.emplace([&]() {
                // Fit new programs on the first representative batch; loaded
                // or continued programs retain their previously fitted weights.
                batch = training.get_batch();
                if (params.verbosity > 0) {
                    // This message shows that brush started to run and it is performing the first evaluation
                    const auto label = batch_progress_label(training);
                    if (!label.empty())
                        std::cout << "Initializing population (" << label << ")\n" << std::flush;
                }
                if (continuing && params.max_gens == 0 && // this is how we force it to just reevaluate and simplify but skip the evolutionary loop when calling partial_fit
                    (params.constants_simplification || params.inexact_simplification)) {
                    for (int island = 0; island < this->params.num_islands; ++island) {
                        for (auto index : pop.get_island_indexes(island)) {
                            auto& ind = *pop.individuals.at(index);

                            // OBS: when we call partial_fit, the python side invokes
                            // engine_.invalidate_population_fit(), so they will all be invalid
                            if (!ind.get_is_fitted() || !ind.program.is_fitted_) {
                                ind.program.fit(batch, params.class_weights, params.optimizer_max_iterations);
                                ind.set_is_fitted(true);
                            }
                            variator.simplify_individual(ind, batch, true);
                            evaluator.assign_fit(ind, batch, params, true, fixed_validation);
                        }
                    }
                } else {
                    for (int island = 0; island < this->params.num_islands; ++island)
                        evaluator.update_fitness(this->pop, island, batch, params,
                                                 true, true, false, fixed_validation);
                }
            });
            // this block below runs independently of the previous one
            auto find_init_best = subflow.emplace([&]() { 
                if (selected_in_population) {
                    // Reuse the already refitted and simplified member.
                    best_ind = *pop.individuals.at(*selected_in_population);
                } else if (continuing) {
                    // The previously selected model can be outside the final
                    // population. Rescore it on the same data before comparing.
                    if (!best_ind.get_is_fitted() || !best_ind.program.is_fitted_) {
                        best_ind.program.fit(batch, params.class_weights, params.optimizer_max_iterations);
                        best_ind.set_is_fitted(true);
                    }
                    if (params.max_gens == 0 &&
                        (params.constants_simplification || params.inexact_simplification))
                        variator.simplify_individual(best_ind, batch, true);
                    evaluator.assign_fit(best_ind, batch, params, true, fixed_validation);
                } else {
                    this->best_ind = *pop.individuals.at(0);
                }
                // A zero-generation continuation only reevaluates existing
                // candidates; preserve the user's selected model.
                if (!continuing || params.max_gens != 0)
                    this->update_best();
            });
            fit_init_pop.precede(find_init_best);
         }, // init (entry point for taskflow)

        stop, // loop condition
        
        [&](tf::Subflow& subflow) { // loop body (evolutionary main loop)
            auto prepare_gen = subflow.emplace([&]() { 
                if (params.verbosity > 1 && generation == 0)
                    last_generation_timing = std::chrono::steady_clock::now();
                params.set_current_gen(generation);
                batch = training.get_batch(); // returns all training data when batching is disabled
            }).name("prepare generation");// set generation in params, get batch

            // Selection consumes the process-wide random stream.  Keep island
            // selection ordered: Taskflow workers are not OpenMP workers, so
            // using their scheduling order would otherwise make a fixed seed
            // nondeterministic.  Initial fitness evaluation is ordered too,
            // so the complete seeded evolutionary path is scheduler-neutral.
            auto run_generation = subflow.emplace([&]() {
                // Lexicase samples case indices from the score dataset. Its
                // sample weights must therefore have the same length as the
                // current batch, not the full training partition.
                Parameters selection_params = params;
                if (params.classification)
                    selection_params.set_sample_weights(batch.y);

                for (int island = 0; island < this->params.num_islands; ++island) {

                // Reevaluate survivors on the new batch without changing their
                // fitted weights or split thresholds.
                evaluator.update_fitness(this->pop, island, batch, params,
                                         false, false, false, fixed_validation);

                vector<size_t> parents = selector.select(
                    this->pop, island, selection_params);
                island_parents.at(island) = std::move(parents);
                
                this->pop.add_offspring_indexes(island); 
                }
            }).name("runs one generation at each island in deterministic order");

            auto update_pop = subflow.emplace([&]() { // sync point
                // Variation is not thread safe.
                // TODO: optimize this and make it work with multiple islands in parallel.
                for (int island = 0; island < this->params.num_islands; ++island) {

                    // TODO: do I have to pass data as an argument here? or can I use the instance reference.
                    // OBS: this function already calls fit internally!
                    variator.vary_and_update(this->pop, island, island_parents.at(island),
                                             batch, evaluator,
                                             
                                             // conditions to apply simplification.
                                             // It starts only on the second half of generations.
                                             // Also, we garantee that the final generation
                                             // will be simplified.
                                             (generation>=params.max_gens/2) || (stall_count == params.max_stall) || (generation==params.max_gens-1),
                                             fixed_validation
                                            );
                }

                // select survivors from combined pool of parents and offspring.
                // if the same individual exists in different islands, then it will be selected several times and the pareto front will have less diversity.
                // to avoid this, survive should be unified
                // TODO: survivor should still take params?
                // TODO: RETURN SINGLE VECTOR and stop wrapping it into a single-element vector

                auto survivor_indices = survivor.survive(this->pop, 0, params);

                // TODO: do i need these next this-> pointers?
                variator.update_ss();
                this->pop.update({survivor_indices});
                this->pop.migrate();
            }).name("update, migrate and disentangle indexes between islands");
            
            auto finish_gen = subflow.emplace([&]() {
                // Set validation loss before calling update best
                for (int island = 0; island < this->params.num_islands; ++island) {
                    // Keep batch fitness for evolution but replace the fitness
                    // values used by the archive and best-model selection with
                    // scores from the fixed, complete validation partition.
                    evaluator.update_fitness(this->pop, island, batch, params,
                                             false, true, false, fixed_validation);
                }

                archive.update(pop, params);

                bool updated_best = this->update_best();
                
                fraction = params.max_time == -1 ? ((generation+1)*1.0)/params.max_gens : 
                                                    timer.Elapsed().count()/params.max_time;

                if ( params.verbosity>1 || !params.logfile.empty()) {
                    calculate_stats();
                }

                if (generation == 0 || updated_best )
                    stall_count = 0;
                else
                    ++stall_count;

                if (params.verbosity > 0) {
                    // do the necessary calculations and log the info
                    const auto label = batch_progress_label(training);
                    if (params.verbosity > 1) {
                        const auto now = std::chrono::steady_clock::now();
                        const auto duration = std::chrono::duration<double>(
                            now - last_generation_timing).count();
                        last_generation_timing = now;
                        generation_times.record(duration);
                        const bool stalled = params.max_stall != 0 && stall_count > params.max_stall;
                        const auto remaining_generations = stalled ? 0 :
                            std::max(0LL, static_cast<long long>(params.max_gens) - generation - 1);
                        std::optional<double> time_limit_remaining;
                        if (params.max_time != -1)
                            time_limit_remaining = params.max_time - timer.Elapsed().count();
                        print_stats(fraction, label,
                                    generation_times.remaining(remaining_generations, time_limit_remaining),
                                    stall_count);
                    } else
                        print_progress(fraction, label);
                }

                if (!params.logfile.empty())
                    log_stats(stall_count, variator.pop_simplification_records());
                
                ++generation;

            }).name("update best, update ss, log, archive, stall");

            // set-up subflow graph
            prepare_gen.precede(run_generation);
            run_generation.precede(update_pop);
            update_pop.precede(finish_gen);
        },

        [&]() { return 0; }, // jump back to the next iteration

        [&](tf::Subflow& subflow) {
            // Keep the fitted weights and fixed validation scores;
            // do not add a full-training pass after evolution ends.
            if (params.max_gens != 0)
                for (int island = 0; island < this->params.num_islands; ++island)
                    evaluator.update_fitness(this->pop, island, batch, params,
                                             false, true, false, fixed_validation);

            archive.update(pop, params);
            // calculate_stats();

            if (params.save_population != "")
                this->pop.save(params.save_population);

            set_is_fitted(true);
            
            // dump the expressions stored by the inexact simplifier
            if (!params.logfile.empty() && params.inexact_simplification) {
                Util::CsvWriter log_simplification_table(
                    params.logfile+"_simplification_table",
                    Inexact_simplifier::simplification_table_header);
                variator.log_simplification_table(log_simplification_table, run_id);
            }

            if (!params.logfile.empty()) {
                log_simplification_records(variator.pop_simplification_records());
                close_logs();
            }

            // getting the updated versions
            this->ss = variator.search_space;
            this->params = variator.parameters;

        } // work done, report last gen and stop
    ); // evolutionary loop

    init.name("init");
    cond.name("termination");
    body.name("main loop");
    back.name("back");
    done.name("done");
    taskflow.name("island_gp");

    init.precede(cond);
    cond.precede(body, done);
    body.precede(back);
    back.precede(cond);

    // Propagate failures from the task graph instead of returning an unfitted
    // engine when an evaluation throws on a worker.
    executor.run(taskflow).get();
    
    //When you have tasks that are created at runtime (e.g., subflow,
    // cudaFlow), you need to execute the graph first to spawn these tasks and dump the entire graph.
}
}

template class Brush::Engine<Brush::ProgramType::Regressor>;
template class Brush::Engine<Brush::ProgramType::BinaryClassifier>;
template class Brush::Engine<Brush::ProgramType::MulticlassClassifier>;
template class Brush::Engine<Brush::ProgramType::Representer>;
