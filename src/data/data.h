/* Brush
copyright 2020 William La Cava
license: GNU/GPL v3
*/

#ifndef DATA_H
#define DATA_H

// internal includes
#include "../init.h"
#include "../util/utils.h"
#include "../util/error.h"
#include "../util/logger.h"
#include "../util/rnd.h"
#include "timeseries.h"
//external includes
#include <variant>
#include <optional> 

namespace Brush
{

extern map<DataType,string>  DataTypeName; 
extern map<string,DataType>  DataNameType; 
ostream& operator<<(ostream& os, DataType n);


namespace Data
{
/**
* @namespace Brush::Data
* @brief namespace containing Data structures used in Brush
*/


/// determines data types of columns of matrix X.
State check_type(const ArrayXf& x, const string t);
DataType StateType(const State& arg);

template<typename StateRef>
State cast_type(const ArrayXf& x, const StateRef& x_ref);

///////////////////////////////////////////////////////////////////////////////

/*!
* @class Dataset
* @brief holds variable type data.
* 
*/
class Dataset 
{
    //TODO: make this a json object that allows elements to be fetched by
    //name 
    //Dataset(ArrayXXf& X, ArrayXf& y, std::map<string, 
    //std::pair<vector<ArrayXf>, vector<ArrayXf>>>& Z): X(X), y(y), Z(Z){}
    private:
        vector<size_t> training_data_idx;
        vector<size_t> validation_data_idx;
        // A batch epoch records row indices and batch boundaries. Classification
        // epochs may repeat an exhausted minority class to keep it represented.
        // These are mutable because get_batch advances the sampler while the
        // dataset values themselves remain immutable.
        mutable vector<size_t> batch_cycle_idx;
        mutable vector<size_t> batch_cycle_sizes;
        mutable size_t batch_cycle_cursor = 0;
        mutable size_t batch_cycle_batch_cursor = 0;
        mutable size_t batch_epoch = 0;
        /// @brief stores the original feature name order before map sorting
        vector<string> feature_name_order_;

    public:
        struct BatchProgress {
            size_t epoch;
            size_t batch;
            size_t batches;
        };

        /// @brief keeps track of the unique data types in the dataset. 
        std::vector<DataType> unique_data_types;

        /// @brief types of data in the features.  
        std::vector<DataType> feature_types; 

        /// @brief names of the feature types as string representations.
        std::vector<string> feature_names;

        /// @brief map from data types to features having that type.
        std::unordered_map<DataType,vector<string>> features_of_type;
        
        /// @brief dataset features, as key value pairs
        std::map<string, State> features;

        // TODO: this should probably be a more complex type to include feature type 
        // and potentially other info, like arbitrary relations between features

        /// @brief length N array, the target label
        ArrayXf y;

        // Original labels for looking up class weights while fitting a
        // transformed binary target. Empty for ordinary datasets.
        ArrayXf weight_labels;

        /// @brief whether this is a classification problem
        bool classification;
        std::optional<std::reference_wrapper<const ArrayXXf>> Xref;

        /// @brief percentage of original data used for train. if 0.0, then all data is used for train and validation
        float validation_size; 
        bool use_validation;
        bool shuffle_split;

        /// @brief percentage of training data size to use in each batch. if 1.0, then all data is used
        float batch_size;
        bool use_batch;

        Dataset operator()(const vector<size_t>& idx) const;

        /// call init at the end of constructors
        /// to define metafeatures of the data.
        void init();

        /// turns input data into a feature map
        map<string,State> make_features(const ArrayXXf& X,
                                        const map<string, State>& Z = {},
                                        const vector<string>& vn = {},
                                        const vector<string>& ft = {}
                                       );

        /// turns input into a feature map, with feature types copied from a reference
        map<string,State> copy_and_make_features(const ArrayXXf& X,
                                                 const Dataset& ref_dataset,
                                                 const vector<string>& vn = {}
                                                );

        /// 1. initialize data from a map.
        Dataset(std::map<string, State>& d, 
             const Ref<const ArrayXf>& y_ = ArrayXf(), 
             bool c = false,
             float validation_size = 0.0,
             float batch_size = 1.0,
             bool shuffle_split = false
             ) 
             : features(d) 
             , y(y_)
             , classification(c) 
             , validation_size(validation_size)
             , use_validation(validation_size > 0.0 && validation_size < 1.0)
             , batch_size(batch_size)
             , use_batch(batch_size > 0.0 && batch_size < 1.0)
             , shuffle_split(shuffle_split)
             {init();};

        /// 2. initialize data from a matrix with feature columns.
        Dataset(const ArrayXXf& X, 
             const Ref<const ArrayXf>& y_ = ArrayXf(), 
             const vector<string>& vn = {}, 
             const map<string, State>& Z = {},
             const vector<string>& ft = {},
             bool c = false,
             float validation_size = 0.0,
             float batch_size = 1.0,
             bool shuffle_split = false
            ) 
            : features(make_features(X,Z,vn,ft))
            , y(y_)
            , classification(c)
            , validation_size(validation_size)
            , use_validation(validation_size > 0.0 && validation_size < 1.0)
            , batch_size(batch_size)
            , use_batch(batch_size > 0.0 && batch_size < 1.0)
            , shuffle_split(shuffle_split)
            {
                init();
                Xref = optional<reference_wrapper<const ArrayXXf>>{X};
            } 

        /// 3. initialize data from X and feature names
        Dataset(const ArrayXXf& X, const vector<string>& vn,
             const vector<string>& ft = {},
             bool c = false,
             float validation_size = 0.0,
             float batch_size = 1.0,
             bool shuffle_split = false
            ) 
            : classification(c)
            , features(make_features(X,map<string, State>{},vn,ft))
            , validation_size(validation_size)
            , use_validation(validation_size > 0.0 && validation_size < 1.0)
            , batch_size(batch_size)
            , use_batch(batch_size > 0.0 && batch_size < 1.0)
            , shuffle_split(shuffle_split)
            {
                init();
                Xref = optional<reference_wrapper<const ArrayXXf>>{X};
            }

        //// 4. initialize data from X, but feature types are copied from a
        //// reference dataset. Useful for bypass Brush's type sniffer and
        //// doing predictions with small number of samples
        Dataset(const ArrayXXf& X, const Dataset& ref_dataset,
             const vector<string>& vn
            )
            : classification(ref_dataset.classification)
            , features(copy_and_make_features(X,ref_dataset,vn))
            , validation_size(0.0)
            , use_validation(false)
            , batch_size(1.0)
            , use_batch(false)
            , shuffle_split(false)
            {
                init();
                Xref = optional<reference_wrapper<const ArrayXXf>>{X};
            } 

        void print() const
        {
            fmt::print("Dataset contains {} samples and {} features\n",
                get_n_samples(), get_n_features()
            );
            for (auto& [key, value] : this->features) 
            {
                if (std::holds_alternative<ArrayXf>(value))
                    fmt::print("{} <ArrayXf>: {}\n", key, std::get<ArrayXf>(value));
                else if (std::holds_alternative<ArrayXi>(value))
                    fmt::print("{} <ArrayXi>: {}\n", key, std::get<ArrayXi>(value));
                else if (std::holds_alternative<ArrayXb>(value))
                    fmt::print("{} <ArrayXb>: {}\n", key, std::get<ArrayXb>(value));
            }

        };
        auto get_X() const
        {
            if (!Xref.has_value())
                HANDLE_ERROR_THROW("Dataset does not hold a reference to X.");
            return this->Xref.value().get();
        }
        
        // inner partition of original dataset for train and validation.
        // if split is not set, then training = validation.
        Dataset get_training_data() const;
        Dataset get_validation_data() const;
        vector<string> get_feature_types() const;

        inline int get_n_samples() const { 
            return std::visit(
                [&](auto&& arg) -> int { return int(arg.size());}, 
                features.begin()->second
            );
        };
        inline int get_n_features() const { return this->features.size(); };
        /// Select the next batch without replacement. Classification batches
        /// preserve the prevalence of the remaining class-specific queues.
        Dataset get_batch() const;

        /// Position of the most recently selected batch, if batching is active.
        std::optional<BatchProgress> get_batch_progress() const {
            if (!use_batch || batch_epoch == 0)
                return std::nullopt;
            return BatchProgress{batch_epoch, batch_cycle_batch_cursor,
                                 batch_cycle_sizes.size()};
        }

        float get_batch_size();
        void set_batch_size(float new_size);

        DataType get_feature_type(const string& name) const
        {
            DataType feature_type = DataType::ArrayF;

            bool has_feature = false;
            for (auto& [ftype, names] : features_of_type){
                auto it = std::find(names.begin(), names.end(), name);

                if (it != names.end())
                {
                    feature_type = ftype;
                    has_feature = true;
                    break;
                }
            }

            if (!has_feature)
                HANDLE_ERROR_THROW(fmt::format("Couldn't find feature {} in data\n",name));

            return feature_type;
        };

        std::array<Dataset, 2> split(const ArrayXb& mask) const;

        State operator[](std::string name) const 
        {
            if (this->features.find(name) == features.end())
                HANDLE_ERROR_THROW(fmt::format("Couldn't find feature {} in data\n",name));
            return this->features.at(name);
        };

        /* template<> ArrayXb get<ArrayXb>(std::string name) */
}; // class data

// TODO: serialization of features in order to nlohmann to work
// NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE(Dataset,
//     features,
//     y,
//     classification,
//     validation_size,
//     use_validation,
//     batch_size,
//     use_batch,
//     shuffle_split
// );

// // read csv
// Dataset read_csv(const std::string & path, MatrixXf& X, VectorXf& y, 
//     vector<string>& names, vector<char> &dtypes, bool& binary_endpoint, char sep) ;

} // data

extern const map<DataType,std::type_index>  DataTypeID;
extern map<std::type_index,DataType>  DataIDType;

} // Brush

// format overload for DataType
template <> struct fmt::formatter<Brush::DataType>: formatter<string_view> {
  template <typename FormatContext>
  auto format(Brush::DataType x, FormatContext& ctx) const {
    return formatter<string_view>::format(Brush::DataTypeName.at(x), ctx);
  }
};

// TODO: fmt overload for Data
// template <> struct fmt::formatter<Brush::Data::Dataset>: formatter<string_view> {
//   template <typename FormatContext>
//   auto format(Brush::Data::Dataset& x, FormatContext& ctx) const {
    // return formatter<string_view>::format(Brush::DataTypeName.at(x), ctx);
//   }
// };

#endif
