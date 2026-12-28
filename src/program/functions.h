/* Brush
copyright 2020 William La Cava
license: GNU/GPL v3

Code below heavily inspired by heal-research/operon
*/
#ifndef OP_H
#define OP_H
#include <cmath>
#include <iterator>
#include <functional>
#include <limits>
#include <numeric>
#include <type_traits>

#include "../init.h"
#include "nodetype.h"
#include "../util/utils.h"
#include "../data/data.h"
#include "node.h"
using namespace Brush::Util;

using namespace std;
// using namespace Brush;

typedef Eigen::Array<bool,Eigen::Dynamic,1> ArrayXb;
using Eigen::ArrayBase;
using Eigen::Array;
using Eigen::ArrayXi;
using Eigen::Dynamic;

using Brush::Data::TimeSeries;
using Brush::Data::TimeSeriesf;
using Brush::NodeType;

namespace Brush
{
/* Operators
- In order to work with ceres, operators should be templated to take jets.
- by returning auto, operators preserve expression templates in Eigen. that allows them to be evaluated once after the expression is constructed. 
- might need to extend eigen to handle the median case
https://eigen.tuxfamily.org/dox/TopicCustomizing_Plugins.html

- eigen reference of operators: 
https://eigen.tuxfamily.org/dox/group__QuickRefPage.html#arrayonly
*/
    template<Brush::NodeType N>
    struct Function 
    {
        template<typename T1, typename... Tn>
        inline auto operator()(const T1& t1, Tn... tn) { return t1; }
    };
    /* template<Brush::NodeType N = NodeType::Add> */
    template<>
    struct Function<NodeType::Add> 
    {
        template<typename T1, typename T2>
        inline auto operator()(const T1& t1, const T2& t2) { 
            return t1 + t2; 
        }
    };

    template<>
    struct Function<NodeType::Sub>
    {
        template<typename T1, typename T2>
        inline auto operator()(const T1& t1, const T2& t2) { return t1 - t2; }
    };

    template<>
    struct Function<NodeType::Mul>
    {
        template<typename T1, typename T2>
        inline auto operator()(const T1& t1, const T2& t2) { return t1 * t2 ;}
    };

    template<>
    struct Function<NodeType::Div>
    {
        template<typename T1, typename T2>
        requires (!is_one_of_v<typename T1::Scalar, int, iJet>)
        inline auto operator()(const T1& t1, const T2& t2) { return t1 / t2 ; }

        template<typename T1, typename T2>
        requires is_one_of_v<typename T1::Scalar, int, iJet>
        inline auto operator()(const T1& t1, const T2& t2) {
            auto result = t1.eval();
            for (Eigen::Index i = 0; i < t1.size(); ++i) {
                int numerator, denominator;
                if constexpr (std::is_same_v<typename T1::Scalar, iJet>) {
                    numerator = t1(i).a;
                    denominator = t2(i).a;
                } else {
                    numerator = t1(i);
                    denominator = t2(i);
                }
                int value = denominator == 0 ? 0
                    : numerator == std::numeric_limits<int>::min() && denominator == -1
                        ? std::numeric_limits<int>::max() : numerator / denominator;
                result(i) = typename T1::Scalar(value);
            }
            return result;
        }
    };
    

    /* coefficient-wise minimum of two or more arguments. */
    template<>
    struct Function<NodeType::Min>
    {
        template<typename T1, typename T2, typename... Tn>
        inline auto operator()(const T1& t1, const T2& t2, Tn... tn) { return fmin(t1, t2, tn ...); }

        template<typename T>
        inline auto operator()(const T& t) { return t.rowwise().minCoeff(); }

        template<typename T>
        inline auto operator()(const TimeSeries<T>& t) { return t.min(); } 
    };

    /* coefficient-wise maximum of two or more arguments. */
    template<>
    struct Function<NodeType::Max>
    {
        template<typename T1, typename T2, typename... Tn>
        inline auto operator()(const T1& t1, const T2& t2, Tn... tn) { return fmax(t1, t2, tn ...); }

        template<typename T>
        inline auto operator()(const T& t) { return t.rowwise().maxCoeff(); }

        template<typename T>
        inline auto operator()(const TimeSeries<T>& t) { return t.max(); }
    };

    /* mean */
    template<>
    struct Function<NodeType::Mean>
    {

        template<typename T>
        inline auto operator()(const T& t) { return t.rowwise().mean(); }

        template<typename T>
        inline auto operator()(const TimeSeries<T>& t) { return t.mean(); }
        
    };

    /* median 
    https://stackoverflow.com/questions/62696455/is-there-a-way-to-find-the-median-value-of-coefficients-of-an-eigen-matrix#62698308
    template<>
    */
    template<>
    struct Function<NodeType::Median>
    {
        template<typename Derived>
        typename Derived::Scalar median( Eigen::DenseBase<Derived>& d ){
            auto r { d.reshaped() };
            std::sort( r.begin(), r.end() );
            return r.size() % 2 == 0 ?
                r.segment( (r.size()-2)/2, 2 ).mean() :
                r( r.size()/2 );
        }

        template<typename Derived>
        typename Derived::Scalar median( const Eigen::DenseBase<Derived>& d ){
            typename Derived::PlainObject m { d.replicate(1,1) };
            return median(m);
        }
        
        template<typename Derived, typename T=Derived::Scalar>
        inline auto operator()(const Eigen::ArrayBase<Derived>& t) { 
            Eigen::Array<T,-1,1> tmp(t.rows());
            std::transform(t.rowwise().begin(), t.rowwise().end(), 
                           tmp.begin(),
                           [&](const auto& i){return this->median(i);}
            );
            return tmp;
        }

        template<typename T>
        inline auto operator()(const TimeSeries<T>& t) { return t.median(); }
    };

    template<>
    struct Function<NodeType::Prod>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.rowwise().prod(); }

        template<typename T>
        inline auto operator()(const TimeSeries<T>& t) { return t.prod(); } 
    };
    
    /* sum */
    template<>
    struct Function<NodeType::Sum>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.rowwise().sum(); }

        inline auto operator()(ArrayXXb t) { 
            return (t.rowwise().count().cast <float> ());
        }

        template<typename T>
        inline auto operator()(const TimeSeries<T>& t) { return t.sum(); } 
    };

    /* OffsetSum */
    template<>
    struct Function<NodeType::OffsetSum>
    {
        // just add with a constant (definition is like identity)
        template<typename T>
        inline auto operator()(const T& t) { 
            return t; 
        }

        // n-ary version
        // template<typename T>
        // inline auto operator()(const T& t) { return t.rowwise().sum(); }

        // inline auto operator()(ArrayXXb t) { 
        //     return (t.rowwise().count().cast <float> ());
        // }

        // template<typename T>
        // inline auto operator()(const TimeSeries<T>& t) { return t.sum(); } 
    };

    template<>
    struct Function<NodeType::Count>
    {
        inline auto operator()(ArrayXXb t) { return t.rowwise().count(); }

        template<typename T>
        inline auto operator()(const TimeSeries<T>& t) { return t.count(); } 
    };

    /* coefficient-wise maximum of two or more arguments. */
    template<>
    struct Function<NodeType::ArgMax>
    {
        template<typename T>
        inline auto operator()(const T& t) { 
            ArrayXi idx(t.rows());
            for (int i = 0; i < t.rows(); ++i)
                t.row(i).maxCoeff(&idx(i));
            return idx;
        }
    };

    template<>
    struct Function<NodeType::Pow>
    {
        template<typename T1, typename T2>
        requires (!is_one_of_v<typename T1::Scalar, int, iJet>)
        inline auto operator()(const T1& t1, const T2& t2) { return t1.pow(t2); }

        template<typename T1, typename T2>
        requires is_one_of_v<typename T1::Scalar, int, iJet>
        inline auto operator()(const T1& t1, const T2& t2) {
            auto result = t1.eval();
            for (Eigen::Index row = 0; row < t1.rows(); ++row) {
                for (Eigen::Index col = 0; col < t1.cols(); ++col) {
                    int base, exponent;
                    if constexpr (std::is_same_v<typename T1::Scalar, iJet>) {
                        base = t1(row, col).a;
                        exponent = t2(row, col).a;
                    } else {
                        base = t1(row, col);
                        exponent = t2(row, col);
                    }
                    // Integer values are discrete, so their dual derivatives are zero.
                    result(row, col) = typename T1::Scalar(integer_power(base, exponent));
                }
            }
            return result;
        }

    private:
        static int integer_power(int base, int exponent) {
            // Eigen assumes an integer exponent is non-negative. here we handle
            // it by handling special cases manually, or by calculating the negative powers by repeated squaring.
            // we also cap the results to avoid overflow
            
            if (exponent < 0) {
                // Integer reciprocals truncate to zero; protect 0 raised to a
                // negative power in the same way as integer division by zero.
                if (base == 1) return 1;
                if (base == -1) return exponent % 2 == 0 ? 1 : -1;
                return 0;
            }

            using UInt = std::make_unsigned_t<int>;
            const bool negative = base < 0 && exponent % 2 != 0;
            const UInt max_positive = static_cast<UInt>(std::numeric_limits<int>::max());
            const UInt limit = max_positive + static_cast<UInt>(negative);
            const int saturated = negative ? std::numeric_limits<int>::min()
                                           : std::numeric_limits<int>::max();
            UInt factor = base < 0 ? UInt(0) - static_cast<UInt>(base)
                                   : static_cast<UInt>(base);
            UInt power = static_cast<UInt>(exponent);
            UInt value = 1;

            // Bound every multiplication before it occurs, including squaring.
            while (power != 0) {
                if (power & UInt(1)) {
                    if (factor != 0 && value > limit / factor) return saturated;
                    value *= factor;
                }
                power >>= 1;
                if (power != 0) {
                    if (factor != 0 && factor > limit / factor) return saturated;
                    factor *= factor;
                }
            }

            if (!negative) return static_cast<int>(value);
            if (value == max_positive + UInt(1)) return std::numeric_limits<int>::min();
            return -static_cast<int>(value);
        }
    };

    template<>
    struct Function<NodeType::Abs>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.abs(); }
    };

    template<>
    struct Function<NodeType::Logistic>
    {
        template<typename T>
        inline auto operator()(const T& t) { return float(1.0) / (float(1.0) + (-t).exp()) ; }
    };

    template<>
    struct Function<NodeType::Log>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.log(); }
    };

    template<>
    struct Function<NodeType::Logabs>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.abs().log(); }
    };

    template<>
    struct Function<NodeType::Log1p>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.log1p(); }
    };

    template<>
    struct Function<NodeType::Ceil>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.ceil(); }
    };

    template<>
    struct Function<NodeType::Floor>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.floor(); }
    };

    template<>
    struct Function<NodeType::Exp>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.exp(); }
    };

    template<>
    struct Function<NodeType::Sin>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.sin(); }
    };

    template<>
    struct Function<NodeType::Cos>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.cos(); }
    };

    template<>
    struct Function<NodeType::Tan>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.tan(); }
    };

    template<>
    struct Function<NodeType::Asin>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.asin(); }
    };

    template<>
    struct Function<NodeType::Acos>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.acos(); }
    };

    template<>
    struct Function<NodeType::Atan>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.atan(); }
    };

    template<>
    struct Function<NodeType::Sinh>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.sinh(); }
    };

    template<>
    struct Function<NodeType::Cosh>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.cosh(); }
    };

    template<>
    struct Function<NodeType::Tanh>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.tanh(); }
    };

    template<>
    struct Function<NodeType::Sqrt>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.sqrt(); }
    };

    template<>
    struct Function<NodeType::Sqrtabs>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.abs().sqrt(); }
    };

    template<>
    struct Function<NodeType::Square>
    {
        template<typename T>
        inline auto operator()(const T& t) { return t.square(); }
    };

    template<>
    struct Function<NodeType::Before>
    {
        template<typename T1, typename T2>
        inline auto operator()(const T1& t1, const T2& t2) { return t1.before(t2); }
    };

    template<>
    struct Function<NodeType::After>
    {
        template<typename T1, typename T2>
        inline auto operator()(const T1& t1, const T2& t2) { return t1.after(t2); }
    };

    template<>
    struct Function<NodeType::During>
    {
        template<typename T1, typename T2>
        inline auto operator()(const T1& t1, const T2& t2) { return t1.during(t2); }
    };

    // template<>
    // struct Function<NodeType::SplitOn>
    // {
    //     template<typename T1, typename T2>
    //     inline auto operator()(const T1& t1, const T2& t2, const T2& t3) { return t2; }
    // };
    
    /// @brief Stacks Eigen arrays into a 2d-array, where each array is a column.
    /// @tparam T : underlying type in array
    template<typename T> 
    constexpr auto Stack = [](auto m, auto... ms) {
        return ((Array<T,-1,-1>(m.rows(),1+sizeof...(ms))<<m),...,ms).finished();
    }; 

    template<>
    struct Function<NodeType::Softmax>
    {
       template <typename T>
       inline auto softmax(const ArrayBase<T> &t) const
       {
          // Rows are samples and columns are classes. Normalize each row,
          // using the row maximum for numerical stability.
          using Scalar = typename T::Scalar;
          Array<Scalar, Dynamic, Dynamic> shifted = t;
          shifted.colwise() -= shifted.rowwise().maxCoeff();
          auto exponentiated = shifted.exp();
          return (exponentiated.colwise() /
                  exponentiated.rowwise().sum()).eval();
       }

       template <typename T>
       inline auto operator()(const ArrayBase<T> &t)
       {
          return this->softmax(t);
       }

       // N-ary Softmax receives one logits vector per class.
       template<typename T, typename ...Ts>
       requires(sizeof...(Ts) > 0)
       inline auto operator()(const ArrayBase<T>& first,
                              const ArrayBase<Ts>& ...inputs)
       {
          using Scalar = typename T::Scalar;
          Array<Scalar, Dynamic, Dynamic> logits(first.rows(),
                                                   1 + sizeof...(inputs));
          logits.col(0) = first;
          int column = 1;
          ((logits.col(column++) = inputs), ...);
          return this->softmax(logits);
       }
    };

    template<>
    struct Function<NodeType::Ordimax>
    {
       template<typename T>
       inline auto operator()(const ArrayBase<T>& logits) const
       {
          using Scalar = typename T::Scalar;
          Array<Scalar, Dynamic, Dynamic> probabilities(logits.rows(), logits.cols() + 1);
          Array<Scalar, Dynamic, 1> remaining = Array<Scalar, Dynamic, 1>::Ones(logits.rows());
          for (int i = 0; i < logits.cols(); ++i) {
              const Array<Scalar, Dynamic, 1> z =
                  logits.col(i).max(Scalar(-80)).min(Scalar(80));
              // Compute the two sides independently: 1 - sigmoid(z) rounds
              // to zero for moderately large positive float logits.
              const Array<Scalar, Dynamic, 1> stop =
                  (Scalar(1) / (Scalar(1) + z.exp())).eval();
              const Array<Scalar, Dynamic, 1> proceed =
                  (Scalar(1) / (Scalar(1) + (-z).exp())).eval();
              probabilities.col(i) = remaining * stop;
              remaining *= proceed;
          }
          probabilities.col(logits.cols()) = remaining;
          return probabilities;
       }
    };

    // Reduce Boolean child outputs across columns, independently for each row.
    // Jets carry hard Boolean values and have zero derivatives.
    template<NodeType N> requires is_in_v<N, NodeType::Any, NodeType::All>
    struct Function<N>
    {
        template<typename T>
        inline auto operator()(const ArrayBase<T>& inputs) const {
            using Scalar = typename T::Scalar;
            Array<Scalar, Dynamic, 1> result(inputs.rows());
            for (Eigen::Index row = 0; row < inputs.rows(); ++row) {
                bool value = N == NodeType::All;
                for (Eigen::Index col = 0; col < inputs.cols(); ++col) {
                    bool input;
                    if constexpr (same_as<Scalar, bJet>)
                        input = inputs(row, col).a;
                    else
                        input = inputs(row, col);
                    if constexpr (N == NodeType::Any)
                        value = value || input;
                    else
                        value = value && input;
                }
                if constexpr (same_as<Scalar, bJet>) {
                    result(row).a = value;
                    result(row).v.setZero();
                } else {
                    result(row) = value;
                }
            }
            return result;
        }
    };

    /* logical and -- boolean AND operation */
    template<>
    struct Function<NodeType::And>
    {
        template<typename T>
        inline auto operator()(const ArrayBase<T>& t1, const ArrayBase<T>& t2) {
            // For boolean arrays, use element-wise logical AND
            return t1 && t2;
        }

        template<typename T> requires same_as<typename T::Scalar, bJet>
        inline auto operator()(const ArrayBase<T>& t1, const ArrayBase<T>& t2) {
            // For bJet, operate on the underlying boolean value (.a).
            // Boolean logic doesn't have meaningful derivatives, here (And, Or, Not) we set them to zero
            ArrayXbJet result(t1.size());
            for (int i = 0; i < t1.size(); ++i) {
                result(i).a = t1(i).a && t2(i).a;
                result(i).v.setZero();
            }
            return result;
        }
    };

    /* logical or -- boolean OR operation */
    template<>
    struct Function<NodeType::Or>
    {
        template<typename T>
        inline auto operator()(const ArrayBase<T>& t1, const ArrayBase<T>& t2) {
            // use element-wise logical OR
            return t1 || t2;
        }
        template<typename T> requires same_as<typename T::Scalar, bJet>
        inline auto operator()(const ArrayBase<T>& t1, const ArrayBase<T>& t2) {
            // For bJet, operate on the underlying boolean value (.a)
            ArrayXbJet result(t1.size());
            for (int i = 0; i < t1.size(); ++i) {
                result(i).a = t1(i).a || t2(i).a;
                result(i).v.setZero();
            }
            return result;
        }
    };

    /* logical not -- boolean NOT operation */
    template<>
    struct Function<NodeType::Not>
    {
        template<typename T> 
        inline auto operator()(const ArrayBase<T>& t) {
            // use element-wise logical NOT
            return !t;
        }
        template<typename T> requires same_as<typename T::Scalar, bJet>
        inline auto operator()(const ArrayBase<T>& t) {
            ArrayXbJet result(t.size());
            for (int i = 0; i < t.size(); ++i) {
                result(i).a = !t(i).a;
                result(i).v.setZero();
            }
            return result;
        }
    };

    // comparison operators. These will help changing the types along the tree

    /* coefficient-wise greater than or equal - works with ArrayXf */
    template<>
    struct Function<NodeType::Geq>
    {
        template<typename T1, typename T2>
        inline auto operator()(const ArrayBase<T1>& t1, const ArrayBase<T2>& t2) const {
            // Element-wise >= comparison
            return t1 >= t2;
        }

        template<typename T1, typename T2> requires same_as<typename T1::Scalar, fJet>
        inline auto operator()(const ArrayBase<T1>& t1, const ArrayBase<T2>& t2) const {
            ArrayXbJet result(t1.size());
            for (int i = 0; i < t1.size(); ++i) {
                result(i).a = t1(i).a >= t2(i).a;
                result(i).v.setZero();
            }
            return result;
        }
    };

    /* coefficient-wise equality - works with ArrayXi for exact integer comparison */
    template<>
    struct Function<NodeType::Equals>
    {
        template<typename T1, typename T2>
        inline auto operator()(const ArrayBase<T1>& t1, const ArrayBase<T2>& t2) const {
            // Element-wise == comparison, returns boolean array
            return t1 == t2;
        }

        template<typename T1, typename T2> requires same_as<typename T1::Scalar, iJet>
        inline auto operator()(const ArrayBase<T1>& t1, const ArrayBase<T2>& t2) const {
            ArrayXbJet result(t1.size());
            for (int i = 0; i < t1.size(); ++i) {
                result(i).a = t1(i).a == t2(i).a;
                result(i).v.setZero();
            }
            return result;
        }
    };

} // Brush
#endif
