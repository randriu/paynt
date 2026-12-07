#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include <storm/environment/Environment.h>
#include <storm/solver/OptimizationDirection.h>
#include <storm/solver/multiplier/Multiplier.h>
#include <storm/storage/BitVector.h>
#include <storm/storage/SparseMatrix.h>

namespace synthesis {

    /*!
     * The matrix-vector operations of value iteration on a game: Storm's multiplier for the products, and a reduction over the row groups (the states) in a
     * direction that is flipped in the states of the other player, which Storm's multipliers do not offer.
     */
    template<typename ValueType>
    class Multiplier {
    public:
        Multiplier(storm::Environment const& env, storm::storage::SparseMatrix<ValueType> const& matrix);

        /*!
         * result = matrix * x + b, b may be null and result may be x.
         */
        void multiply(storm::Environment const& env, std::vector<ValueType> const& x, std::vector<ValueType> const* b, std::vector<ValueType>& result) const;

        /*!
         * result = matrix * x + b reduced over the row groups, see reduce; b may be null and result may be x.
         */
        void multiplyAndReduce(
            storm::Environment const& env, storm::solver::OptimizationDirection dir, std::vector<ValueType> const& x, std::vector<ValueType> const* b,
            std::vector<ValueType>& result, std::vector<uint64_t>* choices = nullptr, storm::storage::BitVector const* dirOverride = nullptr
        ) const;

        /*!
         * The best value of the rows of each row group, in direction dir, or in the opposite one in the row groups of dirOverride.
         * @param choices if given, the row chosen in each row group (counted from its first row): it changes only to a strictly better one
         */
        void reduce(
            storm::solver::OptimizationDirection dir, std::vector<ValueType> const& rowValues, std::vector<ValueType>& result,
            std::vector<uint64_t>* choices = nullptr, storm::storage::BitVector const* dirOverride = nullptr
        ) const;

    private:
        storm::storage::SparseMatrix<ValueType> const& matrix;
        std::unique_ptr<storm::solver::Multiplier<ValueType>> multiplier;
        // the row values of multiplyAndReduce
        mutable std::vector<ValueType> rowValues;
    };

}
