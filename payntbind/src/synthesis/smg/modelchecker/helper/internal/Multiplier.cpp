#include "Multiplier.h"

namespace synthesis {

    template<typename ValueType>
    Multiplier<ValueType>::Multiplier(storm::Environment const& env, storm::storage::SparseMatrix<ValueType> const& matrix)
        : matrix(matrix), multiplier(storm::solver::MultiplierFactory<ValueType>().create(env, matrix)) {
        // Intentionally left empty.
    }

    template<typename ValueType>
    void Multiplier<ValueType>::multiply(
        storm::Environment const& env, std::vector<ValueType> const& x, std::vector<ValueType> const* b, std::vector<ValueType>& result
    ) const {
        multiplier->multiply(env, x, b, result);
    }

    template<typename ValueType>
    void Multiplier<ValueType>::multiplyAndReduce(
        storm::Environment const& env, storm::solver::OptimizationDirection dir, std::vector<ValueType> const& x, std::vector<ValueType> const* b,
        std::vector<ValueType>& result, std::vector<uint64_t>* choices, storm::storage::BitVector const* dirOverride
    ) const {
        rowValues.resize(matrix.getRowCount());
        multiplier->multiply(env, x, b, rowValues);
        reduce(dir, rowValues, result, choices, dirOverride);
    }

    template<typename ValueType>
    void Multiplier<ValueType>::reduce(
        storm::solver::OptimizationDirection dir, std::vector<ValueType> const& rowValues, std::vector<ValueType>& result, std::vector<uint64_t>* choices,
        storm::storage::BitVector const* dirOverride
    ) const {
        auto const& rowGroupIndices = matrix.getRowGroupIndices();
        bool overridden = dirOverride != nullptr && !dirOverride->empty();
        for (uint64_t state = 0; state + 1 < rowGroupIndices.size(); ++state) {
            uint64_t first = rowGroupIndices[state];
            uint64_t size = rowGroupIndices[state + 1] - first;
            if (size == 0) {
                continue;
            }
            bool minimize = storm::solver::minimize(dir) != (overridden && dirOverride->get(state));
            auto better = [minimize](ValueType const& a, ValueType const& b) { return minimize ? a < b : a > b; };
            // the first best row
            uint64_t best = 0;
            for (uint64_t row = 1; row < size; ++row) {
                if (better(rowValues[first + row], rowValues[first + best])) {
                    best = row;
                }
            }
            result[state] = rowValues[first + best];
            if (choices != nullptr) {
                uint64_t& choice = (*choices)[state];
                if (choice >= size || better(rowValues[first + best], rowValues[first + choice])) {
                    choice = best;
                }
            }
        }
    }

    template class Multiplier<double>;

}
