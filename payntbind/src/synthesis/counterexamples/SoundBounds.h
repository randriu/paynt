#pragma once

#include "src/synthesis/certificates/Certificates.h"

#include <storm/environment/Environment.h>
#include <storm/logic/Formula.h>
#include <storm/modelchecker/results/ExplicitQuantitativeCheckResult.h>
#include <storm/models/sparse/Model.h>

#include <memory>
#include <vector>

namespace synthesis {

    /*!
     * The values that the states of a sub-model not expanded yet take from the MDP result mdp_bounds: every design's value is on their side away from the
     * violation (at least them for a safety formula, at most them otherwise).
     * @param sound Whether only Storm's bounds count: the lower bounds for a safety formula, the upper ones otherwise.
     * @return NULL if there are none, then a trivial bound is used.
     */
    template<typename ValueType>
    std::vector<ValueType> const* frontierValues(
        std::shared_ptr<storm::modelchecker::ExplicitQuantitativeCheckResult<ValueType> const> const& mdp_bounds, bool safety, bool sound
    ) {
        if(mdp_bounds == nullptr) {
            return nullptr;
        }
        if(!sound) {
            return &mdp_bounds->getValueVector();
        }
        if(safety) {
            return mdp_bounds->hasLowerBounds() ? &mdp_bounds->getLowerBoundVector() : nullptr;
        }
        return mdp_bounds->hasUpperBounds() ? &mdp_bounds->getUpperBoundVector() : nullptr;
    }

    /*!
     * Whether the value of state in result may still satisfy a formula with the threshold formula_bound.
     * @param safety Whether the formula asks for a value below the threshold.
     * @param strict Whether the comparison is strict (< or >): a value equal to the threshold violates.
     * @param sound Whether only a violation that Storm's bounds show counts: the bound on the side of the formula's goal is compared.
     */
    template<typename ValueType>
    bool maySatisfy(
        storm::modelchecker::ExplicitQuantitativeCheckResult<ValueType> const& result, uint64_t state, bool safety, ValueType formula_bound, bool strict,
        bool sound
    ) {
        ValueType value = result[state];
        if(sound) {
            if(safety ? !result.hasLowerBounds() : !result.hasUpperBounds()) {
                return true;
            }
            value = safety ? result.getLowerBoundVector()[state] : result.getUpperBoundVector()[state];
        }
        if(safety) {
            return strict ? value < formula_bound : value <= formula_bound;
        }
        return strict ? value > formula_bound : value >= formula_bound;
    }

    /*!
     * maySatisfy for result, Storm's check of formula on model, where with certify a violation counts only if a certificate shows it too: the bounds of
     * result are then replaced by the certificate's (see certifyResult).
     */
    template<typename ValueType>
    bool maySatisfyCertified(
        storm::Environment const& env, std::shared_ptr<storm::models::sparse::Model<ValueType>> const& model, storm::logic::Formula const& formula,
        storm::modelchecker::ExplicitQuantitativeCheckResult<ValueType>& result, uint64_t state, bool safety, ValueType formula_bound, bool strict, bool sound,
        bool certify
    ) {
        bool const may_satisfy = maySatisfy(result, state, safety, formula_bound, strict, sound);
        if(may_satisfy || !certify) {
            return may_satisfy;
        }
        certifyResult(env, model, formula, result);
        return maySatisfy(result, state, safety, formula_bound, strict, sound);
    }
}
