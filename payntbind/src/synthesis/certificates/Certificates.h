#pragma once

#include <storm/environment/Environment.h>
#include <storm/logic/Formula.h>
#include <storm/modelchecker/results/ExplicitQuantitativeCheckResult.h>
#include <storm/models/sparse/Model.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

/**
 * Storm's certificates (https://doi.org/10.1007/978-3-031-90653-4_7) for reachability probabilities and expected rewards: bounds on the value of every state
 * that are checked against the model, so they hold however they were computed.
 */
namespace synthesis {

    template<typename ValueType>
    struct CertifiedBounds {
        /** Whether the certificate passed Storm's check against the model: only then do its bounds hold. */
        bool valid = false;
        /** The bounds on the value of each state, empty if the certificate has none on that side. */
        std::vector<ValueType> lower;
        std::vector<ValueType> upper;
    };

    /**
     * Compute a certificate for formula on model and check it against the model.
     * @param env the certificate method is the one of env.modelchecker().certificate(), its precision the min-max one
     * @param formula P=?, Pmin=? or Pmax=? of F or U, or R or T of F (also min or max)
     * @param model a Markov chain or an MDP; a POMDP is taken as its underlying MDP
     */
    template<typename ValueType>
    CertifiedBounds<ValueType> certifiedBounds(
        storm::Environment const& env, std::shared_ptr<storm::models::sparse::Model<ValueType>> const& model, storm::logic::Formula const& formula
    );

    /**
     * Replace the bounds of result, Storm's check of formula on model for all its states, by the bounds of a certificate (see certifiedBounds), or drop them
     * if the certificate is invalid. A value outside its certified bounds is moved to the nearest one, so that the bounds enclose the values.
     * @return whether the certificate is valid
     */
    template<typename ValueType>
    bool certifyResult(
        storm::Environment const& env, std::shared_ptr<storm::models::sparse::Model<ValueType>> const& model, storm::logic::Formula const& formula,
        storm::modelchecker::ExplicitQuantitativeCheckResult<ValueType>& result
    );

    /** Whether Storm can give a certificate for formula: an unbounded reachability probability (F or U) or expected reward until reaching a target. */
    bool isCertifiable(storm::logic::Formula const& formula);

    /**
     * Set the method that computes certificates.
     * @param method fp-ii, fp-smoothii, fp-roundii or ex-pi
     * @param topological whether each strongly connected component is computed separately
     */
    void setCertificateMethod(storm::Environment& env, std::string const& method, bool topological);
}
