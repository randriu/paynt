#include "Certificates.h"

#include <storm/adapters/JsonAdapter.h>
#include <storm/adapters/RationalNumberAdapter.h>
#include <storm/environment/modelchecker/CertificateModelCheckerEnvironment.h>
#include <storm/environment/modelchecker/ModelCheckerEnvironment.h>
#include <storm/exceptions/NotSupportedException.h>
#include <storm/logic/Formulas.h>
#include <storm/modelchecker/CheckTask.h>
#include <storm/modelchecker/certificates/Certificate.h>
#include <storm/modelchecker/certificates/CertificateAlgorithm.h>
#include <storm/modelchecker/prctl/SparseDtmcPrctlModelChecker.h>
#include <storm/modelchecker/prctl/SparseMdpPrctlModelChecker.h>
#include <storm/modelchecker/results/CheckResult.h>
#include <storm/modelchecker/results/ExplicitCertificateCheckResult.h>
#include <storm/models/sparse/Dtmc.h>
#include <storm/models/sparse/Mdp.h>
#include <storm/utility/constants.h>
#include <storm/utility/macros.h>

namespace synthesis {

    namespace {
        /** The bounds of one side (lower or upper) of a certificate, as its JSON lists them: numbers, or "inf" and "-inf". */
        template<typename ValueType>
        std::vector<ValueType> readSide(storm::json<ValueType> const& certificate, std::string const& side) {
            std::vector<ValueType> values;
            if(!certificate.contains(side)) {
                return values;
            }
            for(auto const& value : certificate[side]["values"]) {
                if(value.is_string()) {
                    std::string const text = value.template get<std::string>();
                    STORM_LOG_THROW(text == "inf" || text == "-inf", storm::exceptions::NotSupportedException, "Unexpected certificate value " << text << ".");
                    values.push_back(text == "inf" ? storm::utility::infinity<ValueType>() : -storm::utility::infinity<ValueType>());
                } else {
                    values.push_back(value.template get<ValueType>());
                }
            }
            return values;
        }
    }

    template<typename ValueType>
    CertifiedBounds<ValueType> certifiedBounds(
        storm::Environment const& env, std::shared_ptr<storm::models::sparse::Model<ValueType>> const& model, storm::logic::Formula const& formula
    ) {
        STORM_LOG_THROW(isCertifiable(formula), storm::exceptions::NotSupportedException, "Storm gives no certificate for " << formula << ".");
        storm::modelchecker::CheckTask<storm::logic::Formula, ValueType> task(formula, false);
        task.setProduceCertificate(true);
        std::unique_ptr<storm::modelchecker::CheckResult> result;
        if(model->isNondeterministicModel()) {
            auto mdp = model->template as<storm::models::sparse::Mdp<ValueType>>();
            STORM_LOG_THROW(mdp != nullptr, storm::exceptions::NotSupportedException, "Certificates are given for Markov chains and MDPs only.");
            storm::modelchecker::SparseMdpPrctlModelChecker<storm::models::sparse::Mdp<ValueType>> checker(*mdp);
            result = checker.check(env, task);
        } else {
            auto dtmc = model->template as<storm::models::sparse::Dtmc<ValueType>>();
            STORM_LOG_THROW(dtmc != nullptr, storm::exceptions::NotSupportedException, "Certificates are given for Markov chains and MDPs only.");
            storm::modelchecker::SparseDtmcPrctlModelChecker<storm::models::sparse::Dtmc<ValueType>> checker(*dtmc);
            result = checker.check(env, task);
        }
        STORM_LOG_THROW(result->isExplicitCertificateCheckResult(), storm::exceptions::NotSupportedException, "Storm gave no certificate for " << formula << ".");
        auto& certificate_result = result->template asExplicitCertificateCheckResult<ValueType>();
        CertifiedBounds<ValueType> bounds;
        bounds.valid = certificate_result.checkValidity(*model);
        auto const certificate = certificate_result.getCertificate().toJson();
        bounds.lower = readSide<ValueType>(certificate, "lower");
        bounds.upper = readSide<ValueType>(certificate, "upper");
        return bounds;
    }

    template<typename ValueType>
    bool certifyResult(
        storm::Environment const& env, std::shared_ptr<storm::models::sparse::Model<ValueType>> const& model, storm::logic::Formula const& formula,
        storm::modelchecker::ExplicitQuantitativeCheckResult<ValueType>& result
    ) {
        result.clearBounds();
        CertifiedBounds<ValueType> bounds = certifiedBounds(env, model, formula);
        if(!bounds.valid) {
            return false;
        }
        auto& values = result.getValueVector();
        STORM_LOG_THROW(values.size() == model->getNumberOfStates(), storm::exceptions::NotSupportedException, "The result must be for all states.");
        for(uint64_t state = 0; state < values.size(); ++state) {
            if(!bounds.lower.empty() && values[state] < bounds.lower[state]) {
                values[state] = bounds.lower[state];
            }
            if(!bounds.upper.empty() && values[state] > bounds.upper[state]) {
                values[state] = bounds.upper[state];
            }
        }
        storm::solver::SolutionBounds<ValueType> solution_bounds;
        if(!bounds.lower.empty()) {
            solution_bounds.lower = std::move(bounds.lower);
        }
        if(!bounds.upper.empty()) {
            solution_bounds.upper = std::move(bounds.upper);
        }
        result.setBounds(std::move(solution_bounds));
        return true;
    }

    bool isCertifiable(storm::logic::Formula const& formula) {
        if(formula.isProbabilityOperatorFormula()) {
            auto const& path = formula.asProbabilityOperatorFormula().getSubformula();
            return path.isEventuallyFormula() || path.isUntilFormula();
        }
        if(formula.isRewardOperatorFormula()) {
            return formula.asRewardOperatorFormula().getSubformula().isReachabilityRewardFormula();
        }
        if(formula.isTimeOperatorFormula()) {
            return formula.asTimeOperatorFormula().getSubformula().isReachabilityTimeFormula();
        }
        return false;
    }

    void setCertificateMethod(storm::Environment& env, std::string const& method, bool topological) {
        env.modelchecker().certificate().setAlgorithm(storm::certificateAlgorithmFromString(method));
        env.modelchecker().certificate().setUseTopological(topological);
    }

    template CertifiedBounds<double> certifiedBounds<double>(
        storm::Environment const&, std::shared_ptr<storm::models::sparse::Model<double>> const&, storm::logic::Formula const&);
    template bool certifyResult<double>(
        storm::Environment const&, std::shared_ptr<storm::models::sparse::Model<double>> const&, storm::logic::Formula const&,
        storm::modelchecker::ExplicitQuantitativeCheckResult<double>&);
}
