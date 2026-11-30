#include "synthesis.h"

#include <storm/adapters/RationalNumberAdapter.h>
#include <storm/logic/Formula.h>
#include <storm/logic/UntilFormula.h>
#include <storm/logic/OperatorFormula.h>
#include <storm/logic/EventuallyFormula.h>
#include <storm/logic/RewardOperatorFormula.h>
#include <storm/logic/ProbabilityOperatorFormula.h>
#include <storm/logic/FormulaContext.h>

#include <storm/utility/initialize.h>
#include <storm/environment/solver/GmmxxSolverEnvironment.h>
#include <storm/environment/solver/SolverEnvironment.h>
#include <storm/storage/SparseMatrix.h>
#include <storm/models/sparse/Model.h>

#include <storm/languages/jani/TemplateEdge.h>

namespace synthesis {

template<typename ValueType>
std::shared_ptr<storm::logic::Formula> transformUntilToEventually(
    storm::logic::Formula const& formula
) {
    auto const& of = formula.asOperatorFormula();
    bool is_reward = of.isRewardOperatorFormula();

    auto ef = std::make_shared<storm::logic::EventuallyFormula>(
        of.getSubformula().asUntilFormula().getRightSubformula().asSharedPointer(),
        !is_reward ? storm::logic::FormulaContext::Probability : storm::logic::FormulaContext::Reward);

    std::shared_ptr<storm::logic::Formula> modified_formula;
    if(!is_reward) {
        modified_formula = std::make_shared<storm::logic::ProbabilityOperatorFormula>(ef, of.getOperatorInformation());
    } else {
        modified_formula = std::make_shared<storm::logic::RewardOperatorFormula>(ef, of.asRewardOperatorFormula().getRewardModelName(), of.getOperatorInformation());
    }

    return modified_formula;
}

template<typename ValueType>
void removeRewardModel(storm::models::sparse::Model<ValueType> & model, std::string const& reward_name) {
    model.removeRewardModel(reward_name);
}

bool janiTemplateEdgeAddTransientAssignment(storm::jani::TemplateEdge & template_edge, storm::jani::Assignment const& assignment, bool add_to_existing = false) {
    return template_edge.addTransientAssignment(assignment,add_to_existing);
}

void janiTemplateEdgeAddAssignments(storm::jani::TemplateEdge & template_edge, storm::jani::OrderedAssignments const& assignments) {
    for(auto const& assignment: assignments) {
        template_edge.addTransientAssignment(assignment);
    }
}

}


template<typename ValueType>
void define_helpers_vt(py::module& m) {
    m.def("remove_reward_model", &synthesis::removeRewardModel<ValueType>, py::arg("model"), py::arg("reward_name"));
    m.def("multiply_with_vector", [] (storm::storage::SparseMatrix<ValueType> const& matrix, std::vector<ValueType> const& vector) {
        std::vector<ValueType> result(matrix.getRowCount());
        matrix.multiplyWithVector(vector, result);
        return result;
    }, py::arg("matrix"), py::arg("vector"));
}

void define_helpers(py::module& m) {

    m.def("set_loglevel_off", []() { storm::utility::setLogLevel(l3pp::LogLevel::OFF); }, "set loglevel for storm to off");

    // MinMaxSolverEnvironment's own iteration cap bounds the *outer* policy-improvement loop of policy iteration, but
    // each outer iteration evaluates the current policy via an inner linear equation solve (gmmxx by default), which
    // has its own iteration cap. On a large model that inner solve can dominate the running time by itself, so it needs
    // capping too.
    m.def("set_max_iterations_gmmxx", [](storm::SolverEnvironment& senv, uint64_t value) {
        senv.gmmxx().setMaximalNumberOfIterations(value);
    });
    // gmmxx's default method (GMRES) also restarts its Krylov subspace every getRestartThreshold() iterations (see
    // GmmxxLinearEquationSolver.cpp's gmm::gmres call), a limit separate from setMaximalNumberOfIterations, so raising
    // the iteration cap alone does not stop a solve that ends at the restart threshold.
    m.def("set_restart_threshold_gmmxx", [](storm::SolverEnvironment& senv, uint64_t value) {
        senv.gmmxx().setRestartThreshold(value);
    });
    // the precision of the linear equation solvers (native, gmm++ and Eigen), which solve Markov chains; stormpy sets the native one only
    m.def("set_linear_equation_solver_precision", [](storm::SolverEnvironment& senv, storm::RationalNumber const& precision) {
        senv.setLinearEquationSolverPrecision(precision);
    }, py::arg("solver_environment"), py::arg("precision"));

    m.def("transform_until_to_eventually", &synthesis::transformUntilToEventually<double>, py::arg("formula"));
    define_helpers_vt<double>(m);
    define_helpers_vt<storm::RationalNumber>(m);

    m.def("janiTemplateEdgeAddAssignments", &synthesis::janiTemplateEdgeAddAssignments, py::arg("template_edge"), py::arg("assignments"));
}

