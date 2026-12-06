import types

import paynt.parameter_space.parameter_space
import paynt.specification.property_result
import paynt.synthesizer.search_node


def _parameter_space_with_two_binary_parameters():
    parameter_space = paynt.parameter_space.parameter_space.ParameterSpace()
    parameter_space.add_parameter("x", ["a", "b"])
    parameter_space.add_parameter("y", ["c", "d"])
    return parameter_space


class _FakeConstraintsResult:
    undecided_constraints = []


class _FakeAnalysisResult:
    constraints_result = _FakeConstraintsResult()
    optimality_result = None


def _analysis_result_with_best_case(best_case):
    analysis_result = _FakeAnalysisResult()
    primary = types.SimpleNamespace(optimistic_value=best_case)
    analysis_result.optimality_result = paynt.specification.property_result.MdpOptimalityResult(None, primary=primary)  # type: ignore[arg-type]
    return analysis_result


def test_a_node_inherits_the_last_best_case_of_the_objective_known():
    root = paynt.synthesizer.search_node.SearchNode(_parameter_space_with_two_binary_parameters())
    root.analysis_result = _analysis_result_with_best_case(2.0)
    children = root.split(0, [[0], [1]])
    assert children[0].parent_info.objective_bound == 2.0
    # a decision without a value has no best case
    children[0].analysis_result = _analysis_result_with_best_case(None)
    grandchildren = children[0].split(1, [[0], [1]])
    assert grandchildren[0].parent_info.objective_bound == 2.0


def test_the_bound_of_several_nodes_is_the_best_one_unless_one_is_unknown():
    root = paynt.synthesizer.search_node.SearchNode(_parameter_space_with_two_binary_parameters())
    root.analysis_result = _analysis_result_with_best_case(2.0)
    left, right = root.split(0, [[0], [1]])
    right.analysis_result = _analysis_result_with_best_case(3.0)
    nodes = [left, *right.split(1, [[0], [1]])]
    assert paynt.synthesizer.search_node.SearchNode.objective_bound(nodes, minimizing=True) == 2.0
    assert paynt.synthesizer.search_node.SearchNode.objective_bound(nodes, minimizing=False) == 3.0
    assert paynt.synthesizer.search_node.SearchNode.objective_bound([*nodes, root], minimizing=True) is None


class TestSearchNode:
    def test_split_produces_children_with_incremented_refinement_depth_and_shared_parent_info(self):
        """Every child of a split gets the same ParentInfo, a snapshot of the parent."""
        parent = paynt.synthesizer.search_node.SearchNode(_parameter_space_with_two_binary_parameters())
        parent.selected_choices = [True, False]
        parent.analysis_result = _FakeAnalysisResult()
        children = parent.split(0, [[0], [1]])
        assert len(children) == 2
        for child in children:
            assert child.refinement_depth == 1
            # constraint_indices comes from the parent's analysis result (which constraints are still
            # undecided), not copied unchanged from the parent node's own constraint_indices
            assert child.constraint_indices == _FakeConstraintsResult.undecided_constraints
            assert child.parent_info is not None
            assert child.parent_info.selected_choices == [True, False]
        # every child shares the identical ParentInfo object, not independent copies
        assert children[0].parent_info is children[1].parent_info
        # the split itself only narrows the value (native), not the node's own search state
        assert children[0].parameter_space.parameter_options(0) == [0]
        assert children[1].parameter_space.parameter_options(0) == [1]

    def test_split_produces_children_of_the_same_concrete_type(self):
        """DtSearchNode/PolicyTreeNode rely on split() constructing children via type(self), not a hardcoded SearchNode, so a subclass's own extra fields (e.g.
        scheduler_choices) get properly initialized on every child without split() needing to know about them."""

        class FakeSearchNode(paynt.synthesizer.search_node.SearchNode):
            def __init__(self, parameter_space, parent_info=None):
                super().__init__(parameter_space, parent_info)
                self.extra = "default"

        parent = FakeSearchNode(_parameter_space_with_two_binary_parameters())
        parent.analysis_result = _FakeAnalysisResult()
        children = parent.split(0, [[0], [1]])
        assert all(isinstance(child, FakeSearchNode) for child in children)
        assert all(child.extra == "default" for child in children)

    def test_collect_parent_info_snapshots_undecided_constraints(self):
        analysis_result = _FakeAnalysisResult()
        analysis_result.constraints_result = _FakeConstraintsResult()
        analysis_result.constraints_result.undecided_constraints = [1, 2]

        node = paynt.synthesizer.search_node.SearchNode(_parameter_space_with_two_binary_parameters())
        node.selected_choices = [True]
        node.refinement_depth = 3
        node.analysis_result = analysis_result

        parent_info = node.collect_parent_info()
        assert parent_info.selected_choices == [True]
        assert parent_info.refinement_depth == 3
        assert parent_info.constraint_indices == [1, 2]
        # DT-only fields default to None for every other caller
        assert parent_info.analysis_result is None
        assert parent_info.scheduler_choices is None
