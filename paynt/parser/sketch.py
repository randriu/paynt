from __future__ import annotations

import dataclasses
from typing import Any

import stormpy
import payntbind

import paynt.model.model_builder
import paynt.colored_mdp
import paynt.parameter_space.parameter_space
import paynt.mdp_family
import paynt.mdp_family.task
import paynt.pomdp
import paynt.pomdp.task
import paynt.pomdp.posmg
import paynt.pomdp.posmg.task
import paynt.specification.property
import paynt.task
import paynt.utils.error_handling

from paynt.dt import DtColoredMdpFactory
import paynt.dt.dtnest.task

from paynt.parser.prism_parser import PrismParser
from paynt.parser.jani_parser import JaniParser
from paynt.parser.drn_parser import DrnParser
from paynt.parser.jani import JaniUnfolder

from ._utils import substitute_suffix, make_rewards_action_based

import os
import codecs
import json

import logging

logger = logging.getLogger(__name__)


def _is_text_file(path: str) -> bool:
    """Whether a file starts like text.

    A UMB file is an archive, and Storm prints an error for any other file that it tries to open as one.
    """
    with open(path, "rb") as file:
        head = file.read(4096)
    try:
        # the last character may be cut off
        codecs.getincrementaldecoder("utf-8")().decode(head)
    except UnicodeDecodeError:
        return False
    return b"\0" not in head


def _dataclass_task_kwargs(cls: type, task_kwargs: dict[str, Any]) -> dict[str, Any]:
    """load_sketch doesn't know which feature a sketch needs until it has parsed it, so task_kwargs carries every feature's CLI options at once; each feature
    specific task is a plain dataclass with no **kwargs catch-all of its own -- this keeps only the keys the target dataclass actually declares as real
    constructor (init=True) fields."""
    field_names = {f.name for f in dataclasses.fields(cls) if f.init}
    return {key: value for key, value in task_kwargs.items() if key in field_names}


class Sketch:
    @classmethod
    def load_sketch(
        cls,
        sketch_path: str,
        properties_path: str | None,
        export: str | None = None,
        relative_error: float = 0,
        precision: float = 1e-4,
        constraint_bound: Any = None,
        use_exact: bool = False,
        task_kwargs: dict[str, Any] | None = None,
        sound: bool = False,
        certify: bool = False,
        conditional_algorithm: str = "default",
        dtmc_precision: float = 1e-6,
        properties: str | None = None,
    ) -> tuple[Any, paynt.task.SynthesisTask]:
        """:param properties: the properties as text (see PrismParser.parse_specification), read instead of the file properties_path"""
        # this function's real types are heavily branch-dependent (which of the PRISM/DRN/Cassandra parsers
        # ran, and, for PRISM, whether the sketch had parameters) -- kept as Any/Optional rather than forcing
        # every branch's read site to re-narrow a handful of mutually-exclusive control-flow paths
        prism: Any = None
        family_type: str | None = None  # "DTMC", "MDP" or "POMDP": the type of the program of a sketch with holes
        explicit_model: Any = None
        specification: paynt.specification.property.Specification | None = None
        parameter_space: paynt.parameter_space.parameter_space.ParameterSpace | None = None
        coloring: Any = None
        jani_unfolder: JaniUnfolder | None = None
        decpomdp_manager: Any = None
        obs_evaluator: Any = None

        cls.set_model_checking(precision, sound, certify, conditional_algorithm, dtmc_precision)

        # check path
        if not os.path.isfile(sketch_path):
            raise paynt.utils.error_handling.InvalidInputError(f"the sketch file {sketch_path} does not exist")
        logger.info(f"loading sketch from {sketch_path} ...")

        filetype = None
        prism_error: SyntaxError | None = None
        if filetype is None and not _is_text_file(sketch_path):
            try:
                logger.info("assuming sketch in UMB format...")
                explicit_model = stormpy.build_model_from_umb(sketch_path)
                filetype = "umb"
            except paynt.utils.error_handling.PayntError:
                raise
            except Exception as e:
                logger.debug(f"not a UMB file: {e}")
        if filetype is None:
            try:
                logger.info("assuming sketch in JANI format...")
                family_type, explicit_model, specification, parameter_space, coloring, jani_unfolder = JaniParser.read_jani(
                    sketch_path, properties_path, relative_error, use_exact, properties
                )
                filetype = "jani"
            except SyntaxError as e:
                logger.debug(f"not a JANI file: {e}")
        if filetype is None:
            try:
                logger.info("assuming sketch in PRISM format...")
                prism, explicit_model, specification, parameter_space, coloring, jani_unfolder, obs_evaluator = PrismParser.read_prism(
                    sketch_path, properties_path, relative_error, use_exact, properties
                )
                family_type = {
                    stormpy.io.PrismModelType.DTMC: "DTMC",
                    stormpy.io.PrismModelType.MDP: "MDP",
                    stormpy.io.PrismModelType.POMDP: "POMDP",
                }.get(prism.model_type)
                filetype = "prism"
            except SyntaxError as e:
                prism_error = e
                logger.debug(f"not a PRISM file: {e}")
        if filetype is None:
            try:
                logger.info("assuming sketch in DRN format...")
                explicit_model = paynt.model.model_builder.ModelBuilder.from_drn(sketch_path, use_exact)
                filetype = "drn"
                project_path = os.path.dirname(sketch_path)
                valuations_filename = "state-valuations.json"
                valuations_path = project_path + "/" + valuations_filename
                state_valuations = None
                if os.path.exists(valuations_path) and os.path.isfile(valuations_path):
                    with open(valuations_path) as file:
                        state_valuations = json.load(file)
                if state_valuations is not None:
                    if use_exact:
                        raise paynt.utils.error_handling.UnsupportedError("exact synthesis (--exact) is not supported with state valuations")
                    logger.info(f"found state valuations in {valuations_path}, adding to the model...")
                    explicit_model = payntbind.synthesis.addStateValuations(explicit_model, state_valuations)
            except paynt.utils.error_handling.PayntError:
                raise
            except Exception as e:
                logger.debug(f"not a DRN file: {e}")
        if filetype is None:
            try:
                logger.info("assuming sketch in Cassandra format...")
                decpomdp_manager = payntbind.synthesis.parse_decpomdp(sketch_path)
                if constraint_bound is not None:
                    decpomdp_manager.set_constraint(constraint_bound)
                if decpomdp_manager is None:
                    raise SyntaxError
                explicit_model = decpomdp_manager.construct_pomdp()
                if constraint_bound is not None or properties is not None or (properties_path is not None and os.path.isfile(properties_path)):
                    # given properties or a properties file, when it exists, take precedence over the model's own discount
                    # factor (e.g. it may specify its own Cdiscount=X) -- constraint_bound always needs one,
                    # since there's no model-inferable default for a constraint's own threshold
                    specification = PrismParser.parse_specification(properties_path, relative_error, use_exact=use_exact, properties=properties)
                    # every Cassandra-derived model has a synthetic, zero-reward initial state (see
                    # DecPomdp.cpp) that silently eats one extra discount factor under Cdiscount -- correct
                    # for it on every discounted-reward property, reading the value from the formula itself
                    # (not decpomdp_manager.discount_factor) since the user's own file may override it.
                    for prop in specification.all_properties():
                        if prop.is_discounted_reward:
                            prop.discount_factor_correction = prop.extract_discount_factor_from_formula()
                else:
                    optimality = paynt.specification.property.construct_discounted_reward_property(
                        decpomdp_manager.reward_model_name, decpomdp_manager.reward_minimizing, decpomdp_manager.discount_factor, relative_error
                    )
                    # same correction as above, but the discount value is already known here directly --
                    # no need to parse it back out of the formula this function just built.
                    optimality.discount_factor_correction = decpomdp_manager.discount_factor
                    specification = paynt.specification.property.Specification([optimality])
                filetype = "cassandra"
            except SyntaxError as e:
                logger.debug(f"not a Cassandra file: {e}")

        if filetype is None:
            reason = "" if prism_error is None else f"; as a PRISM file: {prism_error.__cause__ or prism_error}"
            raise paynt.utils.error_handling.InvalidInputError(f"cannot read the sketch {sketch_path} as a PRISM, JANI, UMB, DRN or Cassandra file{reason}")
        if filetype in ["umb", "drn"]:
            # not while trying the formats: a property that does not parse would read as a model in none of them
            specification = PrismParser.parse_specification(properties_path, relative_error, use_exact=use_exact, properties=properties)
        assert specification is not None
        logger.info("sketch parsing OK")

        explicit_model = cls.prepare_model(explicit_model, specification, use_exact, has_holes=parameter_space is not None)
        if export is not None:
            Sketch.export(export, sketch_path, jani_unfolder, explicit_model)
            logger.info("export OK, aborting...")
            exit(0)
        return cls.factory_and_task(
            explicit_model, specification, task_kwargs, use_exact, parameter_space, coloring, family_type, obs_evaluator, decpomdp_manager
        )

    @classmethod
    def load_model(
        cls,
        explicit_model: Any,
        properties: str,
        parameter_space: paynt.parameter_space.parameter_space.ParameterSpace | None = None,
        coloring: Any = None,
        relative_error: float = 0,
        precision: float = 1e-4,
        task_kwargs: dict[str, Any] | None = None,
        sound: bool = False,
        certify: bool = False,
        conditional_algorithm: str = "default",
        dtmc_precision: float = 1e-6,
    ) -> tuple[Any, paynt.task.SynthesisTask]:
        """As load_sketch, for a sparse model of stormpy, with a coloring over parameter_space if they are given (then it is a colored MDP as it is)."""
        cls.set_model_checking(precision, sound, certify, conditional_algorithm, dtmc_precision)
        paynt.utils.error_handling.require_choice_labels(explicit_model)
        use_exact = explicit_model.is_exact
        specification = PrismParser.parse_specification(None, relative_error, use_exact=use_exact, properties=properties)
        explicit_model = cls.prepare_model(explicit_model, specification, use_exact)
        family_type = None if parameter_space is None else "DTMC"
        return cls.factory_and_task(explicit_model, specification, task_kwargs, use_exact, parameter_space, coloring, family_type)

    @classmethod
    def set_model_checking(cls, precision: float, sound: bool, certify: bool, conditional_algorithm: str, dtmc_precision: float) -> None:
        """Set how the models of the sketch are checked, before its properties are read."""
        paynt.specification.property.Property.model_checking_precision = precision
        paynt.specification.property.Property.dtmc_precision = dtmc_precision
        paynt.specification.property.Property.sound = sound or certify
        paynt.specification.property.Property.certify = certify
        paynt.specification.property.Property.conditional_algorithm = conditional_algorithm

    @classmethod
    def prepare_model(cls, explicit_model: Any, specification: paynt.specification.property.Specification, use_exact: bool, has_holes: bool = False) -> Any:
        """The model with a label for every choice and the rewards on its choices, checked against the specification, whose until formulas are simplified.

        :param has_holes: whether several choices of a state may have the same action, for different options of the holes
        """
        paynt.specification.property.Property.initialize(use_exact)
        updated = payntbind.synthesis.addMissingChoiceLabels(explicit_model)
        if updated is not None:
            explicit_model = updated
        row_groups, labeling = explicit_model.nondeterministic_choice_indices, explicit_model.choice_labeling
        if not has_holes and not payntbind.synthesis.assertChoiceLabelingIsCanonic(row_groups, labeling, False):
            logger.warning("WARNING: choice labeling for the model is not canonic")

        make_rewards_action_based(explicit_model)
        logger.debug(f"constructed explicit model having {explicit_model.nr_states} states and {explicit_model.nr_choices} choices")

        paynt.utils.error_handling.require_labels_and_reward_models(specification, explicit_model)
        specification.transform_until_to_eventually(explicit_model)
        negative = specification.properties_with_negative_rewards(explicit_model)
        settings = paynt.specification.property.Property
        paynt.utils.error_handling.require_no_negative_rewards_in_sound_mode(negative, settings.sound, settings.certify)
        if negative:
            paynt.specification.property.Property.set_negative_rewards(use_exact)
        logger.info(f"found the following specification {specification}")
        return explicit_model

    @classmethod
    def factory_and_task(
        cls,
        explicit_model: Any,
        specification: paynt.specification.property.Specification,
        task_kwargs: dict[str, Any] | None = None,
        use_exact: bool = False,
        parameter_space: paynt.parameter_space.parameter_space.ParameterSpace | None = None,
        coloring: Any = None,
        family_type: str | None = None,
        obs_evaluator: Any = None,
        decpomdp_manager: Any = None,
    ) -> tuple[Any, paynt.task.SynthesisTask]:
        """The factory of the colored MDPs of a prepared model, of the kind that fits the model, and the task.

        :param family_type: with a parameter_space: "DTMC", "MDP" or "POMDP", what a value of all the parameters leaves of the model
        """
        task_kwargs = task_kwargs or {}
        task = paynt.task.SynthesisTask.from_specification(specification, use_exact=use_exact, **task_kwargs)

        colored_mdp_factory: Any
        build_task: Any
        if parameter_space is not None:
            if family_type == "DTMC":
                colored_mdp = paynt.colored_mdp.ColoredMdp(explicit_model, parameter_space, coloring, use_exact=use_exact)
                colored_mdp_factory = paynt.colored_mdp.IdentityColoredMdpFactory(colored_mdp, task)
            elif family_type == "MDP":
                build_task = paynt.mdp_family.task.MdpFamilyTask(**_dataclass_task_kwargs(paynt.mdp_family.task.MdpFamilyTask, task_kwargs))
                colored_mdp_factory = paynt.mdp_family.MdpFamilyColoredMdpFactory(explicit_model, parameter_space, coloring, build_task, use_exact=use_exact)
            elif family_type == "POMDP":
                build_task = paynt.mdp_family.task.MdpFamilyTask(**_dataclass_task_kwargs(paynt.mdp_family.task.MdpFamilyTask, task_kwargs))
                colored_mdp_factory = paynt.mdp_family.PomdpFamilyColoredMdpFactory(
                    explicit_model, parameter_space, coloring, build_task, obs_evaluator, use_exact=use_exact
                )
        else:
            # assert explicit_model.is_nondeterministic_model, "expected nondeterministic model"
            if decpomdp_manager is not None and decpomdp_manager.num_agents > 1:
                paynt.utils.error_handling.require_no_tree_depth("tree_depth" in task_kwargs, "Dec-POMDPs")
                build_task = paynt.pomdp.task.PomdpTask(**_dataclass_task_kwargs(paynt.pomdp.task.PomdpTask, task_kwargs))
                colored_mdp_factory = paynt.pomdp.decpomdp.DecPomdpColoredMdpFactory(decpomdp_manager, build_task, use_exact=use_exact)
            elif payntbind.synthesis.Posmg.is_instantiation(explicit_model):
                paynt.utils.error_handling.require_no_tree_depth("tree_depth" in task_kwargs, "POSMGs")
                build_task = paynt.pomdp.posmg.task.PosmgTask(**_dataclass_task_kwargs(paynt.pomdp.posmg.task.PosmgTask, task_kwargs))
                colored_mdp_factory = paynt.pomdp.posmg.PosmgColoredMdpFactory(explicit_model, build_task, specification, use_exact=use_exact)
            elif not explicit_model.is_partially_observable or "tree_depth" in task_kwargs:
                # a POMDP gets a tree over its observations instead of an FSC when a tree depth is given;
                # always use the more capable DtNestTask (a strict superset of DtTask) since at
                # this point we don't yet know whether the caller intends to run dtnest or plain AR on this
                # sketch
                build_task = paynt.dt.dtnest.task.DtNestTask(**_dataclass_task_kwargs(paynt.dt.dtnest.task.DtNestTask, task_kwargs))
                colored_mdp_factory = DtColoredMdpFactory(explicit_model, build_task, use_exact=use_exact)
            else:
                build_task = paynt.pomdp.task.PomdpTask(**_dataclass_task_kwargs(paynt.pomdp.task.PomdpTask, task_kwargs))
                colored_mdp_factory = paynt.pomdp.PomdpColoredMdpFactory(explicit_model, build_task, decpomdp_manager, use_exact=use_exact)
        return colored_mdp_factory, task

    @classmethod
    def export(cls, export: str, sketch_path: str, jani_unfolder: JaniUnfolder | None, explicit_model: Any) -> None:
        if export == "jani":
            assert jani_unfolder is not None, "jani unfolder was not used"
            output_path = substitute_suffix(sketch_path, ".", "jani")
            jani_unfolder.write_jani(output_path)
        if export == "drn":
            output_path = substitute_suffix(sketch_path, ".", "drn")
            stormpy.io.export_to_drn(explicit_model, output_path)
        if export == "pomdp":
            assert explicit_model.is_nondeterministic_model and explicit_model.is_partially_observable, "cannot '--export pomdp' with non-POMDP sketches"
            output_path = substitute_suffix(sketch_path, ".", "pomdp")
            property_path = substitute_suffix(sketch_path, "/", "props.pomdp")
            DrnParser.write_model_in_pomdp_solve_format(explicit_model, output_path, property_path)
