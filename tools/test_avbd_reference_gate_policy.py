"""Fast, dependency-free checks for the solver-role gate contract.

This is intentionally a small unit test rather than another physics fixture.
The expensive fixtures verify solver behavior; these checks verify that a
reference solver failure cannot accidentally become an AVBD acceptance
decision in the orchestration layer.
"""

from __future__ import annotations

import ast
import importlib
import inspect
from pathlib import Path
import unittest

import custom_geometry_contact_runner as custom_geometry
import tendon_runner as tendon
import tendon_modes_runner as tendon_modes
import vehicle_command_cycle_runner as vehicle_cycles
from avbd_runner_common import (
    RunSpec,
    is_reference_solver,
    physical_gate_enabled,
    physical_expectation_for_solver,
    specs_for,
    validate_solver_result,
)


TOOLS_DIR = Path(__file__).resolve().parent
# These are the roles that may expose a reference solver.  ``baseline`` is
# retained by a few older runners as an observational alias, so it must be
# audited just like the explicit reference/comparison names.
REFERENCE_MODES = ("reference", "authority", "comparison", "baseline")
REFERENCE_PHYSICAL_RUNNERS = (
    "run_snippet_bvh_structure_headless.py",
    "run_snippet_custom_convex_headless.py",
    "run_snippet_split_fetch_results_headless.py",
    "run_snippet_splitsim_headless.py",
)

def _factory_reference_violations() -> list[str]:
    """Exercise lightweight runner factories against the role contract.

    The source audit below catches literal constructor mistakes.  This second
    audit covers factories that compute their lane and expectation through
    variables (the common ``"PASS" if mode == "acceptance"`` pattern), which
    cannot be proven by a literal-only AST walk.  Only no-configuration
    factories are called; process launchers and physics fixtures are never
    started by this unit test.
    """

    violations: list[str] = []
    for path in sorted(TOOLS_DIR.glob("run_*.py")):
        try:
            module = importlib.import_module(path.stem)
        except Exception:
            # A platform-specific runner may not be importable in a minimal
            # test environment.  Its literal source is still audited below.
            continue
        # Keep this discovery broad on purpose.  New runners often introduce
        # a named ``*_specs`` helper instead of extending the shared factory
        # list.  Missing one here would allow a computed TGS/PGS expectation
        # to bypass the policy audit while all existing tests remain green.
        factories = [
            (name, factory)
            for name, factory in inspect.getmembers(module, inspect.isfunction)
            if name in {"specs", "make_specs", "authority_specs"}
            or name.endswith("_specs")
        ]
        for name, factory in sorted(factories):
            try:
                parameters = inspect.signature(factory).parameters
            except (TypeError, ValueError):
                continue
            required = [
                parameter
                for parameter in parameters.values()
                if parameter.default is inspect.Parameter.empty
                and parameter.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            if len(required) > 1 or any(
                parameter.kind
                in (
                    inspect.Parameter.VAR_POSITIONAL,
                    inspect.Parameter.VAR_KEYWORD,
                )
                for parameter in parameters.values()
            ):
                continue
            modes = REFERENCE_MODES if required else (None,)
            for mode in modes:
                try:
                    produced = factory() if mode is None else factory(mode)
                    specs = tuple(produced)
                except Exception:
                    continue
                for spec in specs:
                    solver = str(getattr(spec, "solver", "")).casefold()
                    if solver not in {"tgs", "pgs"}:
                        continue
                    expected_status = getattr(spec, "expected_status", None)
                    expected_reason = getattr(spec, "expected_reason", None)
                    expect_pass = getattr(spec, "expect_pass", None)
                    if (
                        expected_status is not None
                        or expected_reason is not None
                        or expect_pass is not None
                    ):
                        violations.append(
                            f"{path.name}:{name}({mode!r}) "
                            f"solver={solver!r} expected_status={expected_status!r} "
                            f"expected_reason={expected_reason!r} "
                            f"expect_pass={expect_pass!r}"
                        )
    return violations


def _literal(node: ast.AST) -> object:
    """Return a literal value, or ``None`` when the expression is dynamic."""

    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError):
        return None


def _run_spec_fields(tree: ast.Module) -> list[str] | None:
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name != "RunSpec":
            continue
        return [
            item.target.id
            for item in node.body
            if isinstance(item, ast.AnnAssign)
            and isinstance(item.target, ast.Name)
        ]
    return None


def _reference_status_violations() -> list[str]:
    """Find literal reference lanes carrying a physical status expectation.

    Most runners keep their own ``RunSpec`` shape, so this inexpensive source
    audit complements the shared helper tests.  Dynamic factories are covered
    by their role-specific tests; this catches the easy-to-miss direct form
    before it can become a hard TGS/PGS gate.
    """

    violations: list[str] = []
    for path in sorted(TOOLS_DIR.glob("*.py")):
        if path.name in {Path(__file__).name, "avbd_runner_common.py"}:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError):
            continue
        fields = _run_spec_fields(tree)
        if (
            not fields
            or "solver" not in fields
            or "expected_status" not in fields
        ):
            continue
        solver_index = fields.index("solver")
        status_index = fields.index("expected_status")
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "RunSpec"
            ):
                continue
            positional = node.args
            solver_node = (
                positional[solver_index]
                if len(positional) > solver_index
                else next(
                    (
                        keyword.value
                        for keyword in node.keywords
                        if keyword.arg == "solver"
                    ),
                    ast.Constant(None),
                )
            )
            status_node = (
                positional[status_index]
                if len(positional) > status_index
                else next(
                    (
                        keyword.value
                        for keyword in node.keywords
                        if keyword.arg == "expected_status"
                    ),
                    ast.Constant(None),
                )
            )
            solver = _literal(solver_node)
            status = _literal(status_node)
            if solver in {"tgs", "pgs"} and status is not None:
                violations.append(
                    f"{path.name}:{node.lineno} "
                    f"solver={solver!r} expected_status={status!r}"
                )
    return violations


class ReferenceGatePolicyTests(unittest.TestCase):
    def test_physical_expectation_is_solver_owned(self) -> None:
        self.assertEqual(
            physical_expectation_for_solver("tgs"),
            (None, None),
        )
        self.assertEqual(
            physical_expectation_for_solver("pgs", "FAIL", "fixture"),
            (None, None),
        )
        self.assertEqual(
            physical_expectation_for_solver("avbd"),
            ("PASS", "none"),
        )

    def test_physical_witnesses_are_reference_observations(self) -> None:
        self.assertFalse(physical_gate_enabled("tgs", None))
        self.assertFalse(physical_gate_enabled("pgs", None))
        self.assertFalse(physical_gate_enabled("tgs", "PASS"))
        self.assertTrue(physical_gate_enabled("avbd", "PASS"))
        self.assertTrue(physical_gate_enabled("avbd", "FAIL"))

    def test_physical_witness_runners_use_shared_role_gate(self) -> None:
        for filename in REFERENCE_PHYSICAL_RUNNERS:
            source = (TOOLS_DIR / filename).read_text(encoding="utf-8")
            self.assertIn(
                "physical_gate_enabled",
                source,
                filename,
            )

    def test_runner_specs_never_hard_gate_literal_reference_lanes(self) -> None:
        self.assertEqual(_reference_status_violations(), [])

    def test_runner_factories_never_hard_gate_reference_lanes(self) -> None:
        self.assertEqual(_factory_reference_violations(), [])

    def test_configured_factories_keep_reference_lanes_observational(self) -> None:
        """Cover factories whose config argument prevents generic probing.

        The source audit catches literal ``RunSpec`` construction, but the
        normal factory audit intentionally skips functions with more than one
        required argument.  Exercise those two shared factories explicitly so
        a future mode refactor cannot turn a TGS/PGS lane into an AVBD gate.
        """

        custom_config = custom_geometry.CustomGeometryContactConfig(
            executable="unused",
            snippet="unused",
            output_tag="unused",
            cases=("case",),
        )
        tendon_config = tendon.TendonConfig(
            executable="unused",
            snippet="unused",
            output_tag="unused",
            cases=("case",),
            required_fields={},
        )
        for mode in REFERENCE_MODES:
            for spec in custom_geometry.specs(custom_config, mode):
                if is_reference_solver(spec.solver):
                    self.assertIsNone(spec.expected_status, spec.name)
            for spec in tendon.specs(tendon_config, mode):
                if is_reference_solver(spec.solver):
                    self.assertIsNone(spec.expected_status, spec.name)

    def test_shared_mode_factories_keep_reference_lanes_observational(self) -> None:
        """Cover shared factories that use a boolean physical expectation.

        ``TendonModes`` predates the common ``expected_status`` contract and
        stores the same decision in ``expect_pass``.  Vehicle command-cycle
        specs use the common field but are maintained by a separate shared
        harness.  Both must remain observational for TGS in reference and
        authority modes, otherwise a TGS physical failure can reject an AVBD
        acceptance job before the AVBD lanes are evaluated.
        """

        fixture = tendon_modes.ModeFixture(
            name="fixture",
            case_name="case",
            cli_args={},
            required_fields={},
        )
        config = tendon_modes.TendonModesConfig(
            executable="unused",
            snippet="unused",
            output_tag="unused",
            fixtures=(fixture,),
            allowed_failure_reasons=frozenset(),
        )
        for mode in REFERENCE_MODES:
            for spec in tendon_modes.specs(config, mode):
                if is_reference_solver(spec.solver):
                    self.assertIsNone(spec.expect_pass, spec.name)
            for spec in vehicle_cycles.specs(mode):
                if is_reference_solver(spec.solver):
                    self.assertIsNone(spec.expected_status, spec.name)

    def test_reference_status_is_observational(self) -> None:
        fields = {
            "solver": "tgs",
            "status": "FAIL",
            "reason": "physical_fixture_failure",
        }
        self.assertEqual(
            validate_solver_result(fields, 1, None),
            [],
        )

    def test_reference_failure_requires_only_self_consistent_exit(self) -> None:
        fields = {
            "solver": "tgs",
            "status": "FAIL",
            "reason": "physical_fixture_failure",
        }
        self.assertEqual(validate_solver_result(fields, 1, None), [])
        self.assertEqual(
            validate_solver_result(fields, 0, None),
            ["exit code 0, expected 1"],
        )

    def test_aggregate_reference_marker_has_no_process_exit_gate(self) -> None:
        fields = {
            "solver": "tgs",
            "status": "FAIL",
            "reason": "physical_fixture_failure",
        }
        self.assertEqual(validate_solver_result(fields, None, None), [])
        self.assertEqual(
            validate_solver_result(
                {"solver": "avbd", "status": "PASS", "reason": "none"},
                None,
                "PASS",
            ),
            [],
        )

    def test_reference_lane_cannot_prescribe_status(self) -> None:
        with self.assertRaises(ValueError):
            RunSpec("tgs", "parallel", "PASS")

    def test_common_modes_never_hard_gate_reference_solver(self) -> None:
        for mode in ("authority", "reference", "baseline"):
            for spec in specs_for(mode):
                if is_reference_solver(spec.solver):
                    self.assertIsNone(spec.expected_status)


if __name__ == "__main__":
    unittest.main()
