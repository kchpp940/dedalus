"""Dedalus testing module."""

import os
import pytest
import pathlib


file = pathlib.Path(__file__)
root = file.parent
testpath = str(root)
contracts_test_file = str(root / "test_solver_contracts.py")

def base_cmd():
    workers = os.getenv("PYTEST_WORKERS", "auto")
    ignore_options = [f"--ignore={testpath}/test_spherical_ncc.py", f"--ignore={testpath}/test_cylinder_ncc.py"]
    xdist_options = [f"-n={workers}", "--dist=worksteal"]
    return ignore_options + xdist_options

def test(report=False):
    """Run tests."""
    cmd = base_cmd()
    cmd.extend(["--benchmark-disable"])
    if report:
        cmd.append("--junitxml=dedalus-test-junit.xml")
    return pytest.main(cmd + [testpath])

def bench():
    """Run benchmarks."""
    cmd = base_cmd()
    cmd.extend(["--benchmark-only"])
    return pytest.main(cmd + [testpath])

def cov():
    """Print test coverage."""
    cmd = base_cmd()
    cmd.extend(["--benchmark-disable", "--cov=dedalus.core"])
    return pytest.main(cmd + [testpath])

def contracts(report=False):
    """
    Run solver contract tests.
    
    These tests verify critical contracts between:
    - Problem building and solver execution
    - Evaluator handler scheduling (DictionaryHandler/FileHandler/SystemHandler)
    - Future evaluation caching mechanism
    - Field layout/scales immutability during evaluation
    - GlobalFlowProperty/CFL diagnostic tools working through evaluator tasks
    
    Coverage:
    - IVP/LBVP/NLBVP F_handler registration in evaluator.handlers
    - Consistent scheduling semantics across all handler types
    - Future caching mechanism (id-based caching, store_last configuration)
    - Field scales/layout immutability during solver step/handler processing
    - GlobalFlowProperty/CFL integration with evaluator and MPI reducer
    """
    cmd = ["--benchmark-disable"]
    if report:
        cmd.append("--junitxml=dedalus-contracts-junit.xml")
    return pytest.main(cmd + ["-v", contracts_test_file])
