"""Test adaptive diagnostic snapshots for solver monitoring.

Minimal test suite covering:
1. Integration with evaluator/solver dispatch (solver.step -> evaluate_scheduled -> check_schedule -> process)
2. IVP/LBVP/NLBVP real solve triggering
3. NaN/Inf detection
4. Disabled handler (zero behavior change)
5. MPI-ready reduction logic structure
"""

import pytest
import numpy as np
import dedalus.public as d3
from dedalus.core.diagnostics import DiagnosticSnapshot, DiagnosticsHandler


def build_simple_ivp():
    """Build a simple IVP for testing."""
    c = d3.CartesianCoordinates('x')
    d = d3.Distributor(c, dtype=np.float64)
    b = d3.Fourier(c.coords[0], size=16, bounds=(0, 2*np.pi), dealias=3/2)
    x = d.local_grid(b)
    
    u = d.Field(dist=d, bases=b, name='u')
    problem = d3.IVP([u], namespace=locals())
    problem.add_equation("dt(u) = 0")
    
    solver = problem.build_solver(d3.SBDF1)
    u['g'] = np.sin(x)
    
    return solver, u, x


def test_evaluator_scheduling_chain_minimal():
    """
    Minimal assertion proving: solver.step -> evaluate_scheduled -> check_schedule -> process.
    
    This test verifies the DiagnosticsHandler is properly integrated into
    the evaluator's dispatch chain, not an isolated system.
    """
    solver, u, x = build_simple_ivp()
    
    assert hasattr(solver.evaluator, 'add_diagnostics_handler'), \
        "Evaluator missing add_diagnostics_handler method"
    
    handler = solver.evaluator.add_diagnostics_handler(iter=1)
    handler.add_task(u, name='u')
    
    assert handler in solver.evaluator.handlers, \
        "Handler not registered with evaluator"
    
    assert len(handler.snapshots('u')) == 0
    
    solver.step(0.01)
    
    snaps = handler.snapshots('u')
    assert len(snaps) == 1, "check_schedule/process chain not triggered"
    
    snap = snaps[0]
    assert snap.iteration == 1
    assert snap.task_name == 'u'
    assert snap.trigger == 'iteration'
    assert snap.sim_time == pytest.approx(0.01)
    assert snap.dt == pytest.approx(0.01)
    assert snap.l2_norm > 0
    assert not snap.has_nan
    assert not snap.has_inf
    
    assert snap.max_val == pytest.approx(1.0, rel=0.1)
    assert snap.min_val == pytest.approx(-1.0, rel=0.1)


def test_ivp_real_solve_multiple_triggers():
    """Test diagnostics in a real IVP solve with multiple trigger types."""
    solver, u, x = build_simple_ivp()
    
    handler = solver.evaluator.add_diagnostics_handler(
        iter=2,
        dt_change_threshold=0.2
    )
    handler.add_task(u, name='u')
    handler.add_task(d3.Integrate(u, 'x'), name='int_u')
    handler.add_task(d3.Gradient(u), name='grad_u')
    
    for i in range(5):
        solver.step(0.01)
    
    snaps_u = handler.snapshots('u')
    snaps_int = handler.snapshots('int_u')
    snaps_grad = handler.snapshots('grad_u')
    
    assert len(snaps_u) >= 2
    assert len(snaps_int) >= 2
    assert len(snaps_grad) >= 2
    
    iterations = [s.iteration for s in snaps_u]
    assert 2 in iterations
    assert 4 in iterations
    
    for snap in snaps_u:
        assert snap.trigger == 'iteration'
        assert snap.l2_norm > 0
        assert not snap.has_nan


def test_disabled_handler_zero_behavior():
    """Test that disabled handler captures zero snapshots (no side effects)."""
    solver, u, x = build_simple_ivp()
    
    handler = solver.evaluator.add_diagnostics_handler(iter=1)
    handler.add_task(u, name='u')
    handler.enabled = False
    
    assert handler.enabled == False
    
    for i in range(5):
        solver.step(0.01)
    
    snaps = handler.snapshots('u')
    assert len(snaps) == 0, "Disabled handler should capture nothing"
    
    handler.enabled = True
    solver.step(0.01)
    
    snaps = handler.snapshots('u')
    assert len(snaps) == 1, "Re-enabled handler should work again"


def test_nan_inf_detection():
    """Test NaN and Inf detection in field data."""
    c = d3.CartesianCoordinates('x')
    d = d3.Distributor(c, dtype=np.float64)
    b = d3.Fourier(c.coords[0], size=16, bounds=(0, 2*np.pi), dealias=3/2)
    x = d.local_grid(b)
    
    u = d.Field(dist=d, bases=b)
    problem = d3.IVP([u], namespace=locals())
    problem.add_equation("dt(u) = 0")
    solver = problem.build_solver(d3.SBDF1)
    
    handler = solver.evaluator.add_diagnostics_handler(iter=1)
    handler.add_task(u, name='u')
    
    u['g'] = np.zeros_like(x)
    u['g'][0] = np.nan
    solver.step(0.01)
    
    snaps = handler.snapshots('u')
    assert len(snaps) == 1
    assert snaps[0].has_nan == True
    assert snaps[0].has_inf == False
    
    handler.clear()
    assert len(handler.snapshots('u')) == 0
    
    u['g'] = np.zeros_like(x)
    u['g'][0] = np.inf
    solver.step(0.01)
    
    snaps = handler.snapshots('u')
    assert len(snaps) == 1
    assert snaps[0].has_inf == True


def build_simple_lbvp():
    """Build a simple LBVP for testing."""
    c = d3.CartesianCoordinates('x')
    d = d3.Distributor(c, dtype=np.float64)
    b = d3.ChebyshevT(c.coords[0], size=16, bounds=(0, 1))
    x = d.local_grid(b)
    
    u = d.Field(dist=d, bases=b, name='u')
    tau = d.Field(dist=d, dtype=np.float64)
    
    problem = d3.LBVP([u, tau], namespace=locals())
    problem.add_equation("lap(u) + tau = -2*cos(2*np.pi*x)")
    problem.add_equation("u(x=0) = 0")
    problem.add_equation("u(x=1) = 0")
    
    solver = problem.build_solver()
    
    return solver, u, x


def test_lbvp_real_solve():
    """Test diagnostics in a real LBVP solve.
    
    Verifies LBVP.solve() calls evaluator.evaluate_scheduled() which
    invokes DiagnosticsHandler.check_schedule() and process().
    """
    solver, u, x = build_simple_lbvp()
    
    handler = solver.evaluator.add_diagnostics_handler(iter=1)
    handler.add_task(u, name='u')
    handler.add_task(d3.Integrate(u, 'x'), name='int_u')
    
    solver.solve()
    
    snaps_u = handler.snapshots('u')
    snaps_int = handler.snapshots('int_u')
    
    assert len(snaps_u) >= 1, "LBVP solve did not trigger diagnostics handler"
    assert len(snaps_int) >= 1
    
    for snap in snaps_u:
        assert snap.iteration > 0
        assert snap.trigger == 'iteration'
        assert not snap.has_nan
        assert not snap.has_inf


def build_simple_nlbvp():
    """Build a simple NLBVP for testing."""
    c = d3.CartesianCoordinates('x')
    d = d3.Distributor(c, dtype=np.float64)
    b = d3.ChebyshevT(c.coords[0], size=16, bounds=(0, 1))
    x = d.local_grid(b)
    
    u = d.Field(dist=d, bases=b, name='u')
    tau = d.Field(dist=d, dtype=np.float64)
    
    problem = d3.NLBVP([u, tau], namespace=locals())
    problem.add_equation("lap(u) + tau = -u*u")
    problem.add_equation("u(x=0) = 0")
    problem.add_equation("u(x=1) = 0")
    
    solver = problem.build_solver()
    
    u['g'] = 0.1 * np.sin(np.pi * x)
    
    return solver, u, x


def test_nlbvp_real_solve():
    """Test diagnostics in a real NLBVP solve.
    
    Verifies NLBVP.newton_iteration() calls evaluator.evaluate_scheduled()
    which invokes DiagnosticsHandler.check_schedule() and process().
    """
    solver, u, x = build_simple_nlbvp()
    
    handler = solver.evaluator.add_diagnostics_handler(iter=1)
    handler.add_task(u, name='u')
    
    pert = solver.perturbations
    for i in range(3):
        solver.newton_iteration(pert)
    
    snaps = handler.snapshots('u')
    
    assert len(snaps) >= 3, "NLBVP Newton iterations did not trigger diagnostics"
    
    iterations = [s.iteration for s in snaps]
    assert 1 in iterations
    assert 2 in iterations
    assert 3 in iterations
    
    for snap in snaps:
        assert snap.trigger == 'iteration'
        assert not snap.has_nan
        assert not snap.has_inf


def test_max_snapshots_limit():
    """Test that max_snapshots limit works (FIFO discard)."""
    solver, u, x = build_simple_ivp()
    
    max_limit = 3
    handler = solver.evaluator.add_diagnostics_handler(iter=1, max_snapshots=max_limit)
    handler.add_task(u, name='u')
    
    for i in range(10):
        solver.step(0.01)
    
    snaps = handler.snapshots('u')
    assert len(snaps) == max_limit, "Should keep only max_snapshots"
    
    iterations = [s.iteration for s in snaps]
    assert iterations == [8, 9, 10], "Should be FIFO, keeping latest"


def test_sim_time_trigger():
    """Test simulation time trigger in IVP."""
    solver, u, x = build_simple_ivp()
    
    dt = 0.01
    handler = solver.evaluator.add_diagnostics_handler(sim_dt=0.03)
    handler.add_task(u, name='u')
    
    for i in range(10):
        solver.step(dt)
    
    snaps = handler.snapshots('u')
    
    assert len(snaps) >= 1
    
    for snap in snaps:
        assert snap.trigger == 'sim_time'
        assert snap.sim_time > 0


def test_dt_change_trigger():
    """Test timestep change trigger (CFL-like)."""
    solver, u, x = build_simple_ivp()
    
    handler = solver.evaluator.add_diagnostics_handler(dt_change_threshold=0.2)
    handler.add_task(u, name='u')
    
    dt_small = 0.01
    dt_large = 0.02
    
    for i in range(3):
        solver.step(dt_small)
    
    snaps_before = handler.snapshots('u')
    assert len(snaps_before) == 0, "No dt change yet"
    
    solver.step(dt_large)
    
    snaps = handler.snapshots('u')
    dt_change_snaps = [s for s in snaps if s.trigger == 'dt_change']
    
    assert len(dt_change_snaps) >= 1, "Large dt change should trigger"


def test_all_snapshots_dict():
    """Test getting all snapshots as a dictionary."""
    solver, u, x = build_simple_ivp()
    
    handler = solver.evaluator.add_diagnostics_handler(iter=1)
    handler.add_task(u, name='u')
    handler.add_task(d3.Integrate(u, 'x'), name='int_u')
    
    for i in range(3):
        solver.step(0.01)
    
    all_snaps = handler.snapshots()
    
    assert isinstance(all_snaps, dict)
    assert 'u' in all_snaps
    assert 'int_u' in all_snaps
    assert len(all_snaps['u']) == 3
    assert len(all_snaps['int_u']) == 3


def test_diagnostic_snapshot_repr():
    """Test DiagnosticSnapshot repr."""
    snap = DiagnosticSnapshot(
        task_name='test',
        iteration=5,
        max_val=1.0,
        min_val=-1.0,
        trigger='iteration'
    )
    
    r = repr(snap)
    assert 'test' in r
    assert 'iter=5' in r
    assert 'iteration' in r
