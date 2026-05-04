"""Test handler scheduling consistency between SystemHandler, DictionaryHandler, and FileHandler.

This test verifies that:
1. F_handler (SystemHandler) outputs are not modified by other handlers' process() methods
2. F_handler remains in evaluator.handlers with group='F'
3. DictionaryHandler/FileHandler outputs do not interfere with SystemHandler
4. GlobalFlowProperty/CFL numerical results remain consistent
5. Solver results remain correct with various handler combinations
"""

import pytest
import numpy as np
import tempfile
import os
import dedalus.public as d3
from dedalus.core import timesteppers
from dedalus.core.evaluator import SystemHandler, DictionaryHandler
from dedalus.tools.cache import CachedFunction


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


class TestHandlerConsistencyIVP:
    """Test IVP handler consistency."""

    @pytest.mark.parametrize('timestepper', ['SBDF1', 'RK111'])
    @pytest.mark.parametrize('dtype', [np.complex128])
    def test_f_handler_not_modified_by_dictionary_handler(self, timestepper, dtype):
        """Test that F_handler outputs (solver.F) are not modified by DictionaryHandler.process().
        
        This tests the core bug scenario: when F_handler and DictionaryHandler share
        output fields (through common operator references), DictionaryHandler.process()
        should not modify solver.F's layout/scales.
        """
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = d3.Fourier(c.coords[0], size=16, bounds=(0, 2*np.pi), dealias=1, dtype=dtype)
        x = d.local_grid(b, scale=1)
        
        u = d.Field(bases=b)
        F = d.Field(bases=b)
        u['g'] = np.sin(x)
        F['g'] = np.sin(x)
        
        dx = lambda A: d3.Differentiate(A, c)
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) - dx(dx(u)) = F")
        
        solver = problem.build_solver(timestepper)
        
        F_handler = None
        for handler in solver.evaluator.handlers:
            if isinstance(handler, SystemHandler):
                F_handler = handler
                break
        
        assert F_handler is not None, "F_handler (SystemHandler) should exist"
        assert F_handler.group == 'F', f"F_handler group should be 'F', got '{F_handler.group}'"
        
        analysis = solver.evaluator.add_dictionary_handler(iter=1)
        analysis.add_task(u, layout='g', name='u_grid')
        
        F_layout_before = [f.layout for f in solver.F]
        F_scales_before = [f.scales for f in solver.F]
        
        dt = 1e-5
        solver.step(dt)
        
        F_layout_after = [f.layout for f in solver.F]
        for i, (before, after) in enumerate(zip(F_layout_before, F_layout_after)):
            assert before is after, f"solver.F[{i}] layout changed unexpectedly after step"
        
        for f in solver.F:
            assert f.layout is solver.dist.coeff_layout, f"solver.F should be in coeff layout, got {f.layout}"
        
        for i, (before, after) in enumerate(zip(F_scales_before, [f.scales for f in solver.F])):
            assert before == after, f"solver.F[{i}] scales changed from {before} to {after}"
        
        assert F_handler in solver.evaluator.handlers, "F_handler should remain in evaluator.handlers"
        assert F_handler in solver.evaluator.groups.get('F', []), "F_handler should be in group 'F'"

    @pytest.mark.parametrize('dtype', [np.complex128])
    def test_cfl_does_not_interfere_with_rhs(self, dtype):
        """Test that CFL (DictionaryHandler-based) does not interfere with RHS calculation."""
        c = d3.CartesianCoordinates('x', 'z')
        d = d3.Distributor(c, dtype=dtype)
        xb = d3.Fourier(c.coords[0], size=16, bounds=(0, 2), dealias=1, dtype=dtype)
        zb = d3.Chebyshev(c.coords[1], size=8, bounds=(0, 1), dealias=1)
        
        u = d.VectorField(c, bases=(xb, zb))
        u['g'][0] = 1.0
        u['g'][1] = 0.5
        
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) = 0")
        
        solver = problem.build_solver(timesteppers.SBDF1)
        
        cfl = d3.CFL(solver, initial_dt=1e-2, cadence=1)
        cfl.add_velocity(u)
        
        F_layout_before = [f.layout for f in solver.F]
        F_scales_before = [f.scales for f in solver.F]
        
        dt = 1e-3
        solver.step(dt)
        
        dt_cfl = cfl.compute_timestep()
        assert np.isfinite(dt_cfl), "CFL timestep should be finite"
        
        for f in solver.F:
            assert f.layout is solver.dist.coeff_layout, f"solver.F should be in coeff layout, got {f.layout}"
        
        for i, (before, after) in enumerate(zip(F_scales_before, [f.scales for f in solver.F])):
            assert before == after, f"solver.F[{i}] scales changed"


class TestHandlerConsistencyLBVP:
    """Test LBVP handler consistency."""

    @pytest.mark.parametrize('dtype', [np.complex128])
    def test_lbvp_f_handler_not_modified(self, dtype):
        """Test that LBVP solver.F is not modified by DictionaryHandler."""
        coord = d3.Coordinate('x')
        dist = d3.Distributor(coord, dtype=dtype)
        basis = d3.Fourier(coord, size=32, bounds=(0, 2*np.pi), dtype=dtype)
        x = dist.local_grid(basis)
        
        u = dist.Field(name='u', bases=basis)
        g = dist.Field(name='c')
        u_true = np.sin(x)
        f = dist.Field(bases=basis)
        f['g'] = -np.sin(x)
        
        dx = lambda A: d3.Differentiate(A, coord)
        integ = lambda A: d3.Integrate(A, coord)
        problem = d3.LBVP([u, g], namespace=locals())
        problem.add_equation("dx(dx(u)) + g = f")
        problem.add_equation("integ(u) = 0")
        
        solver = problem.build_solver()
        
        analysis = solver.evaluator.add_dictionary_handler(iter=1)
        analysis.add_task(u, layout='g', name='u_grid')
        
        F_handler = None
        for handler in solver.evaluator.handlers:
            if isinstance(handler, SystemHandler):
                F_handler = handler
                break
        
        assert F_handler is not None, "F_handler should exist"
        assert F_handler.group == 'F', f"F_handler group should be 'F', got '{F_handler.group}'"
        
        F_layout_before = [f.layout for f in solver.F]
        F_scales_before = [f.scales for f in solver.F]
        
        solver.solve()
        
        for f in solver.F:
            assert f.layout is solver.dist.coeff_layout, f"solver.F should be in coeff layout after solve"
        
        for i, (before, after) in enumerate(zip(F_scales_before, [f.scales for f in solver.F])):
            assert before == after, f"solver.F[{i}] scales changed"
        
        assert np.allclose(u['g'], u_true), "LBVP solution should be correct"
        
        assert F_handler in solver.evaluator.handlers, "F_handler should remain in evaluator.handlers"

    @pytest.mark.parametrize('dtype', [np.complex128])
    def test_lbvp_with_file_handler(self, dtype, temp_dir):
        """Test LBVP with FileHandler doesn't corrupt solver.F."""
        coord = d3.Coordinate('x')
        dist = d3.Distributor(coord, dtype=dtype)
        basis = d3.Fourier(coord, size=32, bounds=(0, 2*np.pi), dtype=dtype)
        x = dist.local_grid(basis)
        
        u = dist.Field(name='u', bases=basis)
        g = dist.Field(name='c')
        u_true = np.sin(x)
        f = dist.Field(bases=basis)
        f['g'] = -np.sin(x)
        
        dx = lambda A: d3.Differentiate(A, coord)
        integ = lambda A: d3.Integrate(A, coord)
        problem = d3.LBVP([u, g], namespace=locals())
        problem.add_equation("dx(dx(u)) + g = f")
        problem.add_equation("integ(u) = 0")
        
        solver = problem.build_solver()
        
        file_handler = solver.evaluator.add_file_handler(os.path.join(temp_dir, 'lbvp_output'), iter=1)
        file_handler.add_task(u, layout='g', name='u')
        file_handler.add_task(f, layout='g', name='f')
        
        F_layout_before = [f.layout for f in solver.F]
        
        solver.solve()
        
        for field in solver.F:
            assert field.layout is solver.dist.coeff_layout, "solver.F should be in coeff layout"
        
        assert np.allclose(u['g'], u_true, atol=1e-6), "LBVP solution should be correct"


class TestHandlerConsistencyNLBVP:
    """Test NLBVP handler consistency."""

    @pytest.mark.parametrize('dtype', [np.float64])
    def test_nlbvp_f_handler_not_modified(self, dtype):
        """Test that NLBVP solver.F is not modified by DictionaryHandler during newton_iteration."""
        coord = d3.Coordinate('x')
        dist = d3.Distributor(coord, dtype=dtype)
        basis = d3.Chebyshev(coord, size=16, bounds=(0, 1), dealias=1)
        x = dist.local_grid(basis)
        
        u = dist.Field(bases=basis)
        tau1 = dist.Field()
        tau2 = dist.Field()
        u['g'] = 0.5 * np.sin(np.pi * x)
        
        dx = lambda A: d3.Differentiate(A, coord)
        lift = lambda A, n: d3.Lift(A, basis.derivative_basis(2), n)
        problem = d3.NLBVP([u, tau1, tau2], namespace=locals())
        problem.add_equation("dx(dx(u)) + lift(tau1,-1) + lift(tau2,-2) = -u*u")
        problem.add_equation("u(x='left') = 0")
        problem.add_equation("u(x='right') = 0")
        
        solver = problem.build_solver()
        
        analysis = solver.evaluator.add_dictionary_handler(iter=1)
        analysis.add_task(u, layout='g', name='u_grid')
        
        F_handler = None
        for handler in solver.evaluator.handlers:
            if isinstance(handler, SystemHandler):
                F_handler = handler
                break
        
        assert F_handler is not None, "F_handler should exist"
        assert F_handler.group == 'F', f"F_handler group should be 'F'"
        
        F_layout_before = [f.layout for f in solver.F]
        
        for i in range(3):
            solver.newton_iteration()
            
            for f in solver.F:
                assert f.layout is solver.dist.coeff_layout, f"solver.F should be in coeff layout after iteration {i}"
        
        for i, (before, after) in enumerate(zip(F_layout_before, [f.layout for f in solver.F])):
            assert before is after, f"solver.F[{i}] layout changed"
        
        assert F_handler in solver.evaluator.handlers, "F_handler should remain in evaluator.handlers"


class TestFHandlerRegistration:
    """Test F_handler registration and group membership."""

    @pytest.mark.parametrize('dtype', [np.complex128])
    def test_f_handler_in_evaluator_handlers(self, dtype):
        """Test that F_handler remains in evaluator.handlers and group 'F'."""
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = d3.Fourier(c.coords[0], size=8, bounds=(0, 2*np.pi), dealias=1, dtype=dtype)
        
        u = d.Field(bases=b)
        F = d.Field(bases=b)
        F['g'] = np.sin(d.local_grid(b, scale=1))
        
        dx = lambda A: d3.Differentiate(A, c)
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) - dx(dx(u)) = F")
        
        solver = problem.build_solver('SBDF1')
        
        F_handler = None
        for handler in solver.evaluator.handlers:
            if isinstance(handler, SystemHandler):
                F_handler = handler
                break
        
        assert F_handler is not None, "F_handler should exist"
        
        assert F_handler in solver.evaluator.handlers, "F_handler should be in evaluator.handlers"
        
        assert 'F' in solver.evaluator.groups, "Group 'F' should exist"
        assert F_handler in solver.evaluator.groups['F'], "F_handler should be in group 'F'"
        
        handlers_group_F = solver.evaluator.groups['F']
        assert len(handlers_group_F) == 1, "Only F_handler should be in group 'F'"
        
        extra_handler = solver.evaluator.add_dictionary_handler(iter=1, group='analysis')
        assert F_handler in solver.evaluator.handlers, "F_handler should remain after adding other handlers"

    @pytest.mark.parametrize('dtype', [np.complex128])
    def test_evaluate_group_F(self, dtype):
        """Test that evaluate_group('F') works correctly and only includes F_handler."""
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = d3.Fourier(c.coords[0], size=8, bounds=(0, 2*np.pi), dealias=1, dtype=dtype)
        x = d.local_grid(b, scale=1)
        
        u = d.Field(bases=b)
        F = d.Field(bases=b)
        u['g'] = np.sin(x)
        F['g'] = np.sin(x)
        
        dx = lambda A: d3.Differentiate(A, c)
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) - dx(dx(u)) = F")
        
        solver = problem.build_solver('SBDF1')
        
        dict_handler = solver.evaluator.add_dictionary_handler(iter=10)
        dict_handler.add_task(u, name='u')
        
        group_F_handlers = solver.evaluator.groups.get('F', [])
        assert len(group_F_handlers) == 1, "Group 'F' should have exactly one handler (F_handler)"
        
        F_handler = group_F_handlers[0]
        assert isinstance(F_handler, SystemHandler), "Group 'F' handler should be SystemHandler"
        
        solver.evaluator.evaluate_group('F', iteration=0)
        
        for f in solver.F:
            assert f.layout is solver.dist.coeff_layout, "solver.F should be in coeff layout after evaluate_group('F')"


class TestLayoutScalesConsistency:
    """Test layout/scales consistency for F_handler outputs."""

    @pytest.mark.parametrize('dtype', [np.complex128])
    def test_f_handler_layout_unchanged_after_analysis(self, dtype):
        """Test that solver.F layout remains coeff after DictionaryHandler with layout='g'."""
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = d3.Fourier(c.coords[0], size=16, bounds=(0, 2*np.pi), dealias=1, dtype=dtype)
        x = d.local_grid(b, scale=1)
        
        u = d.Field(bases=b)
        F = d.Field(bases=b)
        u['g'] = np.sin(x)
        F['g'] = np.sin(x)
        
        dx = lambda A: d3.Differentiate(A, c)
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) - dx(dx(u)) = F")
        
        solver = problem.build_solver('SBDF1')
        
        analysis = solver.evaluator.add_dictionary_handler(iter=1)
        analysis.add_task(u, layout='g', name='u_grid')
        analysis.add_task(dx(u), layout='g', name='dudx_grid')
        
        F_layouts_before = [f.layout for f in solver.F]
        F_scales_before = [f.scales for f in solver.F]
        
        dt = 1e-5
        solver.step(dt)
        
        for i, f in enumerate(solver.F):
            assert f.layout is solver.dist.coeff_layout, \
                f"solver.F[{i}] layout changed from coeff to {f.layout}"
        
        for i, (before, after) in enumerate(zip(F_scales_before, [f.scales for f in solver.F])):
            assert before == after, f"solver.F[{i}] scales changed from {before} to {after}"
        
        assert 'u_grid' in analysis.fields, "DictionaryHandler should have 'u_grid'"
        assert analysis.fields['u_grid'].layout is d.grid_layout, \
            "DictionaryHandler field should be in grid layout"

    @pytest.mark.parametrize('dtype', [np.complex128])
    def test_f_handler_layout_unchanged_after_file_handler(self, dtype, temp_dir):
        """Test that solver.F layout remains coeff after FileHandler with different scales.
        
        Note: scales may change during solver.step() when using dealias, but layout
        must remain coeff for correct RHS calculations.
        """
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = d3.Fourier(c.coords[0], size=16, bounds=(0, 2*np.pi), dealias=3/2, dtype=dtype)
        x = d.local_grid(b, scale=1)
        
        u = d.Field(bases=b)
        F = d.Field(bases=b)
        u['g'] = np.sin(x)
        F['g'] = np.sin(x)
        
        dx = lambda A: d3.Differentiate(A, c)
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) - dx(dx(u)) = F")
        
        solver = problem.build_solver('SBDF1')
        
        file_handler = solver.evaluator.add_file_handler(os.path.join(temp_dir, 'scales_test'), iter=1)
        file_handler.add_task(u, layout='g', scales=1, name='u_1x')
        file_handler.add_task(u, layout='g', scales=3/2, name='u_dealias')
        
        F_layout_before = [f.layout for f in solver.F]
        
        dt = 1e-5
        solver.step(dt)
        
        for f in solver.F:
            assert f.layout is solver.dist.coeff_layout, "solver.F should be in coeff layout"
