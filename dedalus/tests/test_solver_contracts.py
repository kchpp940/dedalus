"""
Quality contract tests for IVP/LBVP/NLBVP solver execution chains.

This test file verifies the critical contracts between:
- Problem building and solver execution
- Evaluator handler scheduling (DictionaryHandler/FileHandler/SystemHandler)
- Future evaluation caching mechanism
- Field layout/scales immutability during evaluation
- GlobalFlowProperty/CFL diagnostic tools working through evaluator tasks and MPI reduction

These tests protect against regressions that could break the solver execution chain.
"""

import pytest
import numpy as np
import tempfile
import uuid
import dedalus.public as d3
from dedalus.core.evaluator import Evaluator, SystemHandler, DictionaryHandler
from dedalus.core.future import FutureField, Future


class TestFHandlerRegistration:
    """
    Test that F_handler is properly registered by solvers and enters evaluator.handlers.
    
    Contract: IVP/LBVP/NLBVP solvers must register their F_handler (SystemHandler)
    in evaluator.handlers during initialization.
    """

    @pytest.mark.parametrize('dtype', [np.float64, np.complex128])
    def test_ivp_f_handler_registration(self, dtype):
        """Test IVP F_handler registration in evaluator.handlers."""
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = d3.Fourier(c, size=8, bounds=(0, 2*np.pi), dtype=dtype)
        x = d.local_grid(b)
        
        u = d.Field(bases=b)
        F = d.Field(bases=b)
        F['g'] = np.sin(x)
        
        dx = lambda A: d3.Differentiate(A, c)
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) - dx(dx(u)) = F")
        
        solver = problem.build_solver("RK111")
        
        assert hasattr(solver, 'F'), "IVP solver should have F attribute"
        assert hasattr(solver, 'evaluator'), "IVP solver should have evaluator attribute"
        
        f_handler_found = False
        for handler in solver.evaluator.handlers:
            if isinstance(handler, SystemHandler):
                if handler.group == 'F':
                    f_handler_found = True
                    break
        
        assert f_handler_found, "F_handler (SystemHandler with group='F') should be in evaluator.handlers"

    @pytest.mark.parametrize('dtype', [np.float64, np.complex128])
    def test_lbvp_f_handler_registration(self, dtype):
        """Test LBVP F_handler registration in evaluator.handlers."""
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = d3.Fourier(c, size=8, bounds=(0, 2*np.pi), dtype=dtype)
        x = d.local_grid(b)
        
        u = d.Field(bases=b)
        g = d.Field()
        f = d.Field(bases=b)
        f['g'] = -np.sin(x)
        
        dx = lambda A: d3.Differentiate(A, c)
        integ = lambda A: d3.Integrate(A, c)
        
        problem = d3.LBVP([u, g], namespace=locals())
        problem.add_equation("dx(dx(u)) + g = f")
        problem.add_equation("integ(u) = 0")
        
        solver = problem.build_solver()
        
        assert hasattr(solver, 'F'), "LBVP solver should have F attribute"
        assert hasattr(solver, 'evaluator'), "LBVP solver should have evaluator attribute"
        
        f_handler_found = False
        for handler in solver.evaluator.handlers:
            if isinstance(handler, SystemHandler):
                if handler.group == 'F':
                    f_handler_found = True
                    break
        
        assert f_handler_found, "F_handler (SystemHandler with group='F') should be in evaluator.handlers"

    @pytest.mark.parametrize('dtype', [np.float64, np.complex128])
    def test_nlbvp_f_handler_registration(self, dtype):
        """Test NLBVP F_handler registration in evaluator.handlers."""
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = d3.Jacobi(c, size=12, bounds=(0, 1), a=-1/2, b=-1/2, dealias=1)
        
        u = d.Field(bases=b)
        tau = d.Field()
        
        dx = lambda A: d3.Differentiate(A, c)
        lift = lambda A: d3.Lift(A, b.derivative_basis(1), -1)
        
        problem = d3.NLBVP([u, tau], namespace=locals())
        problem.add_equation("dx(u)**2 + u**2 + lift(tau) = 1")
        problem.add_equation("u(x=0) = 1")
        
        solver = problem.build_solver()
        
        assert hasattr(solver, 'F'), "NLBVP solver should have F attribute"
        assert hasattr(solver, 'evaluator'), "NLBVP solver should have evaluator attribute"
        
        f_handler_found = False
        for handler in solver.evaluator.handlers:
            if isinstance(handler, SystemHandler):
                if handler.group == 'F':
                    f_handler_found = True
                    break
        
        assert f_handler_found, "F_handler (SystemHandler with group='F') should be in evaluator.handlers"


class TestHandlerSchedulingSemantics:
    """
    Test that DictionaryHandler/FileHandler/SystemHandler have consistent scheduling semantics.
    
    Contract: All handler types must share the same scheduling logic based on
    iter/wall_dt/sim_dt/custom_schedule parameters.
    """

    @pytest.mark.parametrize('dtype', [np.float64])
    def test_iteration_scheduling_consistency(self, dtype):
        """Test that all handlers use consistent iteration-based scheduling."""
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = d3.Fourier(c, size=8, bounds=(0, 2*np.pi), dtype=dtype)
        
        namespace = {}
        evaluator = Evaluator(d, namespace)
        
        dict_handler = evaluator.add_dictionary_handler(iter=2)
        sys_handler = evaluator.add_system_handler(iter=2)
        
        for iteration in range(6):
            dict_scheduled = dict_handler.check_schedule(iteration=iteration)
            sys_scheduled = sys_handler.check_schedule(iteration=iteration)
            
            assert dict_scheduled == sys_scheduled, \
                f"DictionaryHandler and SystemHandler scheduling mismatch at iteration {iteration}"

    @pytest.mark.parametrize('dtype', [np.float64, np.complex128])
    def test_file_handler_integration(self, dtype):
        """Test that FileHandler integrates properly with evaluator scheduling."""
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = d3.Fourier(c, size=8, bounds=(0, 2*np.pi), dtype=dtype)
        x = d.local_grid(b)
        
        u = d.Field(bases=b)
        u['g'] = np.sin(x)
        
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) = 0")
        solver = problem.build_solver("RK111")
        
        with tempfile.TemporaryDirectory(dir='/tmp') as tempdir:
            file_handler = solver.evaluator.add_file_handler(tempdir, iter=2)
            
            for i in range(5):
                scheduled = file_handler.check_schedule(iteration=solver.iteration)
                solver.step(1e-5)


class TestFutureCachingMechanism:
    """
    Test that Future caching mechanism works correctly.
    
    Contract: FutureField.evaluate() with id parameter should cache results
    and return cached results when the same id is used again.
    """

    @pytest.mark.parametrize('dtype', [np.float64, np.complex128])
    def test_future_cache_hit(self, dtype):
        """Test that Future evaluation caches results when using id parameter."""
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = d3.Fourier(c, size=8, bounds=(0, 2*np.pi), dtype=dtype)
        x = d.local_grid(b)
        
        u = d.Field(bases=b)
        u['g'] = np.sin(x)
        
        dx = d3.Differentiate(u, c)
        
        eval_id1 = uuid.uuid4()
        result1 = dx.evaluate(id=eval_id1)
        
        assert dx.last_id == eval_id1, "Future last_id should match evaluation id"
        assert dx.last_out is result1, "Future last_out should be the result"
        
        result2 = dx.evaluate(id=eval_id1)
        assert result2 is result1, "Future should return cached result for same id"

    @pytest.mark.parametrize('dtype', [np.float64])
    def test_future_store_last_config(self, dtype):
        """Test that store_last configuration affects caching behavior."""
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = d3.Fourier(c, size=8, bounds=(0, 2*np.pi), dtype=dtype)
        x = d.local_grid(b)
        
        u = d.Field(bases=b)
        u['g'] = np.sin(x)
        
        dx = d3.Differentiate(u, c)
        
        original_store_last = dx.store_last
        
        dx.store_last = False
        eval_id = uuid.uuid4()
        result = dx.evaluate(id=eval_id)
        assert dx.last_id is None or dx.last_id != eval_id, \
            "Future should not cache when store_last=False"
        
        dx.store_last = True
        result2 = dx.evaluate(id=eval_id)
        assert dx.last_id == eval_id, "Future should cache when store_last=True"
        assert dx.last_out is result2, "Future last_out should be the result"
        
        dx.store_last = original_store_last


class TestFieldLayoutScalesImmutability:
    """
    Test that Field layout/scales are not modified by evaluation logic.
    
    Contract: Evaluation of operators/handlers should not modify the layout
    or scales of input Fields unless explicitly requested.
    
    Specifically:
    - During solver.step(), solver.state Fields should maintain their scales
    - Handler tasks should produce outputs with requested scales without 
      permanently modifying input Fields in unexpected ways
    """

    @pytest.mark.parametrize('dtype', [np.float64, np.complex128])
    def test_solver_state_unchanged_during_step(self, dtype):
        """Test that solver state Fields maintain their properties during solver.step()."""
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = d3.Fourier(c, size=8, bounds=(0, 2*np.pi), dtype=dtype)
        x = d.local_grid(b)
        
        u = d.Field(bases=b)
        F = d.Field(bases=b)
        F['g'] = np.sin(x)
        
        dx = lambda A: d3.Differentiate(A, c)
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) - dx(dx(u)) = F")
        solver = problem.build_solver("RK111")
        
        for _ in range(3):
            scales_before = tuple(u.scales)
            layout_before = u.layout
            
            solver.step(1e-5)
            
            scales_after = tuple(u.scales)
            layout_after = u.layout
            
            assert scales_before == scales_after, \
                f"Field scales changed during step: {scales_before} -> {scales_after}"
            assert layout_before is layout_after, "Field layout changed during step"

    @pytest.mark.parametrize('dtype', [np.float64, np.complex128])
    def test_handler_output_scales_independent(self, dtype):
        """Test that handler outputs have correct scales independent of input."""
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = d3.Fourier(c, size=8, bounds=(0, 2*np.pi), dtype=dtype)
        x = d.local_grid(b)
        
        u = d.Field(bases=b)
        F = d.Field(bases=b)
        F['g'] = np.sin(x)
        
        u['g'] = np.sin(x)
        
        dx = lambda A: d3.Differentiate(A, c)
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) - dx(dx(u)) = F")
        solver = problem.build_solver("RK111")
        
        dict_handler = solver.evaluator.add_dictionary_handler(iter=1)
        dict_handler.add_task(u, name='u_scales_1', scales=1)
        dict_handler.add_task(u, name='u_scales_dealias', scales=3/2)
        
        solver.iteration = 1
        solver.evaluator.evaluate_handlers([dict_handler], iteration=solver.iteration)
        
        assert 'u_scales_1' in dict_handler.fields
        assert 'u_scales_dealias' in dict_handler.fields
        
        output_1 = dict_handler['u_scales_1']
        output_dealias = dict_handler['u_scales_dealias']
        
        assert tuple(output_1.scales) == (1,), f"Output should have scales=1, got {tuple(output_1.scales)}"
        assert tuple(output_dealias.scales) == (1.5,), f"Output should have scales=1.5, got {tuple(output_dealias.scales)}"


class TestGlobalFlowPropertyCFLContracts:
    """
    Test that GlobalFlowProperty and CFL diagnostic tools work correctly
    through evaluator tasks and MPI reduction.
    
    Contract: 
    1. GlobalFlowProperty must use DictionaryHandler registered with evaluator
    2. CFL must use DictionaryHandler registered with evaluator
    3. Both must use GlobalArrayReducer for MPI reduction
    """

    @pytest.mark.parametrize('dtype', [np.float64, np.complex128])
    def test_globalflowproperty_evaluator_integration(self, dtype):
        """Test that GlobalFlowProperty properly integrates with solver evaluator."""
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = d3.Fourier(c, size=8, bounds=(0, 2*np.pi), dtype=dtype)
        x = d.local_grid(b)
        
        u = d.Field(bases=b)
        F = d.Field(bases=b)
        F['g'] = np.sin(x)
        
        dx = lambda A: d3.Differentiate(A, c)
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) - dx(dx(u)) = F")
        solver = problem.build_solver("RK111")
        
        from dedalus.extras.flow_tools import GlobalFlowProperty
        
        flow = GlobalFlowProperty(solver, cadence=1)
        
        assert hasattr(flow, 'properties'), "GlobalFlowProperty should have 'properties' attribute"
        assert hasattr(flow, 'reducer'), "GlobalFlowProperty should have 'reducer' attribute"
        
        assert isinstance(flow.properties, DictionaryHandler), \
            "GlobalFlowProperty.properties should be a DictionaryHandler"
        
        assert flow.properties in solver.evaluator.handlers, \
            "GlobalFlowProperty DictionaryHandler should be in evaluator.handlers"
        
        flow.add_property(u, name='u_val')
        
        assert len(flow.properties.tasks) == 1, "GlobalFlowProperty should have one task"
        assert flow.properties.tasks[0]['name'] == 'u_val', "Task name should match"

    @pytest.mark.parametrize('dtype', [np.float64, np.complex128])
    def test_cfl_evaluator_integration(self, dtype):
        """Test that CFL properly integrates with solver evaluator."""
        c = d3.CartesianCoordinates('x')
        d = d3.Distributor(c, dtype=dtype)
        b = d3.Fourier(c.coords[0], size=8, bounds=(0, 2*np.pi), dtype=dtype)
        x = d.local_grid(b)
        
        u = d.VectorField(c, bases=b)
        u['g'][0] = np.sin(x)
        
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) = 0")
        solver = problem.build_solver("RK111")
        
        from dedalus.extras.flow_tools import CFL
        
        cfl_tool = CFL(solver, initial_dt=0.1, cadence=1)
        
        assert hasattr(cfl_tool, 'frequencies'), "CFL should have 'frequencies' attribute"
        assert hasattr(cfl_tool, 'reducer'), "CFL should have 'reducer' attribute"
        
        assert isinstance(cfl_tool.frequencies, DictionaryHandler), \
            "CFL.frequencies should be a DictionaryHandler"
        
        assert cfl_tool.frequencies in solver.evaluator.handlers, \
            "CFL DictionaryHandler should be in evaluator.handlers"
        
        cfl_tool.add_velocity(u)
        
        assert len(cfl_tool.frequencies.tasks) == 1, "CFL should have one task after add_velocity"


class TestEndToEndContracts:
    """
    End-to-end tests that verify the complete solver execution chain contracts.
    
    These tests simulate actual usage patterns and verify that all components
    work together as expected.
    """

    @pytest.mark.parametrize('dtype', [np.float64, np.complex128])
    def test_complete_ivp_execution_chain(self, dtype):
        """Test complete IVP execution chain with all diagnostic tools."""
        c = d3.CartesianCoordinates('x', 'z')
        d = d3.Distributor(c, dtype=dtype)
        xb = d3.Fourier(c.coords[0], size=8, bounds=(0, 1), dealias=1, dtype=dtype)
        zb = d3.Chebyshev(c.coords[1], size=8, bounds=(0, 1), dealias=1)
        x, z = d.local_grids(xb, zb)
        
        u = d.VectorField(c, bases=(xb, zb))
        u['g'][0] = np.sin(2*np.pi*x) * np.sin(np.pi*z)
        u['g'][1] = np.cos(2*np.pi*x) * np.cos(np.pi*z)
        
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) = 0")
        solver = problem.build_solver("RK111")
        
        from dedalus.extras.flow_tools import GlobalFlowProperty, CFL
        
        flow = GlobalFlowProperty(solver, cadence=1)
        flow.add_property(u, name='velocity')
        
        cfl_tool = CFL(solver, initial_dt=0.1, safety=0.5, cadence=1)
        cfl_tool.add_velocity(u)
        
        with tempfile.TemporaryDirectory(dir='/tmp') as tempdir:
            file_handler = solver.evaluator.add_file_handler(tempdir, iter=2)
            file_handler.add_task(u, name='velocity')
            
            dict_handler = solver.evaluator.add_dictionary_handler(iter=1)
            dict_handler.add_task(u, name='u_dict')
            
            f_handler_found = False
            other_handlers = []
            for handler in solver.evaluator.handlers:
                if isinstance(handler, SystemHandler) and handler.group == 'F':
                    f_handler_found = True
                else:
                    other_handlers.append(handler)
            
            assert f_handler_found, "F_handler should be registered"
            
            assert flow.properties in solver.evaluator.handlers, "GlobalFlowProperty handler should be registered"
            assert cfl_tool.frequencies in solver.evaluator.handlers, "CFL handler should be registered"
            assert file_handler in solver.evaluator.handlers, "FileHandler should be registered"
            assert dict_handler in solver.evaluator.handlers, "DictionaryHandler should be registered"
            
            for i in range(5):
                original_u_scales = tuple(u.scales)
                
                dt = 0.01
                solver.step(dt)
                
                assert tuple(u.scales) == original_u_scales, "Field scales should not change during step"

    @pytest.mark.parametrize('dtype', [np.float64])
    def test_lbvp_solve_chain(self, dtype):
        """Test LBVP solve chain with handlers."""
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = d3.Fourier(c, size=8, bounds=(0, 2*np.pi), dtype=dtype)
        x = d.local_grid(b)
        
        u = d.Field(bases=b)
        g = d.Field()
        f = d.Field(bases=b)
        u_true = np.sin(x)
        f['g'] = -np.sin(x)
        
        dx = lambda A: d3.Differentiate(A, c)
        integ = lambda A: d3.Integrate(A, c)
        
        problem = d3.LBVP([u, g], namespace=locals())
        problem.add_equation("dx(dx(u)) + g = f")
        problem.add_equation("integ(u) = 0")
        
        solver = problem.build_solver()
        
        dict_handler = solver.evaluator.add_dictionary_handler(iter=1)
        dict_handler.add_task(u, name='solution')
        
        f_handler_found = False
        for handler in solver.evaluator.handlers:
            if isinstance(handler, SystemHandler) and handler.group == 'F':
                f_handler_found = True
                break
        
        assert f_handler_found, "LBVP F_handler should be registered"
        
        original_u_scales = tuple(u.scales)
        solver.solve()
        
        assert tuple(u.scales) == original_u_scales, "Field scales should not change during solve"
        
        assert np.allclose(u['g'], u_true), "LBVP solution should be correct"

    @pytest.mark.parametrize('dtype', [np.float64])
    def test_nlbvp_newton_chain(self, dtype):
        """Test NLBVP Newton iteration chain."""
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = d3.Jacobi(c, size=12, bounds=(0, 1), a=-1/2, b=-1/2, dealias=1)
        x = d.local_grid(b, scale=1)
        
        u = d.Field(bases=b)
        tau = d.Field()
        
        dx = lambda A: d3.Differentiate(A, c)
        lift = lambda A: d3.Lift(A, b.derivative_basis(1), -1)
        
        problem = d3.NLBVP([u, tau], namespace=locals())
        problem.add_equation("dx(u)**2 + u**2 + lift(tau) = 1")
        problem.add_equation("u(x=0) = 1")
        
        solver = problem.build_solver()
        
        f_handler_found = False
        for handler in solver.evaluator.handlers:
            if isinstance(handler, SystemHandler) and handler.group == 'F':
                f_handler_found = True
                break
        
        assert f_handler_found, "NLBVP F_handler should be registered"
        
        u['g'] = 1 - x / 2
        original_u_scales = tuple(u.scales)
        
        error = np.inf
        tolerance = 1e-6
        while error > tolerance:
            scales_before = tuple(u.scales)
            solver.newton_iteration()
            scales_after = tuple(u.scales)
            assert scales_before == scales_after, "Field scales should not change during Newton iteration"
            
            error = sum(pert.allreduce_data_norm('c', 2) for pert in solver.perturbations)
            if solver.iteration > 20:
                assert False, "Newton iteration did not converge"
        
        assert tuple(u.scales) == original_u_scales, "Field scales should remain at original value"
        
        u_true = np.cos(x)
        u.change_scales(1)
        assert np.allclose(u['g'], u_true, atol=1e-6), "NLBVP solution should be correct"
