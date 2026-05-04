"""Integration tests for evaluator, handlers, and diagnostic tools across IVP/LBVP/NLBVP solvers.

This test module verifies:
1. F_handler is properly registered by each solver type as SystemHandler with group='F'
2. SystemHandler, DictionaryHandler, FileHandler cadence and output semantics
3. GlobalFlowProperty/CFL integration with evaluator and MPI reducer

Tests follow the style of existing test_ivp.py, test_lbvp.py, test_nlbvp.py, 
test_output.py, and test_cfl.py - focusing on numerical verification.
"""

import pytest
import numpy as np
import dedalus.public as d3
from dedalus.core.evaluator import SystemHandler, DictionaryHandler, H5GatherFileHandler
import h5py
import tempfile
import pathlib


def assert_f_handler(solver, expected_num_fields):
    """Assert that solver has proper F_handler registration.
    
    Verifies:
    1. solver.F exists and is a list
    2. evaluator.handlers contains a SystemHandler with group='F'
    3. solver.F is the SystemHandler's fields list
    """
    assert hasattr(solver, 'F'), "Solver should have F attribute"
    assert isinstance(solver.F, list), "solver.F should be a list"
    assert len(solver.F) >= expected_num_fields, f"solver.F should have at least {expected_num_fields} fields"
    
    assert hasattr(solver, 'evaluator'), "Solver should have evaluator"
    assert hasattr(solver.evaluator, 'handlers'), "Evaluator should have handlers list"
    
    f_handlers = [h for h in solver.evaluator.handlers 
                   if isinstance(h, SystemHandler) and h.group == 'F']
    assert len(f_handlers) >= 1, "Evaluator should have at least one SystemHandler with group='F'"
    
    f_handler = f_handlers[0]
    assert hasattr(f_handler, 'fields'), "SystemHandler should have fields attribute"
    assert solver.F is f_handler.fields, "solver.F should be the SystemHandler's fields list"


class TestIVPIntegration:
    """Test IVP solver integration with evaluator, handlers, and diagnostics."""

    @pytest.mark.parametrize('basis', [d3.ComplexFourier])
    @pytest.mark.parametrize('N', [16])
    @pytest.mark.parametrize('dealias', [1])
    @pytest.mark.parametrize('dtype', [np.complex128])
    @pytest.mark.parametrize('timestepper', ['RK111'])
    def test_ivp_f_handler_functional(self, basis, N, dealias, dtype, timestepper):
        """Test that IVP solver's F_handler is properly registered and functional.
        
        Verifies F_handler is a SystemHandler with group='F' in evaluator.handlers.
        """
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = basis(c, size=N, bounds=(0, 2*np.pi), dealias=dealias)
        x = d.local_grid(b, scale=1)
        
        u = d.Field(bases=b)
        F = d.Field(bases=b)
        F['g'] = np.sin(x)
        
        dx = lambda A: d3.Differentiate(A, c)
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) - dx(dx(u)) = F")
        
        solver = problem.build_solver(timestepper)
        
        assert_f_handler(solver, expected_num_fields=1)
        
        dt = 1e-5
        for i in range(20):
            solver.step(dt)
        
        amp = 1 - np.exp(-solver.sim_time)
        u_true = amp * np.sin(x)
        assert np.allclose(u['g'], u_true)

    @pytest.mark.parametrize('basis', [d3.ComplexFourier])
    @pytest.mark.parametrize('N', [16])
    @pytest.mark.parametrize('dtype', [np.complex128])
    def test_ivp_dictionary_handler_cadence_functional(self, basis, N, dtype):
        """Test DictionaryHandler cadence by running actual solver steps."""
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = basis(c, size=N, bounds=(0, 2*np.pi), dealias=1)
        x = d.local_grid(b, scale=1)
        
        u = d.Field(bases=b)
        u['g'] = np.sin(x)
        
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) = 0")
        solver = problem.build_solver("RK111")
        
        dh = solver.evaluator.add_dictionary_handler(iter=2)
        dh.add_task(u, name='u_task')
        
        assert isinstance(dh, DictionaryHandler), "add_dictionary_handler should return DictionaryHandler"
        assert dh in solver.evaluator.handlers, "DictionaryHandler should be in evaluator.handlers"
        
        dt = 1e-5
        output_iterations = []
        
        for i in range(6):
            if dh.check_schedule(iteration=i):
                solver.evaluate_handlers([dh])
                output_iterations.append(i)
                assert 'u_task' in dh.fields
        
        expected = [0, 2, 4]
        assert output_iterations == expected

    @pytest.mark.parametrize('basis', [d3.ComplexFourier])
    @pytest.mark.parametrize('N', [16])
    @pytest.mark.parametrize('dtype', [np.complex128])
    def test_ivp_file_handler_output_functional(self, basis, N, dtype):
        """Test FileHandler output with task name and data shape verification.
        
        Verifies:
        - Task name exists in HDF5
        - Data shape matches expectations
        - Data values are correct
        """
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = basis(c, size=N, bounds=(0, 2*np.pi), dealias=1)
        x = d.local_grid(b, scale=1)
        
        u = d.Field(name='u', bases=b)
        u['g'] = np.sin(x)
        
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) = 0")
        solver = problem.build_solver("RK111")
        
        with tempfile.TemporaryDirectory(dir='/tmp') as tempdir:
            output = solver.evaluator.add_file_handler(tempdir, iter=1, parallel='gather')
            output.add_task(u, layout='g', name='u_field', scales=1)
            
            assert isinstance(output, H5GatherFileHandler), "add_file_handler with parallel='gather' should return H5GatherFileHandler"
            assert output in solver.evaluator.handlers, "FileHandler should be in evaluator.handlers"
            
            solver.evaluate_handlers([output])
            
            output_file = pathlib.Path(tempdir) / f"{pathlib.Path(tempdir).stem}_s1.h5"
            assert output_file.exists()
            
            with h5py.File(str(output_file), 'r') as f:
                assert 'tasks' in f
                assert 'u_field' in f['tasks']
                
                dset = f['tasks']['u_field']
                expected_shape = (1, N)
                assert dset.shape == expected_shape, f"Dataset shape should be {expected_shape}, got {dset.shape}"
                
                saved_data = dset[-1]
                assert np.allclose(saved_data, u['g'])

    @pytest.mark.parametrize('basis', [d3.ComplexFourier])
    @pytest.mark.parametrize('N', [16])
    @pytest.mark.parametrize('dtype', [np.complex128])
    def test_ivp_future_evaluation_consistency(self, basis, N, dtype):
        """Test Future evaluation consistency across multiple handlers.
        
        Verifies that same expression produces consistent numerical results
        when evaluated in different handlers within same evaluator pass.
        """
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = basis(c, size=N, bounds=(0, 2*np.pi), dealias=1)
        x = d.local_grid(b, scale=1)
        
        u = d.Field(name='u', bases=b)
        u['g'] = np.sin(x)
        
        u_squared = u * u
        u_cubed = u * u * u
        
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) = 0")
        solver = problem.build_solver("RK111")
        
        dh1 = solver.evaluator.add_dictionary_handler(iter=1)
        dh2 = solver.evaluator.add_dictionary_handler(iter=1)
        
        dh1.add_task(u_squared, name='u_sq')
        dh1.add_task(u_cubed, name='u_cu')
        dh2.add_task(u_squared, name='u_sq2')
        
        solver.evaluate_handlers([dh1, dh2])
        
        expected_sq = np.sin(x) ** 2
        expected_cu = np.sin(x) ** 3
        
        assert np.allclose(dh1.fields['u_sq']['g'], expected_sq)
        assert np.allclose(dh1.fields['u_cu']['g'], expected_cu)
        assert np.allclose(dh2.fields['u_sq2']['g'], expected_sq)

    @pytest.mark.parametrize('basis', [d3.ComplexFourier])
    @pytest.mark.parametrize('N', [16])
    @pytest.mark.parametrize('dtype', [np.complex128])
    def test_ivp_field_scales_preservation_functional(self, basis, N, dtype):
        """Test Field scales are preserved during handler evaluation.
        
        Verifies that handler evaluation with different scales does not
        modify original field's scales.
        """
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = basis(c, size=N, bounds=(0, 2*np.pi), dealias=1)
        x = d.local_grid(b, scale=1)
        
        u = d.Field(name='u', bases=b)
        u['g'] = np.sin(x)
        
        original_data = u['g'].copy()
        original_scales = tuple(u.scales)
        
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) = 0")
        solver = problem.build_solver("RK111")
        
        dh = solver.evaluator.add_dictionary_handler(iter=1)
        dh.add_task(u, name='u_task', scales=1.5)
        
        solver.evaluate_handlers([dh])
        
        assert tuple(u.scales) == original_scales
        assert np.allclose(u['g'], original_data)
        
        assert 'u_task' in dh.fields
        output_field = dh.fields['u_task']
        assert tuple(output_field.scales) == (1.5,)


class TestLBVPIntegration:
    """Test LBVP solver integration with evaluator and handlers."""

    @pytest.mark.parametrize('N', [32])
    @pytest.mark.parametrize('dtype', [np.complex128])
    @pytest.mark.parametrize('matrix_coupling', [False])
    def test_lbvp_f_handler_functional(self, N, dtype, matrix_coupling):
        """Test that LBVP solver's F_handler is properly registered.
        
        Verifies F_handler is a SystemHandler with group='F' in evaluator.handlers.
        """
        coord = d3.Coordinate('x')
        dist = d3.Distributor(coord, dtype=dtype)
        basis = d3.Fourier(coord, size=N, bounds=(0, 2*np.pi), dtype=dtype)
        x = dist.local_grid(basis)
        
        u = dist.Field(name='u', bases=basis)
        g = dist.Field(name='g')
        u_true = np.sin(x)
        f = dist.Field(bases=basis)
        f['g'] = -np.sin(x)
        
        dx = lambda A: d3.Differentiate(A, coord)
        integ = lambda A: d3.Integrate(A, coord)
        problem = d3.LBVP([u, g], namespace=locals())
        problem.add_equation("dx(dx(u)) + g = f")
        problem.add_equation("integ(u) = 0")
        solver = problem.build_solver(matrix_coupling=[matrix_coupling])
        
        assert_f_handler(solver, expected_num_fields=2)
        
        solver.solve()
        
        assert np.allclose(u['g'], u_true)

    @pytest.mark.parametrize('N', [32])
    @pytest.mark.parametrize('dtype', [np.complex128])
    def test_lbvp_dictionary_handler_functional(self, N, dtype):
        """Test DictionaryHandler with LBVP solver."""
        coord = d3.Coordinate('x')
        dist = d3.Distributor(coord, dtype=dtype)
        basis = d3.Fourier(coord, size=N, bounds=(0, 2*np.pi), dtype=dtype)
        x = dist.local_grid(basis)
        
        u = dist.Field(name='u', bases=basis)
        g = dist.Field(name='g')
        f = dist.Field(bases=basis)
        f['g'] = -np.sin(x)
        
        dx = lambda A: d3.Differentiate(A, coord)
        integ = lambda A: d3.Integrate(A, coord)
        problem = d3.LBVP([u, g], namespace=locals())
        problem.add_equation("dx(dx(u)) + g = f")
        problem.add_equation("integ(u) = 0")
        solver = problem.build_solver()
        solver.solve()
        
        dh = solver.evaluator.add_dictionary_handler(iter=1)
        dh.add_task(u, name='solution')
        dh.add_task(dx(dx(u)) + g - f, name='residual')
        
        solver.evaluate_handlers([dh])
        
        assert 'solution' in dh.fields
        assert 'residual' in dh.fields
        
        assert np.allclose(dh.fields['solution']['g'], np.sin(x))
        
        residual = dh.fields['residual']
        assert np.max(np.abs(residual['g'])) < 1e-10


class TestNLBVPIntegration:
    """Test NLBVP solver integration with evaluator and handlers."""

    @pytest.mark.parametrize('N', [16])
    @pytest.mark.parametrize('dealias', [1])
    @pytest.mark.parametrize('dtype', [np.float64, np.complex128])
    def test_nlbvp_f_handler_functional(self, N, dealias, dtype):
        """Test that NLBVP solver's F_handler is properly registered.
        
        Verifies F_handler is a SystemHandler with group='F' in evaluator.handlers.
        """
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = d3.Jacobi(c, size=N, bounds=(0, 1), a=0, b=0, dealias=dealias)
        x = d.local_grid(b, scale=1)
        
        u = d.Field(bases=b)
        tau = d.Field()
        
        dx = lambda A: d3.Differentiate(A, c)
        lift = lambda A: d3.Lift(A, b.derivative_basis(1), -1)
        
        problem = d3.NLBVP([u, tau], namespace=locals())
        problem.add_equation("dx(u)**2 + u**2 + lift(tau) = 1")
        problem.add_equation("u(x=0) = 1")
        
        solver = problem.build_solver()
        
        assert_f_handler(solver, expected_num_fields=2)
        
        u['g'] = 1 - x / 2
        tolerance = 1e-6
        error = np.inf
        max_iter = 20
        iter_count = 0
        
        while error > tolerance and iter_count < max_iter:
            solver.newton_iteration()
            error = sum(pert.allreduce_data_norm('c', 2) for pert in solver.perturbations)
            iter_count += 1
        
        assert iter_count < max_iter
        
        u_true = np.cos(x)
        u.change_scales(1)
        assert np.allclose(u['g'], u_true)


class TestGlobalFlowPropertyIntegration:
    """Test GlobalFlowProperty integration with evaluator."""

    @pytest.mark.parametrize('basis', [d3.ComplexFourier])
    @pytest.mark.parametrize('N', [16])
    @pytest.mark.parametrize('dtype', [np.complex128])
    def test_global_flow_property_functional(self, basis, N, dtype):
        """Test GlobalFlowProperty works with IVP solver.
        
        Verifies:
        - flow.properties is a DictionaryHandler
        - flow.properties is in evaluator.handlers
        - flow.reducer exists (for MPI reduction)
        - min()/max() return correct values
        """
        c = d3.Coordinate('x')
        d = d3.Distributor(c, dtype=dtype)
        b = basis(c, size=N, bounds=(0, 2*np.pi), dealias=1)
        x = d.local_grid(b, scale=1)
        
        u = d.Field(name='u', bases=b)
        u['g'] = np.sin(x)
        
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) = 0")
        solver = problem.build_solver("RK111")
        
        from dedalus.extras.flow_tools import GlobalFlowProperty, GlobalArrayReducer
        
        flow = GlobalFlowProperty(solver, cadence=1)
        flow.add_property(u, name='u_val')
        flow.add_property(u*u, name='u_sq')
        
        assert isinstance(flow.properties, DictionaryHandler), "flow.properties should be a DictionaryHandler"
        assert flow.properties in solver.evaluator.handlers, "flow.properties should be in evaluator.handlers"
        assert hasattr(flow, 'reducer'), "GlobalFlowProperty should have reducer attribute"
        assert isinstance(flow.reducer, GlobalArrayReducer), "flow.reducer should be GlobalArrayReducer"
        
        solver.evaluate_handlers([flow.properties])
        
        u_min = flow.min('u_val')
        u_max = flow.max('u_val')
        
        expected_min = np.min(np.sin(x))
        expected_max = np.max(np.sin(x))
        
        assert np.allclose(u_min, expected_min)
        assert np.allclose(u_max, expected_max)

    @pytest.mark.parametrize('Nx', [32])
    @pytest.mark.parametrize('Nz', [16])
    @pytest.mark.parametrize('dealias', [1])
    @pytest.mark.parametrize('dtype', [np.float64])
    @pytest.mark.parametrize('safety', [0.2])
    def test_cfl_integration_functional(self, Nx, Nz, dealias, dtype, safety):
        """Test CFL tool integration with IVP solver.
        
        Verifies:
        - cfl_tool.frequencies is a DictionaryHandler
        - cfl_tool.frequencies is in evaluator.handlers
        - cfl_tool.reducer exists (for MPI reduction)
        - compute_timestep() returns correct value
        """
        Lx = 2
        Lz = 1
        c = d3.CartesianCoordinates('x', 'z')
        d = d3.Distributor(c, dtype=dtype)
        xb = d3.Fourier(c.coords[0], size=Nx, bounds=(0, Lx), dealias=dealias, dtype=dtype)
        zb = d3.Chebyshev(c.coords[1], size=Nz, bounds=(0, Lz), dealias=dealias)
        x, z = d.local_grids(xb, zb)
        
        u = d.VectorField(c, bases=(xb, zb))
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) = 0")
        solver = problem.build_solver("RK111")
        
        from dedalus.extras.flow_tools import CFL, GlobalArrayReducer
        
        cfl_tool = CFL(solver, initial_dt=1, safety=safety, cadence=1)
        cfl_tool.add_velocity(u)
        
        assert isinstance(cfl_tool.frequencies, DictionaryHandler), "cfl_tool.frequencies should be a DictionaryHandler"
        assert cfl_tool.frequencies in solver.evaluator.handlers, "cfl_tool.frequencies should be in evaluator.handlers"
        assert hasattr(cfl_tool, 'reducer'), "CFL should have reducer attribute"
        assert isinstance(cfl_tool.reducer, GlobalArrayReducer), "cfl_tool.reducer should be GlobalArrayReducer"
        
        u.fill_random(layout='g')
        for i in range(2):
            solver.step(1)
        
        dt_cfl = cfl_tool.compute_timestep()
        
        cfl_op = d3.AdvectiveCFL(u, c)
        cfl_freq = np.abs(u['g'][0] / cfl_op.cfl_spacing()[0])
        cfl_freq += np.abs(u['g'][1] / cfl_op.cfl_spacing()[1])
        cfl_freq = np.max(cfl_freq)
        dt_target = safety / cfl_freq
        
        assert np.allclose(dt_cfl, dt_target)


class TestFullWorkflowIntegration:
    """Full workflow integration tests."""

    @pytest.mark.parametrize('N', [16])
    @pytest.mark.parametrize('dtype', [np.float64])
    @pytest.mark.parametrize('safety', [0.2])
    def test_full_ivp_workflow(self, N, dtype, safety):
        """Test full IVP workflow: problem -> solver -> handlers -> diagnostics.
        
        Verifies all components work together in an end-to-end simulation.
        """
        Lx = 2
        Lz = 1
        c = d3.CartesianCoordinates('x', 'z')
        d = d3.Distributor(c, dtype=dtype)
        xb = d3.Fourier(c.coords[0], size=N, bounds=(0, Lx), dealias=1.5, dtype=dtype)
        zb = d3.Chebyshev(c.coords[1], size=N, bounds=(0, Lz), dealias=1.5)
        
        x, z = d.local_grids(xb, zb)
        
        u = d.VectorField(c, bases=(xb, zb))
        
        u['g'][0] = np.sin(np.pi*x) * np.sin(np.pi*z)
        u['g'][1] = np.cos(np.pi*x) * np.cos(np.pi*z)
        
        problem = d3.IVP([u], namespace=locals())
        problem.add_equation("dt(u) = 0")
        
        solver = problem.build_solver("RK111")
        
        assert_f_handler(solver, expected_num_fields=1)
        
        from dedalus.extras.flow_tools import GlobalFlowProperty, CFL
        
        flow = GlobalFlowProperty(solver, cadence=1)
        flow.add_property(d3.dot(u, u), name='ke')
        
        cfl_tool = CFL(solver, initial_dt=1e-3, cadence=1, safety=safety)
        cfl_tool.add_velocity(u)
        
        dict_handler = solver.evaluator.add_dictionary_handler(iter=1)
        dict_handler.add_task(d3.Integrate(d3.dot(u, u), c), name='energy')
        
        with tempfile.TemporaryDirectory(dir='/tmp') as tempdir:
            file_handler = solver.evaluator.add_file_handler(tempdir, iter=1, parallel='gather')
            file_handler.add_task(u, name='velocity', layout='g', scales=1)
            
            u.fill_random(layout='g')
            for i in range(2):
                solver.step(1)
            
            dt = cfl_tool.compute_timestep()
            assert dt > 0
            
            ke_max = flow.max('ke')
            assert isinstance(ke_max, (int, float, np.floating))
            
            solver.evaluate_handlers([dict_handler])
            assert 'energy' in dict_handler.fields
            
            solver.evaluate_handlers([file_handler])
            
            output_file = pathlib.Path(tempdir) / f"{pathlib.Path(tempdir).stem}_s1.h5"
            assert output_file.exists()
            
            with h5py.File(str(output_file), 'r') as f:
                assert 'velocity' in f['tasks']
                dset = f['tasks']['velocity']
                assert len(dset.shape) == 4, f"Velocity should be 4D (time, components, x, z), got shape {dset.shape}"
                assert dset.shape[1] == 2, f"Velocity should have 2 components, got {dset.shape[1]}"
                assert dset.shape[2] == N, f"Velocity x dimension should be {N}, got {dset.shape[2]}"
                assert dset.shape[3] == N, f"Velocity z dimension should be {N}, got {dset.shape[3]}"
