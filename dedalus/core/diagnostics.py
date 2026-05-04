"""
Adaptive diagnostic snapshots for solver monitoring.

This module provides lightweight diagnostic snapshots that can be configured
to monitor Fields, Operators, or scalar expressions during IVP/LBVP/NLBVP
runs. Snapshots are triggered based on iteration steps, simulation time,
or timestep changes. Diagnostic data includes max, min, L2 norm, and
NaN/Inf status.
"""

import numpy as np
from mpi4py import MPI
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Optional, List, Dict, Union

from .field import Field
from .evaluator import Handler
from ..extras.flow_tools import GlobalArrayReducer

import logging
logger = logging.getLogger(__name__.split('.')[-1])


@dataclass
class DiagnosticSnapshot:
    """
    Lightweight data class for storing a single diagnostic snapshot.
    
    Attributes
    ----------
    task_name : str
        Name of the diagnostic task.
    iteration : int
        Iteration number when snapshot was taken.
    sim_time : float
        Simulation time when snapshot was taken (IVP only).
    wall_time : float
        Wall clock time when snapshot was taken.
    dt : float
        Timestep size (IVP only).
    max_val : float
        Maximum value of the field/operator.
    min_val : float
        Minimum value of the field/operator.
    l2_norm : float
        L2 norm of the field/operator.
    has_nan : bool
        Whether any NaN values were detected.
    has_inf : bool
        Whether any Inf values were detected.
    trigger : str
        Type of trigger that caused this snapshot.
    """
    task_name: str
    iteration: int
    sim_time: float = 0.0
    wall_time: float = 0.0
    dt: float = 0.0
    max_val: float = 0.0
    min_val: float = 0.0
    l2_norm: float = 0.0
    has_nan: bool = False
    has_inf: bool = False
    trigger: str = ""
    
    def __repr__(self):
        return (f"DiagnosticSnapshot(task='{self.task_name}', iter={self.iteration}, "
                f"max={self.max_val:.4e}, min={self.min_val:.4e}, "
                f"nan={self.has_nan}, inf={self.has_inf}, trigger='{self.trigger}')")


class DiagnosticsHandler(Handler):
    """
    Handler for adaptive diagnostic snapshots.
    
    This handler monitors expressions and captures lightweight snapshots
    when triggered. All snapshots are stored in memory for later access.
    
    Parameters
    ----------
    dist : distributor object
        Problem distributor.
    vars : dict
        Variables namespace for parsing string expressions.
    iter : int, optional
        Iteration cadence for triggering snapshots.
    sim_dt : float, optional
        Simulation time cadence for triggering snapshots (IVP only).
    wall_dt : float, optional
        Wall time cadence for triggering snapshots.
    dt_change_threshold : float, optional
        Fractional change threshold for timestep-based triggering.
    custom_schedule : function, optional
        Custom scheduling function returning boolean for triggering.
    max_snapshots : int, optional
        Maximum number of snapshots to store per task (default: 1000).
    """
    
    TRIGGER_ITER = "iteration"
    TRIGGER_SIM_TIME = "sim_time"
    TRIGGER_WALL_TIME = "wall_time"
    TRIGGER_DT_CHANGE = "dt_change"
    TRIGGER_CUSTOM = "custom"
    
    def __init__(self, dist, vars, iter=None, sim_dt=None, wall_dt=None,
                 dt_change_threshold=None, custom_schedule=None, max_snapshots=1000):
        super().__init__(dist, vars, iter=iter, sim_dt=sim_dt, wall_dt=wall_dt,
                        custom_schedule=custom_schedule)
        self.dt_change_threshold = dt_change_threshold
        self.max_snapshots = max_snapshots
        
        self._snapshots: Dict[str, List[DiagnosticSnapshot]] = defaultdict(list)
        self._last_dt: Optional[float] = None
        self._reducer = GlobalArrayReducer(dist.comm_cart)
        self._enabled = True
        self._current_trigger: str = ""
    
    @property
    def enabled(self):
        return self._enabled
    
    @enabled.setter
    def enabled(self, value):
        self._enabled = bool(value)
    
    def snapshots(self, task_name: Optional[str] = None):
        if task_name is not None:
            return list(self._snapshots.get(task_name, []))
        return {k: list(v) for k, v in self._snapshots.items()}
    
    def clear(self):
        self._snapshots.clear()
        self._last_dt = None
    
    def check_schedule(self, **kw):
        if not self._enabled:
            return False
        
        scheduled = False
        trigger = ""
        
        iteration = kw.get('iteration', 0)
        wall_time = kw.get('wall_time', 0)
        sim_time = kw.get('sim_time', 0)
        timestep = kw.get('timestep', 0)
        
        if self.wall_dt:
            wall_div = wall_time // self.wall_dt
            if wall_div > self.last_wall_div:
                scheduled = True
                trigger = self.TRIGGER_WALL_TIME
                self.last_wall_div = wall_div
        
        if self.sim_dt:
            t = sim_time
            dt = timestep
            closest_sim_div = int(np.round(t / self.sim_dt))
            if closest_sim_div > self.last_sim_div:
                closest_sim_time = closest_sim_div * self.sim_dt
                if abs(t - closest_sim_time) < abs(t + dt - closest_sim_time):
                    scheduled = True
                    trigger = self.TRIGGER_SIM_TIME
                    self.last_sim_div = closest_sim_div
        
        if self.iter:
            iter_div = iteration // self.iter
            if iter_div > self.last_iter_div:
                scheduled = True
                trigger = self.TRIGGER_ITER
                self.last_iter_div = iter_div
        
        if self.custom_schedule:
            if self.custom_schedule(**kw):
                scheduled = True
                trigger = self.TRIGGER_CUSTOM
        
        if self.dt_change_threshold is not None and timestep > 0:
            if self._last_dt is not None:
                rel_change = abs(timestep - self._last_dt) / max(abs(self._last_dt), 1e-300)
                if rel_change >= self.dt_change_threshold:
                    scheduled = True
                    trigger = self.TRIGGER_DT_CHANGE
            self._last_dt = timestep
        
        self._current_trigger = trigger
        return scheduled
    
    def _compute_diagnostics(self, field: Field) -> Dict[str, Any]:
        field.change_scales(field.domain.dealias)
        field.require_grid_space()
        data = field.data
        
        local_has_nan = np.any(np.isnan(data)) if data.size else False
        local_has_inf = np.any(np.isinf(data)) if data.size else False
        
        global_has_nan = self._reducer.reduce_scalar(local_has_nan, MPI.LOR)
        global_has_inf = self._reducer.reduce_scalar(local_has_inf, MPI.LOR)
        
        finite_mask = np.isfinite(data)
        finite_data = data[finite_mask] if finite_mask.size else np.array([])
        
        if finite_data.size:
            global_max = self._reducer.global_max(finite_data, empty=-np.inf)
            global_min = self._reducer.global_min(finite_data, empty=np.inf)
        else:
            global_max = -np.inf
            global_min = np.inf
        
        l2_norm = field.allreduce_L2_norm()
        
        return {
            'max': global_max,
            'min': global_min,
            'l2_norm': l2_norm,
            'has_nan': bool(global_has_nan),
            'has_inf': bool(global_has_inf),
        }
    
    def process(self, iteration=0, wall_time=0, sim_time=0, timestep=0):
        if not self._enabled:
            return
        
        trigger = self._current_trigger
        
        for task in self.tasks:
            task_name = task['name']
            out = task['out']
            
            if out is None:
                continue
            
            diagnostics = self._compute_diagnostics(out)
            
            snapshot = DiagnosticSnapshot(
                task_name=task_name,
                iteration=iteration,
                sim_time=sim_time,
                wall_time=wall_time,
                dt=timestep,
                max_val=diagnostics['max'],
                min_val=diagnostics['min'],
                l2_norm=diagnostics['l2_norm'],
                has_nan=diagnostics['has_nan'],
                has_inf=diagnostics['has_inf'],
                trigger=trigger,
            )
            
            snapshots = self._snapshots[task_name]
            snapshots.append(snapshot)
            
            while len(snapshots) > self.max_snapshots:
                snapshots.pop(0)
            
            if diagnostics['has_nan'] or diagnostics['has_inf']:
                logger.warning(f"NaN/Inf detected in task '{task_name}' at iteration {iteration}")


__all__ = ['DiagnosticSnapshot', 'DiagnosticsHandler']
