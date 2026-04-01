#!/usr/bin/env python3
"""
Profiling script for MOZSolver performance analysis.

Run this to get detailed timing breakdown of solve operations.
"""

import time
import numpy as np
from contextlib import contextmanager


class SolverProfiler:
    """Profile MOZSolver operations with detailed timing."""
    
    def __init__(self):
        self.timings = {}
        self.counts = {}
    
    @contextmanager
    def timer(self, name):
        """Context manager for timing code blocks."""
        start = time.perf_counter()
        yield
        elapsed = time.perf_counter() - start
        
        if name not in self.timings:
            self.timings[name] = 0.0
            self.counts[name] = 0
        
        self.timings[name] += elapsed
        self.counts[name] += 1
    
    def report(self):
        """Print timing report."""
        total = sum(self.timings.values())
        
        print("\n" + "="*100)
        print("SOLVER PROFILING REPORT")
        print("="*100)
        print(f"{'Operation':<30} {'Total (s)':<12} {'Calls':<8} {'Avg (ms)':<10} {'%':<8}")
        print("-"*70)
        
        # Sort by total time
        sorted_items = sorted(self.timings.items(), key=lambda x: x[1], reverse=True)
        
        for name, t in sorted_items:
            count = self.counts[name]
            avg_ms = (t / count) * 1000
            pct = (t / total) * 100
            print(f"{name:<30} {t:<12.4f} {count:<8} {avg_ms:<10.2f} {pct:<8.1f}")
        
        print("-"*70)
        print(f"{'TOTAL':<30} {total:<12.4f}")
        print("="*100 + "\n")
    
    def reset(self):
        """Clear all timing data."""
        self.timings.clear()
        self.counts.clear()


# Global profiler instance
_profiler = SolverProfiler()


def get_profiler():
    """Get the global profiler instance."""
    return _profiler


def add_profiling_to_solver(solver):
    """
    Monkey-patch profiling into a MOZSolver instance.
    
    Usage:
        from moz.profiling import add_profiling_to_solver, get_profiler
        
        solver = MOZSolver(...)
        add_profiling_to_solver(solver)
        
        result = solver.solve(...)
        
        get_profiler().report()
    """
    profiler = get_profiler()
    
    # Save original methods
    original_closure_apply = solver.closure.apply
    original_nufft_forward = solver._nufft_forward
    original_nufft_inverse = solver._nufft_inverse
    original_solve_oz = solver._solve_oz_kspace
    
    if hasattr(solver.strategy, '_diis_extrapolation'):
        original_strategy_update = solver.strategy._diis_extrapolation
        strategy_name = "DIIS extrapolation"
    elif hasattr(solver.strategy, '_anderson_extrapolation'):
        original_strategy_update = solver.strategy._anderson_extrapolation
        strategy_name = "Anderson extrapolation"
    else:
        original_strategy_update = None
        strategy_name = None
    
    # Wrap closure
    def profiled_closure_apply(gamma):
        with profiler.timer("Closure apply"):
            return original_closure_apply(gamma)
    
    # Wrap NUFFT forward
    def profiled_nufft_forward(arr):
        with profiler.timer("NUFFT forward"):
            return original_nufft_forward(arr)
    
    # Wrap NUFFT inverse
    def profiled_nufft_inverse(arr_k):
        with profiler.timer("NUFFT inverse"):
            return original_nufft_inverse(arr_k)
    
    # Wrap OZ solver
    def profiled_solve_oz(c_k):
        with profiler.timer("OZ solve (k-space)"):
            return original_solve_oz(c_k)
    
    # Wrap strategy extrapolation
    if original_strategy_update:
        def profiled_strategy_update():
            with profiler.timer(strategy_name):
                return original_strategy_update()
        
        if hasattr(solver.strategy, '_diis_extrapolation'):
            solver.strategy._diis_extrapolation = profiled_strategy_update
        elif hasattr(solver.strategy, '_anderson_extrapolation'):
            solver.strategy._anderson_extrapolation = profiled_strategy_update
    
    # Apply patches
    solver.closure.apply = profiled_closure_apply
    solver._nufft_forward = profiled_nufft_forward
    solver._nufft_inverse = profiled_nufft_inverse
    solver._solve_oz_kspace = profiled_solve_oz
    
    print("✓ Profiling enabled for solver")


if __name__ == "__main__":
    print(__doc__)
