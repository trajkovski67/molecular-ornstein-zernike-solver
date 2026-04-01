#!/usr/bin/env python3
"""Test FINUFFT batch interface performance improvement."""

import numpy as np
import finufft
import time
from concurrent.futures import ThreadPoolExecutor

# Test parameters
M =  1000000 # Source points
N = 20000000 # Target points  
n_trans = 10  # Number of simultaneous transforms

# Generate test data
np.random.seed(42)
x = 2 * np.pi * np.random.uniform(-0.5, 0.5, size=M)
y = 2 * np.pi * np.random.uniform(-0.5, 0.5, size=M)
z = 2 * np.pi * np.random.uniform(-0.5, 0.5, size=M)

s = 2 * np.pi * np.random.uniform(-0.5, 0.5, size=N)
t = 2 * np.pi * np.random.uniform(-0.5, 0.5, size=N)
u = 2 * np.pi * np.random.uniform(-0.5, 0.5, size=N)

# Generate complex coefficients for n_trans transforms
c_single = np.random.randn(M) + 1j * np.random.randn(M)
c_batch = np.random.randn(n_trans, M) + 1j * np.random.randn(n_trans, M)

print("="*100)
print("FINUFFT BATCH INTERFACE TEST")
print("="*100)
print(f"Source points: {M}")
print(f"Target points: {N}")
print(f"Number of transforms: {n_trans}")
print(f"FINUFFT version: {finufft.__version__}")
print()

# Test 1: Loop method (old way)
print("Testing loop method (old)...")
start = time.perf_counter()
results_loop = []
for i in range(n_trans):
    result = finufft.nufft3d3(x, y, z, c_batch[i], s, t, u, eps=1e-6)
    results_loop.append(result)
results_loop = np.array(results_loop)
time_loop = time.perf_counter() - start
print(f"  Time: {time_loop:.4f} s")
print(f"  Shape: {results_loop.shape}")
print()

# Test 2: Batch method (new way)
print("Testing batch method (new)...")
start = time.perf_counter()
results_batch = finufft.nufft3d3(x, y, z, c_batch, s, t, u, eps=1e-6)
time_batch = time.perf_counter() - start
print(f"  Time: {time_batch:.4f} s")
print(f"  Shape: {results_batch.shape}")
print()

# Test 3: Parallel loop method (using ThreadPoolExecutor)
print("Testing parallel loop method (ThreadPoolExecutor)...")
start = time.perf_counter()

def _nufft_single(i):
    return finufft.nufft3d3(x, y, z, c_batch[i], s, t, u, eps=1e-6)

with ThreadPoolExecutor(max_workers=n_trans) as executor:
    results_parallel_list = list(executor.map(_nufft_single, range(n_trans)))

results_parallel = np.array(results_parallel_list)
time_parallel = time.perf_counter() - start
print(f"  Time: {time_parallel:.4f} s")
print(f"  Shape: {results_parallel.shape}")
print()

# Verify correctness
max_diff = np.max(np.abs(results_loop - results_batch))
rel_error = max_diff / np.max(np.abs(results_batch))
max_diff_parallel = np.max(np.abs(results_loop - results_parallel))
rel_error_parallel = max_diff_parallel / np.max(np.abs(results_parallel))

print("="*100)
print("VERIFICATION")
print("="*100)
print(f"Loop vs Batch:")
print(f"  Max absolute difference: {max_diff:.2e}")
print(f"  Relative error: {rel_error:.2e}")
print(f"  Results match: {rel_error < 1e-10}")
print()
print(f"Loop vs Parallel:")
print(f"  Max absolute difference: {max_diff_parallel:.2e}")
print(f"  Relative error: {rel_error_parallel:.2e}")
print(f"  Results match: {rel_error_parallel < 1e-10}")
print()

# Performance comparison
speedup_batch = time_loop / time_batch
speedup_parallel = time_loop / time_parallel
print("="*100)
print("PERFORMANCE")
print("="*100)
print(f"Loop time:     {time_loop:.4f} s (baseline)")
print(f"Batch time:    {time_batch:.4f} s ({speedup_batch:.2f}x)")
print(f"Parallel time: {time_parallel:.4f} s ({speedup_parallel:.2f}x)")
print("="*100)

best_method = "loop"
best_time = time_loop
if time_batch < best_time:
    best_method = "batch"
    best_time = time_batch
if time_parallel < best_time:
    best_method = "parallel"
    best_time = time_parallel

print(f"\n✓ Best method for this problem size: {best_method.upper()}")
print(f"  Time: {best_time:.4f} s")
if best_method == "batch":
    print(f"  Speedup: {speedup_batch:.2f}x vs loop")
elif best_method == "parallel":
    print(f"  Speedup: {speedup_parallel:.2f}x vs loop")
