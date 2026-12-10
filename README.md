# chiplet-thermal

FP64 steady-state heat conduction through a 2D cross-section of a 2.5D chiplet package. Compute-die and HBM power flow through a layered substrate, interposer, die, and thermal-interface-material stack. Serial-host and HIP-API GPU Jacobi solvers are included.

The useful outputs are hot-spot placement and lateral heat spreading. This is a validated research model, not a qualified commercial package or TIM simulation.

## TIM comparison

Two matched sweeps compare a polymer-like TIM at 5 W/m·K with bulk indium at 86 W/m·K. Every power point converged in both runs.

| Compute power | Polymer-like 5 W/m·K | Indium bulk 86 W/m·K | Reduction |
|--:|--:|--:|--:|
| 25 W | 376.39 K | 329.00 K | 47.39 K |
| 100 W | 535.55 K | 350.16 K | 185.39 K |
| 150 W | 644.01 K | 365.84 K | 278.17 K |

At 150 W, the HBM maximum falls from 489.26 K to 360.05 K. The 86 W/m·K figure is [bulk conductivity](https://www.indium.com/products/thermal-interface-materials/solder-tims/), not total thermal resistance.

Artifacts include the [default heat map](data/heatmap_100W.png), [power sweep](data/sweep.png), and [TIM comparison](data/tim_comparison.png).

## Validation

The default calculation uses a 600 x 36 grid at 0.05 mm spacing on an RTX 5060 Laptop with CUDA 13.2. Host and GPU execute the same FP64 Jacobi iteration.

- The 1D analytic-limit result is 391.4200 K versus 391.4234 K analytic: 0.0047% difference. A direct sparse solve attributes this residual to Jacobi stopping slack, not discretization error.
- Default energy balance is 120.000000 W input versus 119.99963 W outward flux: 0.0003% residual.
- Host/GPU field difference is 3.1e-5 K in the 1D case and 5.0e-10 K in the default 2D case.
- The indium 100 W host/GPU field difference is 2.99e-5 K.
- CTest covers analytic limits, energy balance, nondefault TIM conductivity, fresh-GPU/preserved-host field regression, input validation, argument ordering, and exact iteration caps. Sixteen checks pass in one CTest target.

The preserved indium fields, scenario parameters, hashes, convergence records, and reproduction commands are in `data/tim_indium_100W/MANIFEST.md`.

## Build and reproduce

Requires CMake 3.20+, a CUDA toolchain, and Python 3 with NumPy and Matplotlib.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Reproduce the matched TIM sweeps and comparison:

```bash
./build/thermal_batched --k-tim 0.005 --out data/sweep_polymer.csv
./build/thermal_batched --k-tim 0.086 --out data/sweep_indium.csv
python3 tools/compare_tim.py
```

The GPU source uses the HIP API through `include/hip_shim.h`. Numerical results are recorded through the CUDA shim. Thermal AMD runtime validation has not been performed.

## Repository guide

- `docs/THERMAL.md`: geometry, materials, boundary conditions, and numerics.
- `docs/RUNGS.md`: the full measurement and verification record, including residual-window timing.
- `src/thermal_reference.cpp`: host reference solver.
- `src/thermal_batched.cu`: HIP-API GPU solver.
- `data/`: fields, sweeps, plots, and preserved evidence.

## Model limits

The 2D slice carries each die's full power through 1 mm of unit depth. That raises areal power density and absolute temperatures relative to a real 3D package. Use the Kelvin values for comparisons inside the model, not as production-node predictions.

Convection, transient response, 3D geometry, per-layer TIM stacks, contact resistance, warpage, and liquid-cooling correlations are not modeled.

## Future work

A coupled workload/thermal study needs measured workload-power inputs and identical thermal scenarios. Preserve scenario parameters and input provenance, and check energy balance on every matched scenario.
