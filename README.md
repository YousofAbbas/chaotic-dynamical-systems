# Chaotic Dynamical Systems Engine

A C++17 project for simulating nonlinear motion and measuring how nearby trajectories diverge.

<p align="center"><img src="figures/lorenz.png" width="580" alt="Two lobes of the Lorenz attractor traced in violet and gold"></p>

**Lorenz attractor.** A single trajectory switches between two unstable equilibria. Colour follows elapsed simulation time, from violet to gold.

| Rössler attractor | Double pendulum |
|:---:|:---:|
| <img src="figures/rossler.png" width="245" alt="Rössler spiral folding upwards"> | <img src="figures/pendulum.png" width="340" alt="Planar path of the lower bob and final rod positions"> |
| A spiral in three-dimensional phase space. | The lower bob’s path over 18 seconds, with the rods drawn at the final instant. |

## Numerical methods

The C++ solver integrates the three trajectories with adaptive Dormand–Prince RK45. Each trial step produces fourth- and fifth-order estimates. Their difference determines whether to accept the step and how far to advance on the next one. Python reads the sampled states and renders the figures.

For the Lorenz system, a second trajectory starts a small distance from the first. The code periodically measures their separation and resets the perturbation. Averaging its logarithmic growth gives a largest Lyapunov exponent of approximately **0.91 per model time unit** in the supplied configuration.

The engine also computes Poincaré sections for Lorenz and Hénon–Heiles, and compares the energy drift of RK4, velocity Verlet and fourth-order Yoshida integration on a simple pendulum.

## Build and run

From the project root, with a C++17 compiler, Make and Python 3 installed:

```sh
python3 -m pip install numpy matplotlib
make snapshots
```

The simulation writes CSV files to `output/`. The three white-background figures are rendered to `output/snapshots/`. To run the diagnostics and plot their results:

```sh
./chaos all
python3 visualize.py
```

On Windows, use an x64 Visual Studio Developer Command Prompt:

```bat
cl /std:c++17 /EHsc /O2 /Iinclude src\main.cpp /Fe:chaos.exe
chaos.exe all
py -m pip install numpy matplotlib
py snapshots.py
```
