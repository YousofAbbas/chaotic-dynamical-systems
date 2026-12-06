# Chaotic Dynamical Systems Engine

Chaos describes deterministic nonlinear systems that exhibit extreme sensitivity to initial conditions, where small perturbations can lead to exponentially diverging trajectories and unpredictable long-term behaviour.

## Lorenz Attractor

Originally developed as a simplified model of atmospheric convection, the Lorenz system is described by three coupled nonlinear differential equations:

$$
\begin{aligned}
\dot{x} &= \sigma(y-x)\\
\dot{y} &= x(\rho-z)-y\\
\dot{z} &= xy-\beta z
\end{aligned}
$$

Here, $x$ represents the intensity of convection, while $y$ and $z$ describe temperature variations within the fluid. The parameters $\sigma$, $\rho$ and $\beta$ represent the Prandtl number, scaled Rayleigh number and a geometric factor respectively.

<p align="center">
  <img src="figures/lorenz.png" width="580" alt="Lorenz attractor">
</p>

## Rössler Attractor

The Rössler system generates chaotic behaviour through the stretching and folding of trajectories in three-dimensional phase space.

$$
\begin{aligned}
\dot{x} &= -y-z\\
\dot{y} &= x+ay\\
\dot{z} &= b+z(x-c)
\end{aligned}
$$

Here, $x$, $y$ and $z$ are the state variables, while $a$, $b$ and $c$ are control parameters governing the linear feedback, constant forcing and nonlinear evolution of the system.

<p align="center">
  <img src="figures/rossler.png" width="580" alt="Rössler attractor">
</p>

## Double Pendulum

The double pendulum consists of two coupled pendulums whose motion is governed by nonlinear equations derived from Lagrangian mechanics.

For equal masses and rod lengths, the equations of motion are:

$$
\ddot{\theta}_1 =
\frac{
-g(2\sin\theta_1-\sin\theta_2\cos\Delta)
-L\sin\Delta(\dot{\theta}_2^2+\dot{\theta}_1^2\cos\Delta)
}{
L(2-\cos^2\Delta)
}
$$

$$
\ddot{\theta}_2 =
\frac{
\sin\Delta(2L\dot{\theta}_1^2+L\dot{\theta}_2^2\cos\Delta+2g\cos\theta_1)
}{
L(2-\cos^2\Delta)
}
$$

where $\theta_1$ and $\theta_2$ are the angular displacements from the downward vertical, $\Delta=\theta_1-\theta_2$, $L$ is the length of each rod and $g$ is the gravitational acceleration. Dots denote derivatives with respect to time.

<p align="center">
  <img src="figures/pendulum.png" width="580" alt="Double pendulum trajectory">
</p>

## Numerical Methods

The numerical engine is implemented in C++17 using an adaptive Dormand-Prince RK45 integrator. Fourth- and fifth-order approximations are used to estimate the local truncation error and dynamically adjust the timestep.

Classical fourth-order Runge-Kutta (RK4), velocity Verlet and fourth-order Yoshida integration are also implemented to investigate numerical convergence, stability and long-term energy conservation. The latter two are symplectic methods designed to preserve the geometric structure of Hamiltonian systems.

Simulation data is exported to CSV and visualised using NumPy and Matplotlib, with orthographic projections and time-dependent colouring used to represent the trajectories.

## Quantifying Chaos

The sensitivity of a dynamical system to initial conditions can be quantified using the largest Lyapunov exponent, $\lambda_{\max}$:

$$
\|\delta\mathbf{x}(t)\| \approx
\|\delta\mathbf{x}(0)\|e^{\lambda_{\max}t}
$$

where $\delta\mathbf{x}(0)$ is the initial separation between two neighbouring trajectories and $\delta\mathbf{x}(t)$ is their separation at time $t$.

The largest Lyapunov exponent is estimated using the Benettin algorithm, which periodically renormalises the separation between neighbouring trajectories and measures their average logarithmic divergence.

For the Lorenz system, the numerical estimate is:

$$
\lambda_{\max}\approx0.91
$$

per model time unit. The positive exponent indicates exponential sensitivity to initial conditions.

Poincaré sections are also computed for the Lorenz and Hénon-Heiles systems to investigate regular and chaotic structures in phase space.

## Build and Run

Requires a C++17 compiler, Make, Python, NumPy and Matplotlib.

```bash
python3 -m pip install numpy matplotlib
make
./chaos all
python3 visualize.py
```

To generate the trajectory visualisations:

```bash
make snapshots
```

### Windows

Using an x64 Visual Studio Developer Command Prompt:

```bat
cl /std:c++17 /EHsc /O2 /Iinclude src\main.cpp /Fe:chaos.exe
chaos.exe all
py -m pip install numpy matplotlib
py visualize.py
py snapshots.py
```

p.s built locally in nov 2025
