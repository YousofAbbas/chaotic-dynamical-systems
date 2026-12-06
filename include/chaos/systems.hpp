// chaos/systems.hpp
// Factory functions returning DynamicalSystem instances for the canonical
// chaotic / Hamiltonian test problems.
#pragma once

#include "types.hpp"

#include <cmath>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace chaos {

// =============== Lorenz 1963 ================================================
// dx/dt = sigma (y - x)
// dy/dt = x (rho - z) - y
// dz/dt = x y - beta z
// Classic chaotic attractor. Not Hamiltonian; volume contracting.
inline DynamicalSystem make_lorenz(double sigma = 10.0,
                                   double rho   = 28.0,
                                   double beta  = 8.0 / 3.0,
                                   State ic     = {1.0, 1.0, 1.0}) {
    DynamicalSystem s;
    s.name = "Lorenz";
    s.dim  = 3;
    s.initial_condition = std::move(ic);
    s.rhs = [sigma, rho, beta](double, const State& y, State& dy) {
        dy[0] = sigma * (y[1] - y[0]);
        dy[1] = y[0] * (rho - y[2]) - y[1];
        dy[2] = y[0] * y[1] - beta * y[2];
    };
    return s;
}

// =============== Rossler 1976 ===============================================
// dx/dt = -y - z
// dy/dt =  x + a y
// dz/dt =  b + z (x - c)
inline DynamicalSystem make_rossler(double a = 0.2,
                                    double b = 0.2,
                                    double c = 5.7,
                                    State ic = {0.1, 0.0, 0.0}) {
    DynamicalSystem s;
    s.name = "Rossler";
    s.dim  = 3;
    s.initial_condition = std::move(ic);
    s.rhs = [a, b, c](double, const State& y, State& dy) {
        dy[0] = -y[1] - y[2];
        dy[1] =  y[0] + a * y[1];
        dy[2] =  b + y[2] * (y[0] - c);
    };
    return s;
}

// =============== Planar double pendulum (Lagrangian form) ==================
// State y = (theta1, theta2, omega1, omega2).
// Equations from Lagrange's equations with two point masses on rigid rods:
inline DynamicalSystem make_double_pendulum(double m1 = 1.0, double m2 = 1.0,
                                            double L1 = 1.0, double L2 = 1.0,
                                            double g  = 9.81,
                                            State ic = {M_PI / 2, M_PI / 2,
                                                        0.0, 0.0}) {
    DynamicalSystem s;
    s.name = "DoublePendulum";
    s.dim  = 4;
    s.initial_condition = std::move(ic);

    s.rhs = [m1, m2, L1, L2, g](double, const State& y, State& dy) {
        const double th1 = y[0], th2 = y[1], w1 = y[2], w2 = y[3];
        const double s12 = std::sin(th1 - th2);
        const double c12 = std::cos(th1 - th2);
        const double M   = 2.0 * m1 + m2 - m2 * std::cos(2.0 * (th1 - th2));

        dy[0] = w1;
        dy[1] = w2;
        dy[2] = (-g * (2.0 * m1 + m2) * std::sin(th1)
                 - m2 * g * std::sin(th1 - 2.0 * th2)
                 - 2.0 * s12 * m2 *
                       (w2 * w2 * L2 + w1 * w1 * L1 * c12)) /
                (L1 * M);
        dy[3] = (2.0 * s12 *
                 (w1 * w1 * L1 * (m1 + m2)
                  + g * (m1 + m2) * std::cos(th1)
                  + w2 * w2 * L2 * m2 * c12)) /
                (L2 * M);
    };

    s.energy = [m1, m2, L1, L2, g](const State& y) {
        const double th1 = y[0], th2 = y[1], w1 = y[2], w2 = y[3];
        const double c12 = std::cos(th1 - th2);
        const double T = 0.5 * m1 * L1 * L1 * w1 * w1
                       + 0.5 * m2 * (L1 * L1 * w1 * w1
                                    + L2 * L2 * w2 * w2
                                    + 2.0 * L1 * L2 * w1 * w2 * c12);
        // Potential measured from the hanging-down equilibrium so E >= 0.
        const double V = (m1 + m2) * g * L1 * (1.0 - std::cos(th1))
                       +  m2 * g * L2 * (1.0 - std::cos(th2));
        return T + V;
    };
    return s;
}

// =============== Simple pendulum (separable Hamiltonian) ===================
// Used for the symplectic-vs-non-symplectic energy benchmark.
// q = theta, p = omega (mass-normalised). H = 0.5 p^2 + (g/L)(1 - cos q).
inline DynamicalSystem make_simple_pendulum(double g = 9.81, double L = 1.0,
                                            State ic = {1.0, 0.0}) {
    DynamicalSystem s;
    s.name = "SimplePendulum";
    s.dim  = 2;
    s.dof  = 1;
    s.is_separable = true;
    s.initial_condition = std::move(ic);

    s.rhs = [g, L](double, const State& y, State& dy) {
        dy[0] = y[1];
        dy[1] = -(g / L) * std::sin(y[0]);
    };
    s.force = [g, L](double, const State& q, State& a) {
        a[0] = -(g / L) * std::sin(q[0]);
    };
    s.energy = [g, L](const State& y) {
        return 0.5 * y[1] * y[1] + (g / L) * (1.0 - std::cos(y[0]));
    };
    return s;
}

// =============== Henon-Heiles 1964 (separable Hamiltonian) =================
// q = (x, y), p = (px, py).
// H = 1/2 (px^2 + py^2) + 1/2 (x^2 + y^2) + x^2 y - y^3 / 3.
// Bounded, chaotic above E ~ 1/8. Generates beautiful Poincare sections.
inline DynamicalSystem make_henon_heiles(State ic = {0.0, 0.1, 0.5, 0.0}) {
    DynamicalSystem s;
    s.name = "HenonHeiles";
    s.dim  = 4;
    s.dof  = 2;
    s.is_separable = true;
    s.initial_condition = std::move(ic);

    s.rhs = [](double, const State& z, State& dz) {
        const double x = z[0], y = z[1], px = z[2], py = z[3];
        dz[0] = px;
        dz[1] = py;
        dz[2] = -x - 2.0 * x * y;
        dz[3] = -y - x * x + y * y;
    };
    s.force = [](double, const State& q, State& a) {
        const double x = q[0], y = q[1];
        a[0] = -x - 2.0 * x * y;
        a[1] = -y - x * x + y * y;
    };
    s.energy = [](const State& z) {
        const double x = z[0], y = z[1], px = z[2], py = z[3];
        return 0.5 * (px * px + py * py)
             + 0.5 * (x * x + y * y)
             + x * x * y - y * y * y / 3.0;
    };
    return s;
}

}  // namespace chaos
