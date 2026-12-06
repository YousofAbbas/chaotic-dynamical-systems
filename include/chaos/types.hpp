// chaos/types.hpp
// Common types and small vector helpers for the chaotic dynamics engine.
#pragma once

#include <cmath>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace chaos {

// State vector: heap-allocated so dimension can be set at runtime.
using State = std::vector<double>;

// Right-hand side of an autonomous or non-autonomous ODE: dy/dt = f(t, y).
// Output is written into `dydt` (which is sized to match `y`).
using RHSFunction =
    std::function<void(double t, const State& y, State& dydt)>;

// Optional invariant (e.g. mechanical energy / Hamiltonian).
using EnergyFunction = std::function<double(const State&)>;

// For separable Hamiltonian systems, the "force" maps q (positions only)
// to mass-normalised acceleration a(q) = -(1/m) dV/dq.
using ForceFunction =
    std::function<void(double t, const State& q, State& a)>;

// Bundle describing one dynamical system instance.
struct DynamicalSystem {
    std::string name;
    std::size_t dim = 0;          // total state dimension
    RHSFunction rhs;              // always present
    EnergyFunction energy;        // may be empty
    State initial_condition;

    // Filled only when the system has a separable Hamiltonian
    // H(q,p) = T(p) + V(q) and we want symplectic integration.
    bool is_separable = false;
    std::size_t dof = 0;          // # of q components (so dim = 2*dof)
    ForceFunction force;          // a(q)

    bool has_energy() const { return static_cast<bool>(energy); }
    bool has_force()  const { return static_cast<bool>(force);  }
};

// ---- minimal vector arithmetic on State -----------------------------------

inline State operator+(const State& a, const State& b) {
    State r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = a[i] + b[i];
    return r;
}
inline State operator-(const State& a, const State& b) {
    State r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = a[i] - b[i];
    return r;
}
inline State operator*(double s, const State& a) {
    State r(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) r[i] = s * a[i];
    return r;
}
inline State operator*(const State& a, double s) { return s * a; }

inline State& operator+=(State& a, const State& b) {
    for (std::size_t i = 0; i < a.size(); ++i) a[i] += b[i];
    return a;
}

inline double norm2(const State& a) {
    double s = 0.0;
    for (double v : a) s += v * v;
    return s;
}
inline double norm(const State& a) { return std::sqrt(norm2(a)); }

inline double dot(const State& a, const State& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

}  // namespace chaos
