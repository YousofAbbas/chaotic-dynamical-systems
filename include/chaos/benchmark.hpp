// chaos/benchmark.hpp
// Helpers for measuring how well each integrator preserves invariants and
// how it behaves as the step size is refined.
#pragma once

#include "integrators.hpp"
#include "types.hpp"

#include <cmath>
#include <string>

namespace chaos {

// ---- Energy drift trace ---------------------------------------------------
struct EnergyTrace {
    std::vector<double> times;
    std::vector<double> energies;
    std::vector<double> rel_drift;   // (E - E0) / |E0|
    std::string         method;
};

// Track energy along an RK4 integration of a system that exposes energy.
inline EnergyTrace rk4_energy_trace(const RHSFunction& f,
                                    const EnergyFunction& H,
                                    State y0, double tf, double dt,
                                    std::size_t sample_every = 100) {
    EnergyTrace trace;
    trace.method = "rk4";
    State y = std::move(y0);
    const double E0 = H(y);
    trace.times.push_back(0.0);
    trace.energies.push_back(E0);
    trace.rel_drift.push_back(0.0);

    double t = 0.0;
    std::size_t step = 0;
    while (t < tf) {
        const double h = std::min(dt, tf - t);
        rk4_step(f, t, y, h);
        t += h;
        ++step;
        if (step % sample_every == 0) {
            const double E = H(y);
            trace.times.push_back(t);
            trace.energies.push_back(E);
            trace.rel_drift.push_back((E - E0) / std::abs(E0));
        }
    }
    return trace;
}

// Track energy along a symplectic integration of a separable Hamiltonian.
inline EnergyTrace symplectic_energy_trace(const ForceFunction& a_func,
                                           const EnergyFunction& H,
                                           const State& q0, const State& p0,
                                           double tf, double dt,
                                           SymplecticMethod method,
                                           std::size_t sample_every = 100) {
    EnergyTrace trace;
    trace.method = (method == SymplecticMethod::Verlet)
                 ? "verlet" : "yoshida4";

    State q = q0, p = p0;
    State full(q.size() + p.size());
    auto pack = [&](State& f) {
        for (std::size_t i = 0; i < q.size(); ++i) f[i]            = q[i];
        for (std::size_t i = 0; i < p.size(); ++i) f[q.size() + i] = p[i];
    };

    pack(full);
    const double E0 = H(full);
    trace.times.push_back(0.0);
    trace.energies.push_back(E0);
    trace.rel_drift.push_back(0.0);

    double t = 0.0;
    std::size_t step = 0;
    while (t < tf) {
        const double h = std::min(dt, tf - t);
        if (method == SymplecticMethod::Verlet)
            velocity_verlet_step(a_func, t, q, p, h);
        else
            yoshida4_step(a_func, t, q, p, h);
        t += h;
        ++step;
        if (step % sample_every == 0) {
            pack(full);
            const double E = H(full);
            trace.times.push_back(t);
            trace.energies.push_back(E);
            trace.rel_drift.push_back((E - E0) / std::abs(E0));
        }
    }
    return trace;
}

// ---- Timestep refinement / stability sweep -------------------------------
// Compares fixed-step RK4 trajectories against a high-accuracy reference
// (computed with adaptive RK45 at very tight tolerance) at the final time.
struct StabilityPoint {
    double dt;
    double final_error;   // ||y_rk4(tf) - y_ref(tf)||
};

inline std::vector<StabilityPoint>
rk4_stability_sweep(const RHSFunction& f, const State& y0,
                    double tf, std::vector<double> dts) {
    // Reference solution: very tight RK45.
    DOPRI5Config tight;
    tight.rtol = 1e-12;
    tight.atol = 1e-14;
    auto ref_traj = integrate_dopri5(f, y0, 0.0, tf, tight, 1e-3, 0.0);
    const State y_ref = ref_traj.states.back();

    std::vector<StabilityPoint> out;
    for (double dt : dts) {
        State y = y0;
        double t = 0.0;
        while (t < tf) {
            const double h = std::min(dt, tf - t);
            rk4_step(f, t, y, h);
            t += h;
        }
        double e2 = 0.0;
        for (std::size_t i = 0; i < y.size(); ++i) {
            const double d = y[i] - y_ref[i];
            e2 += d * d;
        }
        out.push_back({dt, std::sqrt(e2)});
    }
    return out;
}

}  // namespace chaos
