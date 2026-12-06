// chaos/integrators.hpp
// Numerical integrators used by the engine.
//
//   * rk4_step          - classical fixed-step Runge-Kutta 4
//   * dopri5_step       - adaptive Dormand-Prince 5(4) embedded RK
//   * velocity_verlet   - 2nd-order symplectic, separable Hamiltonians
//   * yoshida4          - 4th-order symplectic via Yoshida's triple jump
//
// Plus high-level drivers that record a Trajectory.
#pragma once

#include "types.hpp"

#include <algorithm>
#include <cmath>

namespace chaos {

// ============================ Fixed-step RK4 ===============================
inline void rk4_step(const RHSFunction& f, double t, State& y, double dt) {
    const std::size_t n = y.size();
    State k1(n), k2(n), k3(n), k4(n), tmp(n);

    f(t, y, k1);
    for (std::size_t i = 0; i < n; ++i) tmp[i] = y[i] + 0.5 * dt * k1[i];
    f(t + 0.5 * dt, tmp, k2);
    for (std::size_t i = 0; i < n; ++i) tmp[i] = y[i] + 0.5 * dt * k2[i];
    f(t + 0.5 * dt, tmp, k3);
    for (std::size_t i = 0; i < n; ++i) tmp[i] = y[i] + dt * k3[i];
    f(t + dt, tmp, k4);

    for (std::size_t i = 0; i < n; ++i) {
        y[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
}

// ============================ Adaptive RK45 ================================
// Dormand-Prince 5(4) embedded pair with PI-style step controller.
// References: Hairer, Norsett, Wanner, "Solving ODEs I", Section II.5.
struct DOPRI5Config {
    double rtol       = 1e-8;
    double atol       = 1e-10;
    double safety     = 0.9;
    double min_factor = 0.2;
    double max_factor = 5.0;
    double dt_min     = 1e-14;
    double dt_max     = 1.0;
};

// Performs one trial step of size `dt`. On acceptance, advances (t, y) and
// returns true; in either case `dt` is updated to the suggestion for the next
// step. The error norm is also written into `out_err` for diagnostics.
inline bool dopri5_step(const RHSFunction& f, double& t, State& y, double& dt,
                        const DOPRI5Config& cfg, double* out_err = nullptr) {
    // Dormand-Prince coefficients.
    static constexpr double c2 = 1.0 / 5.0;
    static constexpr double c3 = 3.0 / 10.0;
    static constexpr double c4 = 4.0 / 5.0;
    static constexpr double c5 = 8.0 / 9.0;

    static constexpr double a21 = 1.0 / 5.0;
    static constexpr double a31 = 3.0 / 40.0,    a32 = 9.0 / 40.0;
    static constexpr double a41 = 44.0 / 45.0,   a42 = -56.0 / 15.0,
                            a43 = 32.0 / 9.0;
    static constexpr double a51 = 19372.0 / 6561.0,
                            a52 = -25360.0 / 2187.0,
                            a53 = 64448.0 / 6561.0,
                            a54 = -212.0 / 729.0;
    static constexpr double a61 = 9017.0 / 3168.0,
                            a62 = -355.0 / 33.0,
                            a63 = 46732.0 / 5247.0,
                            a64 = 49.0 / 176.0,
                            a65 = -5103.0 / 18656.0;
    // 5th-order weights b_i (also a7_i):
    static constexpr double b1 = 35.0 / 384.0,
                            b3 = 500.0 / 1113.0,
                            b4 = 125.0 / 192.0,
                            b5 = -2187.0 / 6784.0,
                            b6 = 11.0 / 84.0;
    // Error coefficients (b_i - b*_i):
    static constexpr double e1 = 71.0 / 57600.0;
    static constexpr double e3 = -71.0 / 16695.0;
    static constexpr double e4 = 71.0 / 1920.0;
    static constexpr double e5 = -17253.0 / 339200.0;
    static constexpr double e6 = 22.0 / 525.0;
    static constexpr double e7 = -1.0 / 40.0;

    const std::size_t n = y.size();
    State k1(n), k2(n), k3(n), k4(n), k5(n), k6(n), k7(n), tmp(n), y_new(n);

    f(t, y, k1);

    for (std::size_t i = 0; i < n; ++i) tmp[i] = y[i] + dt * a21 * k1[i];
    f(t + c2 * dt, tmp, k2);

    for (std::size_t i = 0; i < n; ++i)
        tmp[i] = y[i] + dt * (a31 * k1[i] + a32 * k2[i]);
    f(t + c3 * dt, tmp, k3);

    for (std::size_t i = 0; i < n; ++i)
        tmp[i] = y[i] + dt * (a41 * k1[i] + a42 * k2[i] + a43 * k3[i]);
    f(t + c4 * dt, tmp, k4);

    for (std::size_t i = 0; i < n; ++i)
        tmp[i] = y[i] + dt * (a51 * k1[i] + a52 * k2[i] + a53 * k3[i]
                              + a54 * k4[i]);
    f(t + c5 * dt, tmp, k5);

    for (std::size_t i = 0; i < n; ++i)
        tmp[i] = y[i] + dt * (a61 * k1[i] + a62 * k2[i] + a63 * k3[i]
                              + a64 * k4[i] + a65 * k5[i]);
    f(t + dt, tmp, k6);

    for (std::size_t i = 0; i < n; ++i)
        y_new[i] = y[i] + dt * (b1 * k1[i] + b3 * k3[i] + b4 * k4[i]
                                + b5 * k5[i] + b6 * k6[i]);
    f(t + dt, y_new, k7);

    // Embedded error estimate, scaled by the user-supplied tolerances.
    double err_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double e = dt * (e1 * k1[i] + e3 * k3[i] + e4 * k4[i]
                              + e5 * k5[i] + e6 * k6[i] + e7 * k7[i]);
        const double sc = cfg.atol
                        + cfg.rtol * std::max(std::abs(y[i]),
                                              std::abs(y_new[i]));
        const double r = e / sc;
        err_sq += r * r;
    }
    const double err = std::sqrt(err_sq / static_cast<double>(n));
    if (out_err) *out_err = err;

    const bool accepted = (err <= 1.0);

    double factor;
    if (err < 1e-12) {
        factor = cfg.max_factor;
    } else {
        // Order p = 5 -> exponent 1/(p) = 1/5 (using simple I-controller).
        factor = cfg.safety * std::pow(1.0 / err, 1.0 / 5.0);
        factor = std::clamp(factor, cfg.min_factor, cfg.max_factor);
    }

    if (accepted) {
        t += dt;
        y = std::move(y_new);
    }
    dt = std::clamp(dt * factor, cfg.dt_min, cfg.dt_max);
    return accepted;
}

// ============================ Velocity Verlet ==============================
// Symplectic 2nd-order method for separable H = T(p) + V(q) with T = 0.5|p|^2.
// (Mass-normalised; the user's force function returns a(q) = -dV/dq.)
inline void velocity_verlet_step(const ForceFunction& a_func, double t,
                                 State& q, State& p, double dt) {
    const std::size_t n = q.size();
    State a(n);

    a_func(t, q, a);
    for (std::size_t i = 0; i < n; ++i) p[i] += 0.5 * dt * a[i];
    for (std::size_t i = 0; i < n; ++i) q[i] += dt * p[i];
    a_func(t + dt, q, a);
    for (std::size_t i = 0; i < n; ++i) p[i] += 0.5 * dt * a[i];
}

// ============================ Yoshida 4th-order ============================
// Yoshida (1990) "Construction of higher order symplectic integrators".
// Three velocity-Verlet sub-steps with weights (w1, w0, w1).
inline void yoshida4_step(const ForceFunction& a_func, double t,
                          State& q, State& p, double dt) {
    static const double cbrt2 = std::cbrt(2.0);
    static const double w1    = 1.0 / (2.0 - cbrt2);
    static const double w0    = -cbrt2 * w1;

    velocity_verlet_step(a_func, t,                      q, p, w1 * dt);
    velocity_verlet_step(a_func, t + w1 * dt,            q, p, w0 * dt);
    velocity_verlet_step(a_func, t + (w1 + w0) * dt,     q, p, w1 * dt);
}

// ============================ Trajectory record ============================
struct Trajectory {
    std::vector<double> times;
    std::vector<State>  states;
    std::size_t size() const { return times.size(); }
    void clear() { times.clear(); states.clear(); }
};

// ----- driver: fixed-step RK4 ----------------------------------------------
inline Trajectory integrate_rk4(const RHSFunction& f, State y0,
                                double t0, double tf, double dt,
                                std::size_t sample_every = 1) {
    Trajectory traj;
    State y = std::move(y0);
    double t = t0;

    traj.times.push_back(t);
    traj.states.push_back(y);

    std::size_t step = 0;
    while (t < tf) {
        const double h = std::min(dt, tf - t);
        rk4_step(f, t, y, h);
        t += h;
        ++step;
        if (step % sample_every == 0) {
            traj.times.push_back(t);
            traj.states.push_back(y);
        }
    }
    return traj;
}

// ----- driver: adaptive RK45, optionally resampled to a uniform grid -------
inline Trajectory integrate_dopri5(const RHSFunction& f, State y0,
                                   double t0, double tf,
                                   DOPRI5Config cfg = {},
                                   double dt0 = 1e-3,
                                   double sample_dt = 0.0) {
    Trajectory traj;
    State y = std::move(y0);
    double t   = t0;
    double dt  = dt0;
    double next_sample = (sample_dt > 0) ? t0 + sample_dt : 0.0;

    traj.times.push_back(t);
    traj.states.push_back(y);

    while (t < tf) {
        if (t + dt > tf) dt = tf - t;
        const double t_old = t;
        const State  y_old = y;
        const bool ok = dopri5_step(f, t, y, dt, cfg);
        if (!ok) continue;

        if (sample_dt > 0.0) {
            // Linear interpolation onto the requested uniform sample grid.
            while (next_sample <= t && next_sample <= tf) {
                const double a = (next_sample - t_old) / (t - t_old);
                State ys(y.size());
                for (std::size_t i = 0; i < y.size(); ++i)
                    ys[i] = y_old[i] + a * (y[i] - y_old[i]);
                traj.times.push_back(next_sample);
                traj.states.push_back(std::move(ys));
                next_sample += sample_dt;
            }
        } else {
            traj.times.push_back(t);
            traj.states.push_back(y);
        }
    }
    return traj;
}

// ----- driver: symplectic integrator on a separable system ----------------
enum class SymplecticMethod { Verlet, Yoshida4 };

inline Trajectory integrate_symplectic(const ForceFunction& a_func,
                                       const State& q0, const State& p0,
                                       double t0, double tf, double dt,
                                       SymplecticMethod method,
                                       std::size_t sample_every = 1) {
    Trajectory traj;
    State q = q0, p = p0;
    double t = t0;

    auto pack = [&](State& full) {
        full.resize(q.size() + p.size());
        for (std::size_t i = 0; i < q.size(); ++i) full[i]            = q[i];
        for (std::size_t i = 0; i < p.size(); ++i) full[q.size() + i] = p[i];
    };

    State full;
    pack(full);
    traj.times.push_back(t);
    traj.states.push_back(full);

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
            traj.times.push_back(t);
            traj.states.push_back(full);
        }
    }
    return traj;
}

}  // namespace chaos
