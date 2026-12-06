// chaos/lyapunov.hpp
// Largest Lyapunov exponent via Benettin's two-trajectory algorithm with
// periodic renormalisation. Works for any RHS without needing a Jacobian.
//
//   1. Maintain a reference trajectory and a perturbed copy initially
//      separated by d0 << 1 in some chosen direction.
//   2. Integrate both with the same fixed-step RK4 for a renorm interval tau.
//   3. Measure the new separation d. Accumulate log(d / d0).
//   4. Rescale the perturbed point back to distance d0 along (pert - ref).
//   5. lambda_1 ~ (1 / total_time) * sum_k log(d_k / d0).
#pragma once

#include "integrators.hpp"
#include "types.hpp"

#include <cmath>

namespace chaos {

struct LyapunovResult {
    double estimate = 0.0;                      // final running average
    std::vector<double> times;                  // sample times
    std::vector<double> running_estimates;      // running lambda_1 at each sample
};

inline LyapunovResult largest_lyapunov(const RHSFunction& f, State y0,
                                       double t0, double tf,
                                       double dt,
                                       double renorm_interval,
                                       double d0 = 1e-9,
                                       double t_skip = 0.0) {
    LyapunovResult res;
    const std::size_t n = y0.size();

    State ref  = y0;
    State pert = y0;
    pert[0] += d0;          // perturb along the first coordinate

    double t                = t0;
    double sum_log_ratio    = 0.0;
    double accum_time       = 0.0;       // total time after the burn-in
    double next_renorm      = t0 + renorm_interval;

    while (t < tf) {
        const double t_target = std::min(next_renorm, tf);
        while (t < t_target) {
            const double h = std::min(dt, t_target - t);
            rk4_step(f, t,         ref,  h);
            rk4_step(f, t,         pert, h);  // both stepped at same t
            t += h;
        }

        // Distance at end of interval.
        double d2 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double diff = pert[i] - ref[i];
            d2 += diff * diff;
        }
        const double d = std::sqrt(d2);

        if (t > t_skip && d > 0.0) {
            sum_log_ratio += std::log(d / d0);
            accum_time    += renorm_interval;
        }

        // Renormalise perturbed trajectory back to distance d0.
        if (d > 0.0) {
            const double scale = d0 / d;
            for (std::size_t i = 0; i < n; ++i)
                pert[i] = ref[i] + scale * (pert[i] - ref[i]);
        }

        if (accum_time > 0.0) {
            res.times.push_back(t);
            res.running_estimates.push_back(sum_log_ratio / accum_time);
        }

        next_renorm += renorm_interval;
    }

    res.estimate = res.running_estimates.empty()
                 ? 0.0
                 : res.running_estimates.back();
    return res;
}

}  // namespace chaos
