// chaos/poincare.hpp
// Generic Poincare section: record the state every time a user-supplied
// scalar function g(y) crosses zero in a chosen direction. Linear
// interpolation between the bracketing samples gives a sub-step crossing.
#pragma once

#include "integrators.hpp"
#include "types.hpp"

#include <functional>

namespace chaos {

enum class CrossingDirection { Positive, Negative, Both };

struct PoincareSection {
    std::vector<State>  crossings;   // state at the moment of crossing
    std::vector<double> times;
};

inline PoincareSection compute_poincare(
        const RHSFunction& f, State y0,
        double t0, double tf, double dt,
        std::function<double(const State&)> g,
        CrossingDirection dir = CrossingDirection::Positive,
        double t_skip = 0.0) {
    PoincareSection sec;
    State y = std::move(y0);
    double t = t0;
    double g_prev = g(y);

    while (t < tf) {
        const double h = std::min(dt, tf - t);
        const State y_old = y;
        rk4_step(f, t, y, h);
        t += h;

        const double g_curr = g(y);

        if (t < t_skip) { g_prev = g_curr; continue; }

        const bool pos = (g_prev <  0.0 && g_curr >= 0.0);
        const bool neg = (g_prev >  0.0 && g_curr <= 0.0);
        bool crossed = false;
        switch (dir) {
            case CrossingDirection::Positive: crossed = pos;        break;
            case CrossingDirection::Negative: crossed = neg;        break;
            case CrossingDirection::Both:     crossed = pos || neg; break;
        }

        if (crossed && (g_curr - g_prev) != 0.0) {
            const double a = g_prev / (g_prev - g_curr);   // in [0,1]
            State y_cross(y.size());
            for (std::size_t i = 0; i < y.size(); ++i)
                y_cross[i] = y_old[i] + a * (y[i] - y_old[i]);
            sec.crossings.push_back(std::move(y_cross));
            sec.times.push_back((t - h) + a * h);
        }
        g_prev = g_curr;
    }
    return sec;
}

}  // namespace chaos
