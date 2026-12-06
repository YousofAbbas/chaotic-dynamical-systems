// main.cpp - command-line driver for the chaotic dynamics engine.
//
//   ./chaos lorenz       integrate Lorenz '63 with adaptive RK45
//   ./chaos rossler      integrate Rossler with adaptive RK45
//   ./chaos pendulum     integrate the planar double pendulum with RK45
//   ./chaos lyapunov     largest Lyapunov exponent for Lorenz
//   ./chaos poincare     Poincare sections for Lorenz (z=27) and Henon-Heiles
//   ./chaos benchmark    energy drift: RK4 vs Verlet vs Yoshida4
//   ./chaos stability    RK4 timestep refinement on Lorenz
//   ./chaos all          everything
//
// Output goes to ./output/*.csv ; render with `python visualize.py`.

#include "chaos.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// ----- small helpers -------------------------------------------------------

static void write_traj_csv(const std::string& path,
                           const chaos::Trajectory& tr,
                           const std::vector<std::string>& cols,
                           const chaos::EnergyFunction& E = nullptr) {
    std::ofstream f(path);
    f << "t";
    for (const auto& c : cols) f << "," << c;
    if (E) f << ",energy";
    f << "\n";
    f << std::scientific << std::setprecision(10);
    for (std::size_t k = 0; k < tr.times.size(); ++k) {
        f << tr.times[k];
        for (double v : tr.states[k]) f << "," << v;
        if (E) f << "," << E(tr.states[k]);
        f << "\n";
    }
}

template <class F>
static double timed(const std::string& label, F&& body) {
    auto t0 = std::chrono::steady_clock::now();
    body();
    auto t1 = std::chrono::steady_clock::now();
    double s = std::chrono::duration<double>(t1 - t0).count();
    std::printf("    [%-22s] %.3f s\n", label.c_str(), s);
    return s;
}

// ----- modes ---------------------------------------------------------------

static void run_lorenz(double tf = 125.0, double sample_dt = 0.005) {
    std::printf("[lorenz]   tf=%.1f, sample_dt=%.4f\n", tf, sample_dt);
    auto sys = chaos::make_lorenz();
    chaos::Trajectory tr;
    timed("integrate (RK45)", [&]{
        tr = chaos::integrate_dopri5(sys.rhs, sys.initial_condition,
                                     0.0, tf, {}, 1e-3, sample_dt);
    });
    std::printf("    samples: %zu\n", tr.size());
    write_traj_csv("output/lorenz.csv", tr, {"x","y","z"});
}

static void run_rossler(double tf = 450.0, double sample_dt = 0.05) {
    std::printf("[rossler]  tf=%.1f, sample_dt=%.4f\n", tf, sample_dt);
    auto sys = chaos::make_rossler();
    chaos::Trajectory tr;
    timed("integrate (RK45)", [&]{
        tr = chaos::integrate_dopri5(sys.rhs, sys.initial_condition,
                                     0.0, tf, {}, 1e-3, sample_dt);
    });
    std::printf("    samples: %zu\n", tr.size());
    write_traj_csv("output/rossler.csv", tr, {"x","y","z"});
}

static void run_double_pendulum(double tf = 30.0, double sample_dt = 0.005) {
    std::printf("[pendulum] tf=%.1f, sample_dt=%.4f\n", tf, sample_dt);
    auto sys = chaos::make_double_pendulum();
    chaos::Trajectory tr;
    chaos::DOPRI5Config cfg;
    cfg.rtol = 1e-10;          // double pendulum is stiff and chaotic
    cfg.atol = 1e-12;
    timed("integrate (RK45)", [&]{
        tr = chaos::integrate_dopri5(sys.rhs, sys.initial_condition,
                                     0.0, tf, cfg, 1e-4, sample_dt);
    });
    std::printf("    samples: %zu\n", tr.size());
    write_traj_csv("output/pendulum.csv", tr,
                   {"theta1","theta2","omega1","omega2"}, sys.energy);
}

static void run_lyapunov() {
    std::printf("[lyapunov] Lorenz, Benettin two-trajectory method\n");
    auto sys = chaos::make_lorenz();
    chaos::LyapunovResult r;
    timed("Benettin (RK4)", [&]{
        r = chaos::largest_lyapunov(sys.rhs, sys.initial_condition,
                                    0.0, /*tf=*/2000.0,
                                    /*dt=*/0.005,
                                    /*renorm_interval=*/1.0,
                                    /*d0=*/1e-9,
                                    /*t_skip=*/100.0);
    });
    std::printf("    final estimate: lambda_1 ~ %.4f  (literature: ~0.9056)\n",
                r.estimate);

    std::ofstream f("output/lyapunov.csv");
    f << "t,running_lambda1\n" << std::scientific << std::setprecision(10);
    for (std::size_t i = 0; i < r.times.size(); ++i)
        f << r.times[i] << "," << r.running_estimates[i] << "\n";
}

static void run_poincare() {
    // ----- Lorenz: z = 27 plane, positive crossings (xy-plane projection) --
    {
        std::printf("[poincare] Lorenz z=27\n");
        auto sys = chaos::make_lorenz();
        chaos::PoincareSection sec;
        timed("compute (RK4)", [&]{
            sec = chaos::compute_poincare(
                sys.rhs, sys.initial_condition,
                0.0, /*tf=*/2000.0, /*dt=*/0.005,
                [](const chaos::State& y){ return y[2] - 27.0; },
                chaos::CrossingDirection::Positive,
                /*t_skip=*/100.0);
        });
        std::printf("    crossings: %zu\n", sec.crossings.size());

        std::ofstream f("output/poincare_lorenz.csv");
        f << "t,x,y,z\n" << std::scientific << std::setprecision(10);
        for (std::size_t k = 0; k < sec.times.size(); ++k) {
            const auto& s = sec.crossings[k];
            f << sec.times[k] << "," << s[0] << "," << s[1] << "," << s[2] << "\n";
        }
    }

    // ----- Henon-Heiles: x = 0 plane, positive py crossings ----------------
    {
        std::printf("[poincare] Henon-Heiles x=0 (px>0)\n");
        std::ofstream f("output/poincare_hh.csv");
        f << "energy,y,py\n" << std::scientific << std::setprecision(10);
        // Sweep multiple energies/initial conditions to expose the
        // mixed regular/chaotic structure of the section.
        const std::vector<double> energies = {1.0/12.0, 1.0/8.0, 1.0/6.0};
        for (double E : energies) {
            for (double y0 : {-0.3, -0.15, 0.0, 0.15, 0.3}) {
                // pick px so total energy matches; py = 0 on the section.
                const double V = 0.5*y0*y0 - y0*y0*y0/3.0;
                const double K = E - V;
                if (K <= 0.0) continue;
                const double px = std::sqrt(2.0 * K);
                chaos::State ic = {0.0, y0, px, 0.0};
                auto sys = chaos::make_henon_heiles(ic);
                auto sec = chaos::compute_poincare(
                    sys.rhs, sys.initial_condition,
                    0.0, /*tf=*/2000.0, /*dt=*/0.005,
                    [](const chaos::State& z){ return z[0]; },  // x = 0
                    chaos::CrossingDirection::Positive,
                    /*t_skip=*/50.0);
                for (const auto& s : sec.crossings)
                    f << E << "," << s[1] << "," << s[3] << "\n";
            }
        }
    }
}

static void run_benchmark() {
    std::printf("[benchmark] Energy drift on simple pendulum, dt=0.05, tf=4000\n");
    auto sp = chaos::make_simple_pendulum();
    const double tf = 4000.0;
    const double dt = 0.05;

    chaos::EnergyTrace tr_rk4, tr_verlet, tr_y4;
    timed("RK4",      [&]{ tr_rk4    = chaos::rk4_energy_trace(
        sp.rhs, sp.energy, sp.initial_condition, tf, dt, 20); });
    timed("Verlet",   [&]{ tr_verlet = chaos::symplectic_energy_trace(
        sp.force, sp.energy,
        {sp.initial_condition[0]}, {sp.initial_condition[1]},
        tf, dt, chaos::SymplecticMethod::Verlet, 20); });
    timed("Yoshida4", [&]{ tr_y4     = chaos::symplectic_energy_trace(
        sp.force, sp.energy,
        {sp.initial_condition[0]}, {sp.initial_condition[1]},
        tf, dt, chaos::SymplecticMethod::Yoshida4, 20); });

    auto write = [](const std::string& path, const chaos::EnergyTrace& tr) {
        std::ofstream f(path);
        f << "t,energy,rel_drift\n" << std::scientific << std::setprecision(10);
        for (std::size_t i = 0; i < tr.times.size(); ++i)
            f << tr.times[i] << "," << tr.energies[i] << ","
              << tr.rel_drift[i] << "\n";
    };
    write("output/energy_rk4.csv",      tr_rk4);
    write("output/energy_verlet.csv",   tr_verlet);
    write("output/energy_yoshida4.csv", tr_y4);

    auto max_abs = [](const std::vector<double>& v){
        double m = 0; for (double x : v) m = std::max(m, std::abs(x)); return m;
    };
    auto last = [](const std::vector<double>& v){ return v.empty() ? 0.0 : v.back(); };
    std::printf("    peak |dE/E0|:   RK4=%.2e   Verlet=%.2e   Yoshida4=%.2e\n",
                max_abs(tr_rk4.rel_drift),
                max_abs(tr_verlet.rel_drift),
                max_abs(tr_y4.rel_drift));
    std::printf("    final |dE/E0|:  RK4=%.2e   Verlet=%.2e   Yoshida4=%.2e\n",
                std::abs(last(tr_rk4.rel_drift)),
                std::abs(last(tr_verlet.rel_drift)),
                std::abs(last(tr_y4.rel_drift)));
}

static void run_stability() {
    std::printf("[stability] RK4 timestep refinement on Lorenz, tf=10\n");
    auto sys = chaos::make_lorenz();
    std::vector<double> dts = {0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 5e-4};
    auto pts = chaos::rk4_stability_sweep(sys.rhs, sys.initial_condition,
                                          /*tf=*/10.0, dts);

    std::ofstream f("output/stability.csv");
    f << "dt,error\n" << std::scientific << std::setprecision(10);
    std::printf("    %-10s  %-12s  observed order\n", "dt", "||err||");
    double prev_err = -1.0, prev_dt = -1.0;
    for (auto& p : pts) {
        f << p.dt << "," << p.final_error << "\n";
        if (prev_err > 0)
            std::printf("    %.4e  %.4e  ~ %.2f\n",
                        p.dt, p.final_error,
                        std::log(prev_err / p.final_error)
                        / std::log(prev_dt / p.dt));
        else
            std::printf("    %.4e  %.4e\n", p.dt, p.final_error);
        prev_err = p.final_error;
        prev_dt  = p.dt;
    }
}

// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    fs::create_directories("output");
    const std::string mode = (argc >= 2) ? argv[1] : "all";

    std::printf("=== Chaotic Dynamics Engine ===\n");

    auto wants = [&](const std::string& m){ return mode == m || mode == "all"; };

    if (wants("lorenz"))    run_lorenz();
    if (wants("rossler"))   run_rossler();
    if (wants("pendulum"))  run_double_pendulum();
    if (wants("lyapunov"))  run_lyapunov();
    if (wants("poincare"))  run_poincare();
    if (wants("benchmark")) run_benchmark();
    if (wants("stability")) run_stability();

    std::printf("\nDone. CSVs written to ./output/\n");
    std::printf("Run 'python visualize.py' to render figures.\n");
    return 0;
}
