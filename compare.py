"""
Compare several ACO variants on the berlin52 TSP instance, and show that adding
a 2-opt local search drives the tour to the known optimum (7542).

Outputs: docs/convergence.png, docs/best_tour.png
"""
import os
import io
import contextlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aco_tsp import read_tsp, run_aco

HERE = os.path.dirname(os.path.abspath(__file__))
OPT = 7542.0  # known optimal tour length for berlin52


def quiet_run(**kwargs):
    # run_aco prints per-iteration progress; silence it for a clean comparison
    with contextlib.redirect_stdout(io.StringIO()):
        return run_aco(**kwargs)


def main():
    cities = read_tsp(os.path.join(HERE, "berlin52.tsp"))
    common = dict(n_ants=20, alpha=1.0, beta=3.0, rho=0.1, Q=1.0, tau0=0.0,
                  rounded=True, seed=8)  # rounded=True -> TSPLIB EUC_2D (optimum = 7542)

    runs = []  # (label, best_length, history, best_tour)
    for variant in ["basic", "global elitist", "local mmas"]:
        bt, bl, h = quiet_run(cities=cities, aco_variant=variant, max_iter=200, **common)
        runs.append((variant, bl, h["best_lengths"], bt))

    # hybrid: ACO + 2-opt local search
    bt, bl, h = quiet_run(cities=cities, aco_variant="global elitist",
                          use_two_opt=True, max_iter=60, **common)
    runs.append(("global elitist + 2-opt", bl, h["best_lengths"], bt))

    print(f"{'variant':26s} {'best':>8s} {'gap vs optimum':>16s}")
    print("-" * 52)
    for label, bl, _, _ in runs:
        print(f"{label:26s} {bl:8.1f} {100 * (bl - OPT) / OPT:14.2f}%")

    # --- convergence comparison ---
    plt.figure(figsize=(8, 5))
    for label, _, hist, _ in runs:
        plt.plot(range(1, len(hist) + 1), hist, label=label)
    plt.axhline(OPT, color="k", ls="--", lw=1, label=f"known optimum ({OPT:.0f})")
    plt.xlabel("Iteration")
    plt.ylabel("Best tour length so far")
    plt.title("ACO variants on berlin52 - convergence")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "docs", "convergence.png"), dpi=130)
    plt.close()

    # --- best tour found (from the 2-opt hybrid) ---
    label, bl, _, bt = runs[-1]
    plt.figure(figsize=(6, 6))
    closed = np.append(bt, bt[0])
    plt.plot(cities[closed, 0], cities[closed, 1], "-o", ms=4)
    plt.title(f"{label}: length={bl:.1f}  (optimum {OPT:.0f})")
    plt.axis("equal")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "docs", "best_tour.png"), dpi=130)
    plt.close()
    print("\nsaved docs/convergence.png and docs/best_tour.png")


if __name__ == "__main__":
    main()
