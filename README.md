# Ant Colony Optimization for the Travelling Salesperson Problem

This Python project implements Ant Colony Optimization (ACO) for the symmetric Travelling Salesperson Problem (TSP). It compares pheromone update strategies on TSPLIB’s Berlin52 benchmark and includes an optional 2-opt local search.

## Coursework experiment

For my Computational Intelligence coursework at Waseda University, I compared nine ACO configurations on the 52-city Berlin52 instance. Each configuration used 20 ants and 200 iterations per run, with ten runs per configuration. The distances were unrounded Euclidean distances. These figures are the shortest tour from each group of ten runs.

| Configuration | Best tour length |
| --- | ---: |
| Basic ACO | 7,677.6608 |
| MAX–MIN Ant System with global-best pheromone updates | 7,544.3659 |

The best MAX–MIN run found a tour **1.74% shorter** than the best basic ACO run under the same experimental budget. See Tables 1–2 of the Computational Intelligence coursework report, November–December 2025.

## Repository benchmark

The bundled `compare.py` script runs a separate comparison using seed 8, 20 ants, and integer distances under the TSPLIB `EUC_2D` convention. The hybrid applies 2-opt to each ant’s tour.

| Configuration | Iteration cap | Best tour length |
| --- | ---: | ---: |
| Basic ACO | 200 | 7,658 |
| Global elitist ACO | 200 | 7,907 |
| Local MAX–MIN Ant System | 200 | 7,817 |
| Global elitist ACO + 2-opt | 60 | **7,542** |

The hybrid matched the known Berlin52 optimum of **7,542** under the rounded-distance convention in this run. The coursework’s **7,544.3659** result uses unrounded distances.

![Convergence curves for the four benchmark configurations](docs/convergence.png)

![Best Berlin52 tour found by global elitist ACO with 2-opt](docs/best_tour.png)

## Run the benchmark

From the repository root, install NumPy and Matplotlib and run the comparison.

```sh
python -m pip install -r requirements.txt
python compare.py
```

The script prints the best length for each run and generates `docs/convergence.png` and `docs/best_tour.png`. Run `python aco_tsp.py` for the standalone hybrid example with interactive plots.

## Repository files

- [aco_tsp.py](aco_tsp.py) implements TSPLIB input, distance calculation, probabilistic tour construction, pheromone updates, and optional 2-opt.
- [compare.py](compare.py) runs the benchmark and produces the figures.
- [berlin52.tsp](berlin52.tsp) contains the 52-city benchmark coordinates.

[MIT License](LICENSE)
