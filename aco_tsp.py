import numpy as np
from typing import Optional, Iterable, List, Dict, Tuple
import matplotlib.pyplot as plt

def read_tsp(file_path: str) -> np.ndarray:
    """
    Read TSPLIB-format TSP file and return coordinates.

    Parameters:
        file_path (str): Path to .tsp file.

    Returns:
        np.ndarray: Array of shape (n, 2) storing (x, y) coordinates.
    """
    cities = []  # store (x, y) pairs

    with open(file_path, 'r') as f:
        start = False  # flag indicating coordinate section
        for line in f:
            line = line.strip()

            # detect the beginning of coordinate section
            if line == 'NODE_COORD_SECTION':
                start = True
                continue

            # stop when reaching EOF marker
            if line == 'EOF':
                break

            # read coordinates only after the marker
            if start:
                parts = line.split()
                # expecting: index x y
                if len(parts) >= 3:
                    x = float(parts[1])
                    y = float(parts[2])
                    cities.append((x, y))

    return np.array(cities, dtype=np.float64)


def compute_distance_matrix(cities: np.ndarray, rounded: bool = False) -> np.ndarray:
    """
    Compute the Euclidean distance matrix between all cities.

    Parameters:
        cities (np.ndarray): Array of shape (n, 2), storing (x, y) coordinates.

    Returns:
        np.ndarray: Distance matrix of shape (n, n), where entry (i, j)
                    is the Euclidean distance between city i and city j.
    """
    n = cities.shape[0]
    dist_matrix = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        # Compute differences between city i and all other cities
        diff = cities - cities[i]      # shape: (n, 2)

        # Euclidean distance for all cities relative to city i
        dist = np.sqrt(np.sum(diff**2, axis=1))  # shape: (n,)

        # Fill row i of the distance matrix
        dist_matrix[i] = dist

    if rounded:
        # TSPLIB EUC_2D convention: round distances to the nearest integer
        dist_matrix = np.floor(dist_matrix + 0.5)

    return dist_matrix


def compute_visibility(dist_matrix: np.ndarray) -> np.ndarray:
    """
    Compute the visibility matrix used in ACO (η = 1 / distance).

    Parameters:
        dist_matrix (np.ndarray): Distance matrix of shape (n, n).

    Returns:
        np.ndarray: Visibility matrix of shape (n, n), where:
                    eta[i, j] = 1 / dist(i, j) for i != j,
                    eta[i, i] = 0 (no visibility for self-loop).
    """
    # Add a large constant to the diagonal to avoid division by zero
    eta = 1 / (dist_matrix + np.eye(dist_matrix.shape[0]) * 1e9)

    # Restore diagonal to zero
    np.fill_diagonal(eta, 0.0)

    return eta


def init_pheromone(n: int, tau0: float = 0.0) -> np.ndarray:
    """
    Initialize the pheromone matrix for ACO.

    Parameters:
        n (int): Number of cities.
        tau0 (float): Initial pheromone value for each edge (off-diagonal).

    Returns:
        np.ndarray: An (n, n) pheromone matrix with zeros on the diagonal.
    """
    # Create an n x n matrix filled with tau0
    tau = np.full((n, n), tau0, dtype=np.float64)

    # Set diagonal to zero (no pheromone from a node to itself)
    np.fill_diagonal(tau, 0.0)

    return tau


def select_next_city(current: int,
                     unvisited: Iterable[int],
                     tau: np.ndarray,
                     eta: np.ndarray,
                     alpha: float = 1.0,
                     beta: float = 1.0,
                     eps: float = 1e-12) -> int:
    """
    Select the next city for an ant using ACO transition rule.

    Parameters:
        current (int): index of the current city.
        unvisited (Iterable[int]): indices of cities not yet visited (e.g., list or set).
        tau (np.ndarray): pheromone matrix of shape (n, n).
        eta (np.ndarray): visibility matrix of shape (n, n) (eta = 1 / distance).
        alpha (float): pheromone influence exponent (default 1.0).
        beta (float): heuristic influence exponent (default 2.0).
        eps (float): small value to avoid division by zero or all-zero scores.

    Returns:
        int: the selected next city index (an int from unvisited).
    """
    # Convert unvisited to a numpy array of indices
    allowed = np.array(list(unvisited), dtype=int)

    # If only one candidate, return it immediately
    if allowed.size == 1:
        return int(allowed[0])

    # Extract pheromone and visibility values for edges (current -> allowed)
    tau_vals = tau[current, allowed]    # shape: (k,)
    eta_vals = eta[current, allowed]    # shape: (k,)

    # Compute the attractiveness: tau^alpha * eta^beta
    # Add a small eps inside powers to keep numerical stability if needed
    scores = (tau_vals ** alpha) * (eta_vals ** beta)

    # If all scores are (near) zero (possible if eta or tau contain zeros),
    # fall back to uniform probabilities to avoid NaNs.
    total = scores.sum()
    if total <= eps or not np.isfinite(total):
        probs = np.ones_like(scores, dtype=np.float64) / scores.size
    else:
        probs = scores / total

    # Sample next city according to the probability distribution
    # np.random.choice accepts the array of allowed indices and a probability vector
    next_city = np.random.choice(allowed, p=probs)

    return int(next_city)


def construct_solution(n: int,
                       tau: np.ndarray,
                       eta: np.ndarray,
                       alpha: float = 1.0,
                       beta: float = 1.0,
                       start: Optional[int] = None) -> np.ndarray:
    """
    Construct a tour (path) for one ant using the ACO transition rule.

    Parameters:
        n (int): Number of cities (nodes).
        tau (np.ndarray): Pheromone matrix of shape (n, n).
        eta (np.ndarray): Visibility matrix of shape (n, n).
        alpha (float): Pheromone exponent.
        beta (float): Heuristic (visibility) exponent.
        start (Optional[int]): Starting city index. If None, choose randomly.

    Returns:
        np.ndarray: 1D array of length n containing the visit order (0...n-1).
                    The tour does NOT repeat the start at the end (i.e., no return appended).
    """
    # choose start city
    if start is None:
        current = int(np.random.randint(0, n))
    else:
        current = int(start)

    # initialize unvisited set (exclude start)
    unvisited = set(range(n))
    unvisited.remove(current)

    tour = [current]

    # build the tour step by step
    while unvisited:
        # select next city using the transition rule
        next_city = select_next_city(current=current,
                                     unvisited=unvisited,
                                     tau=tau,
                                     eta=eta,
                                     alpha=alpha,
                                     beta=beta)
        # append and mark visited
        tour.append(next_city)
        unvisited.remove(next_city)
        current = next_city

    return np.array(tour, dtype=int)


def tour_length(tour: Iterable[int], dist_matrix: np.ndarray) -> float:
    """
    Compute the total length of a tour (including return to start).

    Parameters:
        tour (Iterable[int]): Sequence of city indices representing the tour order.
                              Length should be n (each city visited once).
        dist_matrix (np.ndarray): Distance matrix of shape (n, n).

    Returns:
        float: Total tour length including the edge from last city back to first city.
    """
    tour = np.array(list(tour), dtype=int)
    if tour.size == 0:
        return 0.0

    # distances between consecutive cities
    consecutive_idxs_from = tour
    consecutive_idxs_to = np.roll(tour, -1)  # shifted: next city, last -> first

    # gather distances and sum
    dists = dist_matrix[consecutive_idxs_from, consecutive_idxs_to]
    total = float(np.sum(dists))
    return total


def two_opt(tour: np.ndarray, dist_matrix: np.ndarray) -> np.ndarray:
    """
    Improve a tour with 2-opt local search (first-improvement, repeated passes
    until no improving move remains). Treats the tour as a closed cycle.

    Parameters:
        tour (np.ndarray): 1D array of city indices (no repeated start).
        dist_matrix (np.ndarray): (n, n) distance matrix.

    Returns:
        np.ndarray: a 2-opt locally-optimal tour over the same set of cities.
    """
    t = np.array(tour, dtype=int).copy()
    n = t.size
    if n < 4:
        return t
    D = dist_matrix
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            a = t[i - 1]
            for j in range(i + 1, n):
                b = t[i]
                c = t[j]
                e = t[(j + 1) % n]
                if a == e:                 # full-tour reversal -> no real change
                    continue
                # remove edges (a,b) and (c,e); add edges (a,c) and (b,e)
                delta = (D[a, c] + D[b, e]) - (D[a, b] + D[c, e])
                if delta < -1e-9:
                    t[i:j + 1] = t[i:j + 1][::-1]
                    improved = True
    return t


def evaporate_pheromone(tau: np.ndarray, rho: float) -> None:
    """
    Perform pheromone evaporation.

    Parameters:
        tau (np.ndarray): Pheromone matrix of shape (n, n).
        rho (float): Evaporation rate, usually in (0, 1).

    Effect:
        Update tau in-place by: tau = (1 - rho) * tau
    """
    tau *= (1 - rho)


def deposit_pheromone(tau: np.ndarray,
                      tour: np.ndarray,
                      Q: float,
                      dist_matrix: np.ndarray,

                      ) -> None:
    """
    Deposit pheromone on all edges in the given tour.

    Parameters:
        tau (np.ndarray): Pheromone matrix of shape (n, n).
        tour (np.ndarray): 1D tour array of length n (no repeated start at end).
        Q (float): Pheromone constant.
        dist_matrix (np.ndarray): Distance matrix of shape (n, n).

    Effect:
        Add pheromone Q / L to each edge in the tour, where
        L is the total tour length including the last->first edge.
        Updates both tau[i][j] and tau[j][i] for symmetry.
    """
    # compute tour length including return to start
    L = tour_length(tour, dist_matrix)
    delta = Q / L # float

    # get all edge pairs including last->first
    from_nodes = tour
    to_nodes = np.roll(tour, -1)

    # update pheromone symmetrically
    tau[from_nodes, to_nodes] += delta
    tau[to_nodes, from_nodes] += delta


def run_aco(cities,
            n_ants: Optional[int] = None,
            max_iter: int = 100,
            alpha: float = 1.0,
            beta: float = 1.0,
            rho: float = 0.1,
            Q: float = 1.0,
            tau0: Optional[float] = None,
            aco_variant: str = 'basic',
            use_two_opt: bool = False,
            rounded: bool = False,
            seed: Optional[int] = None,
            ) -> Tuple[np.ndarray, float, Dict[str, List[float]]]:
    """
    Run Ant Colony Optimization to solve a TSP instance.

    Parameters:
        cities (np.ndarray): (n,2) city coordinates.
        n_ants (Optional[int]): Number of ants. If None, default to n (number of cities).
        max_iter (int): Number of iterations (generations).
        alpha (float): Pheromone exponent.
        beta (float): Heuristic exponent.
        rho (float): Evaporation rate (0 < rho < 1).
        Q (float): Pheromone deposit constant.
        tau0 (Optional[float]): initial pheromone value; if None will be set to 1.0.
        aco_variant (str): 'basic', 'global', 'local', 'global elitist', 'local elitist', 'global mmas', or 'local mmas'
        seed (Optional[int]): random seed for reproducibility.

    Returns:
        best_tour (np.ndarray): 1D array of length n representing the best visit order (no repeated start).
        best_length (float): length of the best_tour including return to start.
        history (dict): dictionary containing lists: 'best_lengths' (per iteration), 'avg_lengths' (per iteration).
    """
    dist_matrix = compute_distance_matrix(cities, rounded=rounded)
    eta = compute_visibility(dist_matrix)

    if seed is not None:
        np.random.seed(seed)

    n = dist_matrix.shape[0]
    if n_ants is None:
        n_ants = n

    # initialize pheromone
    if tau0 is None:
        tau0 = 1.0
    tau = init_pheromone(n,tau0)

    best_tour: Optional[np.ndarray] = None
    best_length = float('inf')
    elitist_weight: int = 0

    history: Dict[str, List[float]] = {'best_lengths': [], 'avg_lengths': []}

    for it in range(1, max_iter + 1):
        # store solutions and lengths for this iteration
        tours: List[np.ndarray] = []
        lengths: List[float] = []
        iter_elitist_weight: int = 0

        # each ant constructs a solution
        for k in range(n_ants):
            # optional: choose different start for each ant (random)
            start_node = None  # None => construct_solution will pick random start
            tour = construct_solution(n=n,
                                      tau=tau,
                                      eta=eta,
                                      alpha=alpha,
                                      beta=beta,
                                      start=start_node)

            L = tour_length(tour, dist_matrix)
            if use_two_opt:                      # hybrid: refine each ant's tour with 2-opt
                tour = two_opt(tour, dist_matrix)
                L = tour_length(tour, dist_matrix)
            tours.append(tour)
            lengths.append(L)

            # update global best if improved
            if L < best_length:
                best_length = L
                best_tour = tour.copy()
                elitist_weight = 1
                print(f"[iter {it}] New best length found by ant {k}: {best_length:.6f}")

            if L == best_length:
                elitist_weight += 1

        # record iteration stats
        avg_len = float(np.mean(lengths))
        history['avg_lengths'].append(avg_len)
        history['best_lengths'].append(best_length)

        iter_best_idx = int(np.argmin(lengths))
        iter_best_tour = tours[iter_best_idx]
        iter_best_length = lengths[iter_best_idx]
        iter_elitist_weight = np.sum(lengths == iter_best_length)

        # pheromone evaporation
        evaporate_pheromone(tau, rho)

        # pheromone deposition according to strategy
        if aco_variant == 'basic':
            # every ant deposits
            for tour, L in zip(tours, lengths):
                # guard against degenerate L=0
                if L > 0:
                    deposit_pheromone(tau, tour, Q, dist_matrix)
        elif aco_variant == 'global':
            # only the global best solution deposits
            if best_length > 0:
                deposit_pheromone(tau, best_tour, Q, dist_matrix)
        elif aco_variant == 'local':
            # only the best solution in this iteration deposits
            if iter_best_length > 0:
                deposit_pheromone(tau, iter_best_tour, Q, dist_matrix)
        elif aco_variant == 'global elitist':
            # best overall deposits extra weight in addition to ants
            for tour, L in zip(tours, lengths):
                if L > 0:
                    deposit_pheromone(tau, tour, Q, dist_matrix)
            # extra deposit on global best
            if best_tour is not None and best_length > 0:
                delta = (Q * elitist_weight) / best_length
                from_nodes = best_tour
                to_nodes = np.roll(best_tour, -1)
                # update pheromone symmetrically
                tau[from_nodes, to_nodes] += delta
                tau[to_nodes, from_nodes] += delta
        elif aco_variant == 'local elitist':
            # best overall deposits extra weight in addition to ants
            for tour, L in zip(tours, lengths):
                if L > 0:
                    deposit_pheromone(tau, tour, Q, dist_matrix)
            # extra deposit on local best
            if iter_best_tour is not None and iter_best_length > 0:
                delta = (Q * iter_elitist_weight) / iter_best_length
                from_nodes = iter_best_tour
                to_nodes = np.roll(iter_best_tour, -1)
                # update pheromone symmetrically
                tau[from_nodes, to_nodes] += delta
                tau[to_nodes, from_nodes] += delta
        elif aco_variant == 'global mmas':
            # only global-best deposits
            deposit_pheromone(tau, best_tour, Q, dist_matrix)
            # compute bounds
            tau_max = Q / ((1.0 - rho) * best_length)
            tau_min = tau_max / (2 * n)
            # enforce bounds
            np.clip(tau, tau_min, tau_max, out=tau)
        elif aco_variant == 'local mmas':
            # only local-best deposits
            deposit_pheromone(tau, iter_best_tour, Q, dist_matrix)
            # compute bounds
            tau_max = Q / ((1.0 - rho) * iter_best_length)
            tau_min = tau_max / (2 * n)
            # enforce bounds
            np.clip(tau, tau_min, tau_max, out=tau)
        elif aco_variant == 'global max-min elitist':
            # global elitist
            # best overall deposits extra weight in addition to ants
            for tour, L in zip(tours, lengths):
                if L > 0:
                    deposit_pheromone(tau, tour, Q, dist_matrix)
            # extra deposit on global best
            if best_tour is not None and best_length > 0:
                delta = (Q * elitist_weight) / best_length
                from_nodes = best_tour
                to_nodes = np.roll(best_tour, -1)
                # update pheromone symmetrically
                tau[from_nodes, to_nodes] += delta
                tau[to_nodes, from_nodes] += delta
            # pheromone clamping
            # compute bounds
            tau_max = Q / ((1.0 - rho) * best_length)
            tau_min = tau_max / (2 * n)
            # enforce bounds
            np.clip(tau, tau_min, tau_max, out=tau)
        elif aco_variant == 'local max-min elitist':
            # local elitist
            # best overall deposits extra weight in addition to ants
            for tour, L in zip(tours, lengths):
                if L > 0:
                    deposit_pheromone(tau, tour, Q, dist_matrix)
            # extra deposit on local best
            if iter_best_tour is not None and iter_best_length > 0:
                delta = (Q * iter_elitist_weight) / iter_best_length
                from_nodes = iter_best_tour
                to_nodes = np.roll(iter_best_tour, -1)
                # update pheromone symmetrically
                tau[from_nodes, to_nodes] += delta
                tau[to_nodes, from_nodes] += delta
            # pheromone clamping
            # compute bounds
            tau_max = Q / ((1.0 - rho) * iter_best_length)
            tau_min = tau_max / (2 * n)
            # enforce bounds
            np.clip(tau, tau_min, tau_max, out=tau)
        else:
            raise ValueError(f"Unknown aco_variant: {aco_variant}")

        print(f"Iteration {it:3d}: best={best_length:.6f}, avg={avg_len:.6f}")

    # final check: ensure best_tour is not None
    if best_tour is None:
        # fallback: return first ant's tour if nothing found
        best_tour = tours[0] if tours else np.array([], dtype=int)
        best_length = tour_length(best_tour, dist_matrix) if best_tour.size > 0 else 0.0

    return best_tour, best_length, history


if __name__ == '__main__':
    file_path = "berlin52.tsp"
    cities = read_tsp(file_path)

    best_tour, best_length, hist = run_aco(cities,
                                           n_ants=20,
                                           max_iter=60,
                                           alpha=1.0,
                                           beta=3.0,
                                           rho=0.1,
                                           Q=1.0,
                                           tau0=0.0,
                                           aco_variant='global elitist',
                                           use_two_opt=True,
                                           rounded=True,
                                           seed=8)

    # --- Plot 1: convergence curve (best length vs iteration) ---
    plt.figure()
    iters = np.arange(1, len(hist['best_lengths']) + 1)
    plt.plot(iters, hist['best_lengths'])
    plt.xlabel('Iteration')
    plt.ylabel('Best tour length (so far)')
    plt.title('ACO convergence: best length per iteration')
    plt.grid(True)
    plt.show()

    # --- Plot 2: final best tour on 2D coordinates ---
    plt.figure()
    tour = best_tour
    if tour.size == 0:
        plt.text(0.5, 0.5, 'No tour found', ha='center')
    else:
        closed = np.append(tour, tour[0])
        xs = cities[closed, 0]
        ys = cities[closed, 1]
        plt.plot(xs, ys, marker='o')  # line connecting tour order, markers at cities
        for idx, (x, y) in zip(closed, cities[closed]):
            plt.text(x, y, str(idx), fontsize=6)
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title(f'Best tour (length={best_length:.2f})')
        plt.axis('equal')
    plt.show()

    print("Best length:", best_length)
    print("Best tour:", best_tour)