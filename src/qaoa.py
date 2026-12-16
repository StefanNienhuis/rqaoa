import time
import pennylane as qml
import numpy as np

from scipy.optimize import minimize

from src.graphs import regular_graph, visualize_graph
from src.ising import ising_cost
from src.exact_solver import brute_force

def cost_hamiltonian(G):
    weights = []
    operators = []

    for i, j, data in G.edges(data=True):
        weights.append(data["weight"])
        operators.append(qml.Z(i) @ qml.Z(j))

    return qml.Hamiltonian(weights, operators)


def qaoa_circuit(G, gammas, betas):
    # Initial state
    for i in G.nodes():
        qml.Hadamard(wires=i)

    for gamma, beta in zip(gammas, betas):
        # Cost layer
        for i, j, data in G.edges(data=True):
            J = data["weight"]
            qml.IsingZZ(2 * gamma * J, wires=[i, j])

        # Mixer layer
        for i in G.nodes():
            qml.RX(2 * beta, wires=i)

def create_qaoa(G, depth=1):
    dev = qml.device(
        "lightning.qubit",
        wires=sorted(G.nodes())
    )

    C = cost_hamiltonian(G)

    @qml.qnode(dev, interface=None, diff_method=None)
    def expectation(theta):
        gammas = theta[:depth]
        betas = theta[depth:]

        qaoa_circuit(G, gammas, betas)

        return qml.expval(C)

    return expectation

def optimize_qaoa(expectation, depth=1, seed=None):
    rng = np.random.default_rng(seed)
    theta0 = rng.uniform(0, np.pi / 2, size=2 * depth)

    result = minimize(
        lambda theta: -expectation(theta),
        x0=theta0,
        method="COBYLA",
        options={"maxiter": 300}
    )

    return result

def sample_qaoa(G, theta, depth=1, shots=1000):
    dev = qml.device(
        "lightning.qubit",
        wires=sorted(G.nodes())
    )

    @qml.set_shots(shots)
    @qml.qnode(dev)
    def circuit():
        gammas = theta[:depth]
        betas = theta[depth:]

        qaoa_circuit(G, gammas, betas)

        return qml.sample(wires=sorted(G.nodes()))

    bitstrings = circuit()

    # Convert bits {0, 1} to spins {+1, -1}
    spins = 1 - 2 * bitstrings

    return spins

if __name__ == "__main__":
    graph = regular_graph(8, 3)

    brute_start = time.time()
    brute_spins, brute_cost = brute_force(graph)
    brute_end = time.time()

    qaoa_start = time.time()
    qaoa_depth = 3
    qaoa = create_qaoa(graph, depth=qaoa_depth)
    qaoa_result = optimize_qaoa(qaoa, depth=qaoa_depth, seed=42)

    qaoa_samples = sample_qaoa(graph, qaoa_result.x, depth=qaoa_depth)
    qaoa_costs = np.array(
        [
            ising_cost(graph, spins)
            for spins in qaoa_samples
        ]
    )

    m = graph.number_of_edges()

    optimal_cut = (m + brute_cost) / 2
    expected_cut = (m - qaoa_result.fun) / 2
    best_cut = (m + np.max(qaoa_costs)) / 2

    qaoa_end = time.time()

    print(f"Brute force spins: {brute_spins}")
    print(f"Brute force cost: {brute_cost}")
    print(f"Brute force time: {(brute_end - brute_start):.2f}s")
    print()
    print("QAOA optimal parameters:", qaoa_result.x)
    print()
    print("QAOA best sampled cost:", np.max(qaoa_costs))
    print("QAOA mean sampled cost:", np.mean(qaoa_costs))
    print("QAOA worst sampled cost:", np.min(qaoa_costs))
    print(
        "QAOA optimal solution probability:",
        np.mean(np.isclose(qaoa_costs, brute_cost))
    )
    print()
    print(
        "Expected approximation ratio:",
        expected_cut / optimal_cut
    )

    print(
        "Best approximation ratio:",
        best_cut / optimal_cut
    )

    print(f"QAOA time: {(qaoa_end - qaoa_start):.2f}s")

    visualize_graph(graph, spins=brute_spins)