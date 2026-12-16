from itertools import product

from src.graphs import regular_graph, visualize_graph
from src.ising import ising_cost

def brute_force(G):
    max_spins = None
    max_cost = None

    for spins in product([-1, 1], repeat=len(G.nodes())):
        cost = ising_cost(G, spins)
        if max_cost is None or cost > max_cost:
            max_spins = spins
            max_cost = cost

    return max_spins, max_cost

if __name__ == "__main__":
    graph = regular_graph(4, 2)
    max_spins, max_cost = brute_force(graph)

    print(f"Max spins: {max_spins}")
    print(f"Max cost: {max_cost}")

    visualize_graph(graph, spins=max_spins)