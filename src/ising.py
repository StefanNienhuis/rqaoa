from src.graphs import regular_graph, visualize_graph

def ising_cost(G, spins):
    cost = 0.0

    for i, j, data in G.edges(data=True):
        J = data.get("weight", 1.0)
        cost += J * spins[i] * spins[j]

    return cost

if __name__ == "__main__":
    graph = regular_graph(4, 2, seed=42)
    spins = [1, 1, -1, -1]
    cost = ising_cost(graph, spins)
    print(f"Cost: {cost}")
    visualize_graph(graph, spins=spins)