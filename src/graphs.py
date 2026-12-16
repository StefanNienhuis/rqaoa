import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

def regular_graph(n, d=3, J=-1, seed=None):
    G = nx.random_regular_graph(d, n, seed=seed)
    nx.set_edge_attributes(G, J, "weight")
    return G

def visualize_graph(G, spins=None, show=True):
    pos = nx.spring_layout(G, seed=42)

    colors = (
        ["tab:blue" if spins[i] == 1 else "tab:orange"
         for i in G.nodes()]
        if spins is not None
        else "lightblue"
    )

    nx.draw(
        G, pos,
        with_labels=True,
        node_color=colors
    )

    nx.draw_networkx_edge_labels(
        G, pos,
        edge_labels=nx.get_edge_attributes(G, "weight")
    )

    if show:
        plt.show()

if __name__ == '__main__':
    G = regular_graph(4, 2, seed=42)
    visualize_graph(G)