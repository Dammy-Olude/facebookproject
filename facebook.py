
import sys
import zipfile
import tempfile
from pathlib import Path
import warnings


import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

# Attempt to import community (python-louvain)
try:
    from community import community_louvain
except Exception:
    community_louvain = None

# ---------- Config ----------
INPUT_PATH = Path(r"C:\Users\dammy\Desktop\Social Info and Tech Network\facebook_combined.txt")

OUT_PREFIX = "facebook"
SPRING_SEED = 42
MAX_PLOT_NODES = 3000  # if graph is larger, we'll sample for plotting
BETWEENNESS_APPROX_K = None  # set to int like 100 to approximate betweenness (None for exact)


# ---------------------------


def try_read_graph(path: Path) -> nx.Graph:
    """
    Try several strategies to load a graph from 'path':
      1. Try as gexf / graphml / gml using networkx (based on extension)
      2. If extension unknown or read fails, try unzipping and locate any .gexf/.graphml/.gml file inside (typical for .gephi)
      3. Try reading as edge list (csv/tsv)
    Returns an undirected NetworkX Graph.
    """
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    # Strategy 1: try common readers based on extension
    ext = path.suffix.lower()
    try_order = []

    if ext in {".gexf", ".graphml", ".gml", ".edgelist", ".txt", ".csv"}:
        try_order.append(path)

    # Always attempt to read as GEXF, GraphML and GML directly (in case extension is misleading)
    try_formats = [
        ("gexf", nx.read_gexf),
        ("graphml", nx.read_graphml),
        ("gml", nx.read_gml),
    ]

    for fmt, reader in try_formats:
        try:
            G = reader(path)
            print(f"Loaded graph using {fmt} reader from {path}")
            return ensure_undirected_simple(G)
        except Exception:
            pass

    # Strategy 2: if it's a zip-like (e.g. .gephi), unzip and search for graph files
    if zipfile.is_zipfile(path):
        print(f"Input {path} is a zipfile — searching inside for graph files...")
        with zipfile.ZipFile(path, "r") as zf:
            # Search common graph file types
            candidates = [name for name in zf.namelist()
                          if name.lower().endswith((".gexf", ".graphml", ".gml", ".edgelist", ".csv", ".txt"))]
            if candidates:
                # prefer .gexf or graphml
                pref_order = sorted(candidates, key=lambda s: (not s.lower().endswith(".gexf"),
                                                               not s.lower().endswith(".graphml"),
                                                               not s.lower().endswith(".gml")))
                chosen = pref_order[0]
                print(f"Found candidate inside archive: {chosen}. Extracting to temp file...")
                with tempfile.TemporaryDirectory() as td:
                    tmpfile = Path(td) / Path(chosen).name
                    with zf.open(chosen) as src, open(tmpfile, "wb") as dst:
                        dst.write(src.read())
                    # Attempt to read the extracted file using format-specific readers
                    for fmt, reader in try_formats:
                        try:
                            G = reader(tmpfile)
                            print(f"Loaded graph from embedded {chosen} using {fmt} reader.")
                            return ensure_undirected_simple(G)
                        except Exception:
                            pass
                    # As last resort try edge list reading
                    try:
                        G = nx.read_edgelist(str(tmpfile), delimiter=",", nodetype=str)
                        print(f"Loaded edgelist from embedded {chosen}.")
                        return ensure_undirected_simple(G)
                    except Exception:
                        pass

    # Strategy 3: try to read as edge list from the file directly (CSV or whitespace-separated)
    print("Trying to load as edge list (CSV or whitespace-separated)...")
    try:
        # Try comma separated first
        G = nx.read_edgelist(str(path), delimiter=",", nodetype=str)
        if G.number_of_nodes() > 0:
            print("Loaded edge list (comma-delimited).")
            return ensure_undirected_simple(G)
    except Exception:
        pass

    try:
        # Fallback whitespace-separated
        G = nx.read_edgelist(str(path), delimiter=None, nodetype=str)
        if G.number_of_nodes() > 0:
            print("Loaded edge list (whitespace-delimited).")
            return ensure_undirected_simple(G)
    except Exception:
        pass

    raise RuntimeError(f"Could not read graph from {path} with the available strategies.")


def ensure_undirected_simple(G: nx.Graph) -> nx.Graph:
    """Convert to undirected, remove self-loops, and return a simple graph copy."""
    if G.is_directed():
        G = G.to_undirected()
    G = nx.Graph(G)  # ensure simple graph (drops parallel edges)
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


def basic_stats(G: nx.Graph):
    """Compute and return main stats and also return the largest connected component subgraph."""
    n = G.number_of_nodes()
    m = G.number_of_edges()
    density = nx.density(G)
    avg_clust = nx.average_clustering(G)

    # Largest connected component (for path length / diameter)
    if n == 0:
        raise ValueError("Graph is empty.")
    largest_cc_nodes = max(nx.connected_components(G), key=len)
    G_lcc = G.subgraph(largest_cc_nodes).copy()
    lcc_size = G_lcc.number_of_nodes()

    # Average shortest path length and diameter are only defined for connected graphs
    if lcc_size > 1:
        try:
            avg_path_len = nx.average_shortest_path_length(G_lcc)
            diameter = nx.diameter(G_lcc)
        except Exception as e:
            avg_path_len = float("nan")
            diameter = float("nan")
            warnings.warn(f"Could not compute path length / diameter: {e}")
    else:
        avg_path_len = 0.0
        diameter = 0

    return {
        "n": n,
        "m": m,
        "density": density,
        "avg_clustering": avg_clust,
        "lcc_size": lcc_size,
        "avg_path_length_lcc": avg_path_len,
        "diameter_lcc": diameter,
    }, G_lcc


def degree_distribution_stats(G: nx.Graph):
    degs = np.array([d for _, d in G.degree()], dtype=int)
    vals, counts = np.unique(degs, return_counts=True)
    hist = dict(zip(vals.tolist(), counts.tolist()))
    return degs, hist


def compute_betweenness(G: nx.Graph, k=None):
    """
    Compute betweenness centrality.
      - If k is provided (int), approximate use k node samples.
      - If k is None, compute exact (may be slow).
    """
    n = G.number_of_nodes()
    if n == 0:
        return {}
    if k is not None and k < n:
        print(f"Computing approximate betweenness centrality with k={k} (sampled nodes).")
        return nx.betweenness_centrality(G, k=k, normalized=True, seed=SPRING_SEED)
    else:
        print("Computing exact betweenness centrality (this may take a while for large graphs).")
        return nx.betweenness_centrality(G, normalized=True)


def plot_network(G: nx.Graph, centrality: dict, out_png=f"{OUT_PREFIX}_network.png", sample_limit=MAX_PLOT_NODES):
    """Plot (sampled if large) the network with node size ~ degree and color ~ centrality."""
    n = G.number_of_nodes()
    if n == 0:
        print("Graph empty — skipping network plot.")
        return

    # sample if graph too large
    if n > sample_limit:
        print(f"Graph has {n} nodes; sampling {sample_limit} nodes for plotting (largest-degree biased).")
        # sample nodes by highest degree to preserve structure
        degs_sorted = sorted(G.degree(), key=lambda x: x[1], reverse=True)
        nodes_to_plot = [u for u, _ in degs_sorted[:sample_limit]]
        Gp = G.subgraph(nodes_to_plot).copy()
    else:
        Gp = G

    pos = nx.spring_layout(Gp, seed=SPRING_SEED)
    degs = np.array([d for _, d in Gp.degree()])
    sizes = 40 + 6 * degs
    # centrality vector aligned with Gp.nodes()
    colors = [centrality.get(n, 0.0) for n in Gp.nodes()]

    plt.figure(figsize=(10, 8))
    nodes = nx.draw_networkx_nodes(Gp, pos, node_size=sizes, node_color=colors, cmap="viridis")
    nx.draw_networkx_edges(Gp, pos, alpha=0.25, width=0.5)
    plt.colorbar(nodes, shrink=0.8, label="Betweenness centrality")
    plt.title("Network (node size ~ degree, color ~ betweenness)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f"Wrote network image to {out_png}")


def plot_degree_distribution(degrees: np.ndarray, out_prefix=f"{OUT_PREFIX}_degree"):
    if degrees.size == 0:
        print("No degrees to plot.")
        return

    # linear histogram
    plt.figure(figsize=(6, 4))
    bins = range(int(degrees.min()), int(degrees.max()) + 2)
    plt.hist(degrees, bins=bins, edgecolor="k")
    plt.xlabel("Degree")
    plt.ylabel("Frequency")
    plt.title("Degree Distribution (linear)")
    plt.tight_layout()
    linear_path = f"{out_prefix}_linear.png"
    plt.savefig(linear_path, dpi=300)
    plt.close()
    print(f"Wrote degree histogram to {linear_path}")

    # Log-log CCDF
    vals, counts = np.unique(degrees, return_counts=True)
    # Ensure vals sorted ascending
    sorted_idx = np.argsort(vals)
    vals = vals[sorted_idx]
    counts = counts[sorted_idx]
    cdf = np.cumsum(counts) / counts.sum()
    ccdf = 1.0 - cdf + (counts / counts.sum())  # include the current bin for >= (degree)
    # but ccdf above adds the bin mass back; alternatively use 1 - cumsum(counts[:-1]) / total
    # compute CCDF properly: P(D >= k)
    total = counts.sum()
    ccdf_proper = np.array([counts[vals >= k].sum() / total for k in vals])

    plt.figure(figsize=(6, 4))
    plt.loglog(vals, ccdf_proper, marker="o", linestyle="none")
    plt.xlabel("Degree (log)")
    plt.ylabel("CCDF (log)")
    plt.title("Degree Distribution (log-log CCDF)")
    plt.tight_layout()
    loglog_path = f"{out_prefix}_loglog.png"
    plt.savefig(loglog_path, dpi=300)
    plt.close()
    print(f"Wrote degree CCDF plot to {loglog_path}")


def plot_louvain_communities(G: nx.Graph, partition: dict, out_png=f"{OUT_PREFIX}_communities.png"):
    """Plot the graph colored by Louvain partition (sampled if large)."""
    if G.number_of_nodes() == 0:
        print("Empty graph — skipping community plot.")
        return
    # sample for plotting if large
    if G.number_of_nodes() > MAX_PLOT_NODES:
        print(f"Sampling {MAX_PLOT_NODES} nodes for community visualization.")
        degs_sorted = sorted(G.degree(), key=lambda x: x[1], reverse=True)
        nodes_to_plot = [u for u, _ in degs_sorted[:MAX_PLOT_NODES]]
        Gp = G.subgraph(nodes_to_plot).copy()
    else:
        Gp = G

    pos = nx.spring_layout(Gp, seed=SPRING_SEED)
    # color by partition value
    colors = [partition.get(n, -1) for n in Gp.nodes()]
    plt.figure(figsize=(11, 9))
    nx.draw_networkx(Gp, pos,
                     node_color=colors,
                     cmap="tab20",
                     with_labels=False,
                     node_size=80,
                     edge_color="#cccccc",
                     width=0.5)
    plt.title("Louvain communities")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f"Wrote communities image to {out_png}")


def run_analysis(path: Path):
    # Load graph
    G = try_read_graph(path)

    # Basic stats
    stats, G_lcc = basic_stats(G)
    print("\n--- Basic Network Statistics ---")
    print(f"Nodes: {stats['n']}")
    print(f"Edges: {stats['m']}")
    print(f"Density: {stats['density']:.6f}")
    print(f"Average clustering coefficient: {stats['avg_clustering']:.6f}")
    print(f"Largest connected component size (nodes): {stats['lcc_size']}")
    print(f"Average shortest path length (LCC): {stats['avg_path_length_lcc']}")
    print(f"Diameter (LCC): {stats['diameter_lcc']}")

    # Degree distribution
    degrees, hist = degree_distribution_stats(G)
    print("\nDegree distribution (degree: count) — sample:")
    for k in sorted(list(hist.keys())[:10]):
        print(f"  {k}: {hist[k]}")

    # Centralities
    btw = compute_betweenness(G, k=BETWEENNESS_APPROX_K)
    # degree centrality (simple degree)
    deg_cent = dict(G.degree())

    # Top nodes by degree and betweenness
    top2_degree = sorted(deg_cent.items(), key=lambda x: x[1], reverse=True)[:5]
    top2_betw = sorted(btw.items(), key=lambda x: x[1], reverse=True)[:5]
    print("\nTop nodes by degree (node, degree):")
    for u, d in top2_degree:
        print(f"  {u}: {d}")
    print("\nTop nodes by betweenness (node, betweenness):")
    for u, b in top2_betw:
        print(f"  {u}: {b:.6f}")

    # Plots
    plot_network(G, btw, out_png=f"{OUT_PREFIX}_network.png")
    plot_degree_distribution(degrees, out_prefix=f"{OUT_PREFIX}_degree")

    # Louvain community detection
    if community_louvain is None:
        print("\npython-louvain (community) package not available. Install via: pip install python-louvain")
        print("Skipping Louvain community detection.")
    else:
        print("\nComputing Louvain partition (community detection)...")
        partition = community_louvain.best_partition(G, random_state=SPRING_SEED)
        # partition: dict node -> community id
        # print community sizes
        from collections import Counter
        counts = Counter(partition.values())
        print(f"Detected {len(counts)} communities. Largest community size: {max(counts.values())}")
        # community plot
        plot_louvain_communities(G, partition, out_png=f"{OUT_PREFIX}_communities.png")

    print("\nAnalysis complete.")


if __name__ == "__main__":
    # Allow passing a different path as CLI arg
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else INPUT_PATH
    try:
        run_analysis(path)
    except Exception as e:
        print(f"ERROR: {e}")
        raise




