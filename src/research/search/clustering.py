"""Graph clustering utilities independent of search and environments."""

from collections.abc import Sequence


def leiden_hierarchy(
    vertex_count: int, edges: Sequence[tuple[int, int]], *, seed: int, resolution: float
) -> list[list[int]]:
    """Partitions from original vertices through successive Leiden coarsenings."""
    import igraph
    import leidenalg

    graph = igraph.Graph(n=vertex_count, edges=edges, directed=False).simplify()
    hierarchy = [list(range(vertex_count))]
    if not graph.ecount():
        return hierarchy
    partition = leidenalg.RBConfigurationVertexPartition(graph, resolution_parameter=resolution)
    refined = leidenalg.RBConfigurationVertexPartition(graph, resolution_parameter=resolution)
    optimizer = leidenalg.Optimiser()
    optimizer.set_rng_seed(seed)
    aggregate = refined.aggregate_partition()
    while optimizer.move_nodes(aggregate) > 0:
        partition.from_coarse_partition(aggregate, refined.membership)
        refined.from_coarse_partition(aggregate)
        optimizer.merge_nodes_constrained(refined, partition)
        aggregate = refined.aggregate_partition()
        aggregate.set_membership(list(range(aggregate.graph.vcount())))
        hierarchy.append(list(partition.membership))
    return hierarchy
