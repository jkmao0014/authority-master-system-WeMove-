"""Candidate-physics feature repair for a FUTURE retrain; never use with v2 weights.

Inventory still validates placement legality. Unused stock and its utilization
ratio are removed from predictive features; actual placed-model counts remain.
"""
from platform_ordered_graph_v2 import graph_from_row as _v2_graph, fit_vocabulary

VERSION='platform-candidate-physics-graph-v3'
# v2 schema: workspace[0:3], available stock[3:16], used stock[16:29],
# six counts[29:35] with used/available functional-stock ratio at index34.
MASKED_GLOBAL_INDICES=tuple(range(3,16))+(34,)

def graph_from_row(row,registry):
    graph=_v2_graph(row,registry)  # Keep all stock, support, port and physics checks.
    for i in MASKED_GLOBAL_INDICES: graph['globalRaw'][i]=0.
    graph['tensorVersion']=VERSION
    return graph
