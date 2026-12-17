# Fabric interconnect introspection for the auto-shard cost model: read the live routing-plane
# channels and their cable classes so the cost model can charge each mesh axis at its real
# per-axis bandwidth. Importing this before ttnn also pins the mesh graph descriptor (below).
import os

# Boromir (2x N300 = 4 chips) is a single-host 2x2: tt-metal's STRICT auto-discovery can't map
# it, so point fabric at the supported 2x2 descriptor. Needs `tt-topology -l mesh` flashed too.
os.environ.setdefault(
    "TT_MESH_GRAPH_DESC_PATH",
    "n300_2x2_mesh_graph_descriptor.textproto",
)

import functools
from collections import Counter

import yaml
import ttnn

from models.tt_transformers.tt.auto_shard.link_lut import port_class


@functools.lru_cache(maxsize=1)
def _cluster_desc():
    # Parse the UMD cluster descriptor ONCE. serialize_cluster_descriptor() re-probes the whole
    # cluster (tt::umd::Cluster::create_cluster_descriptor -> full chip/eth discovery) and writes a
    # fresh file every call -- seconds each time -- so cache it. The physical wiring is static per run.
    return yaml.safe_load(open(ttnn.cluster.serialize_cluster_descriptor()))


# Relative per-wire ethernet bandwidth by cable class. PLACEHOLDERS -- calibrate for your board
# (calibrate_cost_model.py); only the ordering matters for "which axis is faster". TRACE is the
# on-board die<->die PCB link; WARP100 and QSFP_DD are the external cabled links.
_CABLE_BW = {"QSFP_DD": 25.0, "WARP100": 25.0, "TRACE": 12.5, "UNKNOWN": 12.5}


def fabric_link_report(mesh):
    # Join the fabric's live routing-plane channels (the wires fabric ACTUALLY routes over, from
    # ttnn.get_fabric_routing_plane_channels) with each channel's cable class (port_class), to answer
    # two things per mesh axis: how many wires are used, and how fast they are.
    #   axis 0 = rows    (N/S directions)
    #   axis 1 = columns (E/W directions)
    # "faster_axis" is the axis with the higher aggregate wire bandwidth.
    # A single-chip mesh has no fabric routing-plane map.  Treat both axes as
    # linkless rather than probing the multi-chip routing table (which raises
    # ``map::at`` on current TTNN builds).  The analytical model already uses
    # its no-communication fallback for zero-bandwidth axes.
    mesh_shape = tuple(getattr(mesh, "shape", ()))
    if mesh_shape and all(int(v) == 1 for v in mesh_shape):
        return {
            "axes": {
                0: {"wires": 0, "cables": {}, "bandwidth": 0.0},
                1: {"wires": 0, "cables": {}, "bandwidth": 0.0},
            },
            "faster_axis": None,
        }
    desc = _cluster_desc()
    asic = desc["asic_locations"]  # chip -> die within board (0/1), the key port_class needs
    chans = ttnn.get_fabric_routing_plane_channels(mesh)  # chip -> {"N"/"E"/"S"/"W": [chan ids]}

    # Bottleneck routing planes per axis: an uneven edge (N300's 6-link chip0<->chip1) offers more
    # wires than the axis's thinnest edge, but a collective along the axis can only use the thinnest.
    # Cap each direction's channel list to this so the fat edge's 6 counts as the usable 2.
    cap = {axis: ttnn.get_routing_planes_along_axis(mesh, axis) for axis in (0, 1)}

    axis_of = {"N": 0, "S": 0, "E": 1, "W": 1}
    per_axis = {0: [], 1: []}  # axis -> cable class of each used wire endpoint
    for chip, dirs in chans.items():
        for d, chan_ids in dirs.items():
            axis = axis_of[d]
            # all channels in one direction go to the same neighbor (one edge). On N300 the two
            # die<->die TRACE wires of an edge share one usable fabric link -- the second is
            # dispatch-only -- so keep at most one TRACE per edge.
            trace_used = False
            for c in chan_ids[: cap[axis]]:  # limit to the axis bottleneck (6 -> 2)
                cls = port_class(asic[chip], c)
                if cls == "TRACE":
                    if trace_used:
                        continue  # second TRACE on this edge is dispatch-only
                    trace_used = True
                per_axis[axis].append(cls)

    report = {}
    for axis, classes in per_axis.items():
        # each undirected wire appears at both endpoints, so halve to count physical wires
        counts = Counter(classes)
        report[axis] = {
            "wires": len(classes) // 2,  # how many wires exist (used) on this axis
            "cables": {cls: n // 2 for cls, n in counts.items()},  # class -> wire count
            "bandwidth": sum(_CABLE_BW.get(cls, 1.0) for cls in classes) / 2,  # aggregate GB/s
        }
    live = [a for a in report if report[a]["wires"]]
    faster = max(live, key=lambda a: report[a]["bandwidth"]) if live else None
    return {"axes": report, "faster_axis": faster}
