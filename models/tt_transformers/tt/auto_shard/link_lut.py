# N300 ethernet channel -> cable class, transcribed from
# tools/scaleout/board/board.cpp::create_n300_ports() (lines 251-260). WORMHOLE_B0 only.
# Keyed by (asic-within-board, channel); asic_location comes from the cluster descriptor.
# TRACE = on-board die<->die PCB link (not a cable). ASIC1 lists only WARP100/TRACE per board.cpp.
_N300 = {
    0: {0: "QSFP_DD", 1: "QSFP_DD", 6: "QSFP_DD", 7: "QSFP_DD", 14: "WARP100", 15: "WARP100", 8: "TRACE", 9: "TRACE"},
    1: {6: "WARP100", 7: "WARP100", 0: "TRACE", 1: "TRACE"},
}

# to scale, would need to add other architectures/query them properly


def port_class(asic_location, channel):
    return _N300.get(asic_location, {}).get(channel, "UNKNOWN")
