// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "fabric.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>

#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/experimental/fabric/routing_table_generator.hpp>

namespace ttnn::fabric {

void bind_fabric_api(nb::module_& mod) {
    nb::class_<tt::tt_fabric::MeshId>(mod, "MeshId", R"(
        Mesh identifier wrapping a uint32_t value.
        Used to identify different meshes in a multi-mesh fabric topology.
    )")
        .def(nb::init<uint32_t>(), nb::arg("value"), "Create a MeshId from an integer value.")
        .def(
            "__int__", [](const tt::tt_fabric::MeshId& id) { return *id; }, "Convert MeshId to integer.")
        .def(
            "__eq__",
            [](const tt::tt_fabric::MeshId& lhs, const tt::tt_fabric::MeshId& rhs) { return lhs == rhs; },
            nb::arg("other"))
        .def("__repr__", [](const tt::tt_fabric::MeshId& id) { return fmt::format("MeshId({})", *id); });

    nb::class_<tt::tt_fabric::FabricNodeId>(mod, "FabricNodeId", R"(
        Identifies a node (chip) in the fabric topology.
        Combines a mesh_id and chip_id to uniquely identify a device.
    )")
        .def(
            nb::init<tt::tt_fabric::MeshId, uint32_t>(),
            nb::arg("mesh_id"),
            nb::arg("chip_id"),
            "Create a FabricNodeId from mesh_id and chip_id.")
        .def_ro("mesh_id", &tt::tt_fabric::FabricNodeId::mesh_id, "The mesh identifier.")
        .def_ro("chip_id", &tt::tt_fabric::FabricNodeId::chip_id, "The chip identifier within the mesh.")
        .def(
            "__eq__",
            [](const tt::tt_fabric::FabricNodeId& lhs, const tt::tt_fabric::FabricNodeId& rhs) { return lhs == rhs; },
            nb::arg("other"))
        .def("__repr__", [](const tt::tt_fabric::FabricNodeId& id) {
            return fmt::format("FabricNodeId(M{}, D{})", *id.mesh_id, id.chip_id);
        });

    // custom mapping here for interface stability
    nb::enum_<tt::tt_fabric::FabricConfig>(mod, "FabricConfig")
        .value("DISABLED", tt::tt_fabric::FabricConfig::DISABLED)
        .value("FABRIC_1D", tt::tt_fabric::FabricConfig::FABRIC_1D)
        .value("FABRIC_1D_RING", tt::tt_fabric::FabricConfig::FABRIC_1D_RING)
        .value("FABRIC_1D_NEIGHBOR_EXCHANGE", tt::tt_fabric::FabricConfig::FABRIC_1D_NEIGHBOR_EXCHANGE)
        .value("FABRIC_2D", tt::tt_fabric::FabricConfig::FABRIC_2D)
        .value("FABRIC_2D_TORUS_XY", tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_XY)
        .value("FABRIC_2D_TORUS_X", tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_X)
        .value("FABRIC_2D_TORUS_Y", tt::tt_fabric::FabricConfig::FABRIC_2D_TORUS_Y)
        .value(
            "CUSTOM", tt::tt_fabric::FabricConfig::CUSTOM);  // DISABLED = 0, FABRIC_1D = 1, FABRIC_2D = 2, CUSTOM = 4

    // custom mapping here for interface stability
    nb::enum_<tt::tt_fabric::FabricReliabilityMode>(mod, "FabricReliabilityMode", R"(
        Specifies how the fabric initialization handles system health and configuration.
        Values:
            STRICT_INIT: Initialize fabric such that the live links/devices must exactly match the mesh graph descriptor. Any downed devices/links will result in errors.
            RELAXED_INIT: Initialize the fabric with flexibility towards downed links/devices. The fabric will initialize with fewer routing planes than in mesh graph descriptor, based on live links.
            DYNAMIC_RECONFIG: [Unsupported] Placeholder for dynamic (runtime) reconfiguration based on live system events (such as hardware failures).
        )")
        .value("STRICT_INIT", tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE)
        .value("RELAXED_INIT", tt::tt_fabric::FabricReliabilityMode::RELAXED_SYSTEM_HEALTH_SETUP_MODE)
        .value("DYNAMIC_RECONFIG", tt::tt_fabric::FabricReliabilityMode::DYNAMIC_RECONFIGURATION_SETUP_MODE);

    // custom mapping here for interface stability
    nb::enum_<tt::tt_fabric::FabricTensixConfig>(mod, "FabricTensixConfig", R"(
        Specifies the fabric tensix configuration mode for mux functionality. Enabling a FabricTensixConfig will result in fabric permanently reserving additional worker cores for the duration of the workload.
        Values:
            DISABLED: Fabric tensix mux functionality is disabled (default).
            MUX: Enable fabric tensix mux mode for worker → mux → fabric router routing.
        )")
        .value("DISABLED", tt::tt_fabric::FabricTensixConfig::DISABLED)
        .value("MUX", tt::tt_fabric::FabricTensixConfig::MUX);

    // custom mapping here for interface stability
    nb::enum_<tt::tt_fabric::FabricUDMMode>(mod, "FabricUDMMode", R"(
        Specifies the Unified Datamovement mode for configuring fabric with different parameters.
        Values:
            DISABLED: UDM mode is disabled (default).
            ENABLED: UDM mode is enabled.
        )")
        .value("DISABLED", tt::tt_fabric::FabricUDMMode::DISABLED)
        .value("ENABLED", tt::tt_fabric::FabricUDMMode::ENABLED);

    nb::enum_<tt::tt_fabric::FabricManagerMode>(mod, "FabricManagerMode", R"(
        Specifies the fabric manager mode configuration.
        Values:
            DEFAULT: Fabric is not managed by a separate process (default).
            ENABLED: Fabric is maintained by a separate fabric manager process.
            INIT_FABRIC: Initialize the fabric.
            TERMINATE_FABRIC: Terminate the fabric.
        )")
        .value("DEFAULT", tt::tt_fabric::FabricManagerMode::DEFAULT)
        .value("ENABLED", tt::tt_fabric::FabricManagerMode::ENABLED)
        .value("INIT_FABRIC", tt::tt_fabric::FabricManagerMode::INIT_FABRIC)
        .value("TERMINATE_FABRIC", tt::tt_fabric::FabricManagerMode::TERMINATE_FABRIC);

    nb::class_<tt::tt_fabric::FabricRouterConfig>(mod, "FabricRouterConfig", R"(
        Configuration for router-level parameters.
        Extensible for future router tuning (buffer counts, VC settings, etc.)
        )")
        .def(nb::init<>())
        .def_rw(
            "max_packet_payload_size_bytes",
            &tt::tt_fabric::FabricRouterConfig::max_packet_payload_size_bytes,
            "Optional override for maximum packet payload size (bytes). If not set, uses architecture and routing mode "
            "defaults.");

    mod.def(
        "set_fabric_config",
        &tt::tt_fabric::SetFabricConfig,
        nb::arg("config"),
        nb::arg("reliability_mode") = nb::cast(tt::tt_fabric::FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE),
        nb::arg("num_planes") = nb::none(),
        nb::arg("fabric_tensix_config") = nb::cast(tt::tt_fabric::FabricTensixConfig::DISABLED),
        nb::arg("fabric_udm_mode") = nb::cast(tt::tt_fabric::FabricUDMMode::DISABLED),
        nb::arg("fabric_manager_mode") = nb::cast(tt::tt_fabric::FabricManagerMode::DEFAULT),
        nb::arg("router_config") = nb::cast(tt::tt_fabric::FabricRouterConfig{}));

    mod.def(
        "get_fabric_config",
        &tt::tt_fabric::GetFabricConfig,
        R"(
            Returns the currently active global fabric configuration.
        )");

    mod.def(
        "setup_fabric_connection",
        [](const tt::tt_fabric::FabricNodeId& src_fabric_node_id,
           const tt::tt_fabric::FabricNodeId& dst_fabric_node_id,
           uint32_t link_idx,
           tt::tt_metal::ProgramDescriptor& program_descriptor,
           tt::tt_metal::CoreCoord worker_core,
           tt::CoreType core_type) {
            std::vector<uint32_t> fabric_args;

            tt::tt_fabric::append_fabric_connection_rt_args<tt::tt_metal::ProgramDescriptor>(
                src_fabric_node_id,
                dst_fabric_node_id,
                link_idx,
                program_descriptor,
                worker_core,
                fabric_args,
                core_type);

            return fabric_args;
        },
        nb::arg("src_fabric_node_id"),
        nb::arg("dst_fabric_node_id"),
        nb::arg("link_idx"),
        nb::arg("program_descriptor"),
        nb::arg("worker_core"),
        nb::arg("core_type") = nb::cast(tt::CoreType::WORKER),
        R"(
            Sets up fabric connection: returns necessary runtime args and appends SemaphoreDescriptors to
            the given ProgramDescriptor
            Args:
                src_fabric_node_id: FabricNodeId of the source chip
                dst_fabric_node_id: FabricNodeId of the destination chip
                link_idx: Link index (0..n) to use between src and dst chips
                program_descriptor: ProgramDescriptor to add semaphores to (mutated)
                worker_core: Logical core coordinate of the worker
                core_type: Core type (WORKER or ETH), defaults to WORKER
        )");

    mod.def(
        "setup_routing_plane_connection",
        [](const tt::tt_fabric::FabricNodeId& src_fabric_node_id,
           const std::vector<tt::tt_fabric::FabricNodeId>& dst_nodes,
           const std::vector<uint32_t>& connection_link_indices,
           tt::tt_metal::ProgramDescriptor& program_descriptor,
           size_t kernel_idx,
           tt::tt_metal::CoreCoord worker_core) {
            std::vector<uint32_t> fabric_args;

            tt::tt_metal::KernelHandle kernel_id = static_cast<tt::tt_metal::KernelHandle>(kernel_idx);
            tt::tt_fabric::append_routing_plane_connection_manager_rt_args<tt::tt_metal::ProgramDescriptor>(
                src_fabric_node_id,
                dst_nodes,
                connection_link_indices,
                program_descriptor,
                kernel_id,
                worker_core,
                fabric_args);

            return fabric_args;
        },
        nb::arg("src_fabric_node_id"),
        nb::arg("dst_nodes"),
        nb::arg("connection_link_indices"),
        nb::arg("program_descriptor"),
        nb::arg("kernel_idx"),
        nb::arg("worker_core"),
        R"(
            Sets up routing plane connection manager: returns necessary runtime args and appends
            SemaphoreDescriptors and defines to the given ProgramDescriptor.
            This API supports both 1D and 2D fabric routing.
            Args:
                src_fabric_node_id: FabricNodeId of the source chip
                dst_nodes: List of FabricNodeIds of destination chips (one per route)
                connection_link_indices: List of link indices (empty for auto-select, size 1 for all routes, or per-route)
                program_descriptor: ProgramDescriptor to add semaphores/defines to (mutated)
                kernel_idx: Index of the kernel in the program descriptor
                worker_core: Logical core coordinate of the worker
        )");

    mod.def(
        "get_number_of_available_routing_planes",
        [](const tt::tt_metal::distributed::MeshDevice& mesh_device, size_t cluster_axis, size_t row_or_col) {
            return tt::tt_fabric::experimental::get_number_of_available_routing_planes(
                mesh_device, cluster_axis, row_or_col);
        },
        nb::arg("mesh_device"),
        nb::arg("cluster_axis"),
        nb::arg("row_or_col") = 0,
        R"(
            Returns how many ethernet routing planes the fabric has brought up along a given
            mesh axis. This is the number of parallel eth links the fabric actually uses for
            traffic in that direction, which is typically fewer than the number of physically
            wired links reported by the cluster descriptor (fabric trims active channels down to
            num_routing_planes per direction).

            Requires fabric to be initialized (i.e. a fabric config set / devices opened with
            fabric); the routing-plane counts are empty otherwise.

            Args:
                mesh_device: The open MeshDevice to query.
                cluster_axis: Mesh axis to query (0 = rows / N-S, 1 = columns / E-W).
                row_or_col: Index of the row (axis 1) or column (axis 0) to sample; the routing
                    plane count is asserted equal for both directions along the axis. Defaults to 0.

            Returns:
                Number of available routing planes (parallel eth links) along the axis.
        )");

    mod.def(
        "get_routing_planes_along_axis",
        [](tt::tt_metal::distributed::MeshDevice& mesh_device, size_t cluster_axis) -> size_t {
            using tt::tt_fabric::RoutingDirection;
            // The two ethernet directions that move along this mesh axis.
            const std::array<RoutingDirection, 2> dirs =
                cluster_axis == 0 ? std::array<RoutingDirection, 2>{RoutingDirection::N, RoutingDirection::S}
                                  : std::array<RoutingDirection, 2>{RoutingDirection::E, RoutingDirection::W};
            // Bottleneck over the axis's edges: an all-reduce along an axis is a synchronized
            // reduction across every row/column on it, so it is limited by the THINNEST edge, not
            // helped by the fattest (N300 has an uneven 6-link chip0<->chip1 edge next to 2-link
            // ones). Take the min of the live routing-plane counts, skipping the boundary direction
            // (which reports 0 because that chip has no neighbor on that side) so it doesn't zero
            // out the result. Returns 0 only if no edge on the axis has any live routing plane.
            size_t planes = 0;
            bool found = false;
            for (auto* dev : mesh_device.get_devices()) {
                const auto node = tt::tt_fabric::get_fabric_node_id_from_physical_chip_id(dev->id());
                for (const auto dir : dirs) {
                    const size_t n = tt::tt_fabric::get_num_available_routing_planes_in_direction(node, dir);
                    if (n == 0) {
                        continue;  // boundary side (no neighbor) -- not a real edge
                    }
                    planes = found ? std::min(planes, n) : n;
                    found = true;
                }
            }
            return planes;
        },
        nb::arg("mesh_device"),
        nb::arg("cluster_axis"),
        R"(
            Boundary-safe bottleneck count of live fabric routing planes (parallel eth links) along a
            mesh axis -- the number an all-reduce on that axis can actually use.

            Unlike get_number_of_available_routing_planes, this does not assume a torus and does not
            assert the two directions are equal. It takes the MIN of the live routing-plane counts
            over every edge on the axis (ignoring a boundary chip's neighbor-less direction, which
            reports 0), because a collective along the axis is limited by its thinnest edge. On a
            board with an uneven edge (e.g. N300's 6-link chip0<->chip1 next to 2-link edges) this
            returns 2, not 6.

            Requires fabric to be initialized (a fabric config set / devices opened with fabric);
            returns 0 if no edge on the axis has a live routing plane.

            Args:
                mesh_device: The open MeshDevice to query.
                cluster_axis: Mesh axis to query (0 = rows / N-S, 1 = columns / E-W).

            Returns:
                Bottleneck number of parallel eth routing planes along the axis (0 if none live).
        )");

    mod.def(
        "get_fabric_routing_plane_channels",
        [](tt::tt_metal::distributed::MeshDevice& mesh_device)
            -> std::map<uint32_t, std::map<std::string, std::vector<uint32_t>>> {
            using tt::tt_fabric::RoutingDirection;
            const std::array<std::pair<const char*, RoutingDirection>, 4> dirs = {{
                {"N", RoutingDirection::N},
                {"E", RoutingDirection::E},
                {"S", RoutingDirection::S},
                {"W", RoutingDirection::W},
            }};
            std::map<uint32_t, std::map<std::string, std::vector<uint32_t>>> out;
            for (auto* dev : mesh_device.get_devices()) {
                const uint32_t chip = dev->id();
                const auto node = tt::tt_fabric::get_fabric_node_id_from_physical_chip_id(dev->id());
                std::map<std::string, std::vector<uint32_t>> per_dir;
                for (const auto& [name, dir] : dirs) {
                    std::vector<uint32_t> chans;
                    // The channels fabric ACTUALLY routes traffic over in this direction (active
                    // channels trimmed to num_routing_planes) -- not merely the trained/wired links.
                    for (const auto c : tt::tt_fabric::get_active_fabric_eth_routing_planes_in_direction(node, dir)) {
                        chans.push_back(static_cast<uint32_t>(c));
                    }
                    if (!chans.empty()) {
                        per_dir[name] = std::move(chans);
                    }
                }
                out[chip] = std::move(per_dir);
            }
            return out;
        },
        nb::arg("mesh_device"),
        R"(
            Which ethernet channels the fabric is actually routing traffic over, per chip.

            Returns a dict mapping physical chip id -> { direction -> [channel ids] }, where the
            direction key is one of "N"/"E"/"S"/"W" and the channel ids are the eth channels fabric
            uses as routing planes in that direction (active channels trimmed to num_routing_planes).
            A direction with no live routing plane is omitted. These channel numbers line up with the
            a_chan/b_chan values in the cluster descriptor, so you can see exactly which physical
            ports carry fabric traffic vs. which are merely wired or trained-but-idle.

            Requires fabric to be initialized (a fabric config set / devices opened with fabric).

            Args:
                mesh_device: The open MeshDevice to query.

            Returns:
                dict[int, dict[str, list[int]]]: chip id -> direction -> routing-plane channel ids.
        )");

    mod.def(
        "get_tt_fabric_packet_header_size_bytes",
        &tt::tt_fabric::get_tt_fabric_packet_header_size_bytes,
        R"(
            Returns the fabric packet header size in bytes.
        )");

    mod.def(
        "get_tt_fabric_max_payload_size_bytes",
        &tt::tt_fabric::get_tt_fabric_max_payload_size_bytes,
        R"(
            Returns the maximum fabric packet payload size in bytes.
        )");
}

}  // namespace ttnn::fabric
