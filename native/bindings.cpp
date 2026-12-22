#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <maxflow/graph.h>
#include "GCoptimization.h"

namespace nb = nanobind;

namespace {
void validate_cost_scale(
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig> unary,
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig> pairwise) {
    double maximum = 0.0;
    for (std::size_t i = 0; i < unary.size(); ++i) {
        maximum = std::max(maximum,
                           static_cast<double>(std::abs(unary.data()[i])));
    }
    for (std::size_t i = 0; i < pairwise.size(); ++i) {
        maximum = std::max(maximum,
                           static_cast<double>(std::abs(pairwise.data()[i])));
    }
    if (maximum * 100.0 > 1e9) {
        throw nb::value_error(
            "Data or smooth cost exceeds GCO int32 energy range");
    }
}

void setup_metric_smooth_costs(
    GCoptimizationGeneralGraph& gc,
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig> pairwise,
    double cost_scale) {
    const std::size_t num_labels = pairwise.shape(0);
    std::vector<int> smooth(num_labels * num_labels);
    for (std::size_t l1 = 0; l1 < num_labels; ++l1) {
        for (std::size_t l2 = 0; l2 < num_labels; ++l2) {
            smooth[l1 * num_labels + l2] = static_cast<int>(
                std::llround(pairwise.data()[l1 * num_labels + l2] * cost_scale));
        }
    }
    // Metric closure: the Eq. (9) distance is already a metric, but
    // rounding to int (x100) can break the triangle inequality by 1
    // unit, which GCO rejects as non-submodular. The closure only
    // lowers such entries by that rounding unit; it does not change
    // the paper's pairwise values beyond integer rounding.
    for (std::size_t k = 0; k < num_labels; ++k) {
        for (std::size_t i = 0; i < num_labels; ++i) {
            for (std::size_t j = 0; j < num_labels; ++j) {
                if (smooth[i * num_labels + j] >
                    smooth[i * num_labels + k] + smooth[k * num_labels + j]) {
                    smooth[i * num_labels + j] =
                        smooth[i * num_labels + k] + smooth[k * num_labels + j];
                }
            }
        }
    }
    for (std::size_t l1 = 0; l1 < num_labels; ++l1) {
        for (std::size_t l2 = 0; l2 < num_labels; ++l2) {
            gc.setSmoothCost(
                static_cast<int>(l1),
                static_cast<int>(l2),
                smooth[l1 * num_labels + l2]);
        }
    }
}
}

nb::ndarray<nb::numpy, std::int32_t, nb::ndim<1>, nb::c_contig>
alpha_expansion(nb::ndarray<const float, nb::ndim<2>, nb::c_contig> unary,
                nb::ndarray<const float, nb::ndim<2>, nb::c_contig> pairwise,
                nb::ndarray<const std::int32_t, nb::ndim<2>, nb::c_contig> neighbors,
                int iterations) {
    const std::size_t num_sites = unary.shape(0);
    const std::size_t num_labels = unary.shape(1);

    if (pairwise.shape(0) != num_labels || pairwise.shape(1) != num_labels) {
        throw nb::value_error("pairwise must have shape (num_labels, num_labels)");
    }
    if (neighbors.shape(1) != 2) {
        throw nb::value_error("neighbors must have shape (edge_count, 2)");
    }

    constexpr double cost_scale = 100.0;
    validate_cost_scale(unary, pairwise);

    try {
        GCoptimizationGeneralGraph gc(
            static_cast<int>(num_sites),
            static_cast<int>(num_labels));

        std::vector<std::int32_t> data(unary.size());
        for (std::size_t i = 0; i < unary.size(); ++i) {
            data[i] = static_cast<std::int32_t>(
                std::llround(unary.data()[i] * cost_scale));
        }
        gc.setDataCost(reinterpret_cast<int*>(data.data()));

        setup_metric_smooth_costs(gc, pairwise, cost_scale);

        for (std::size_t i = 0; i < neighbors.shape(0); ++i) {
            const int site0 = neighbors(i, 0);
            const int site1 = neighbors(i, 1);
            if (site0 < 0 || site1 < 0 ||
                site0 >= static_cast<int>(num_sites) ||
                site1 >= static_cast<int>(num_sites)) {
                throw nb::index_error("neighbor index outside the labelling");
            }
            gc.setNeighbors(site0, site1);
        }

        gc.expansion(iterations);

        std::int32_t* result = new std::int32_t[num_sites];
        for (std::size_t i = 0; i < num_sites; ++i) {
            result[i] = static_cast<std::int32_t>(gc.whatLabel(static_cast<int>(i)));
        }

        nb::capsule owner(result, [](void* pointer) noexcept {
            delete[] static_cast<std::int32_t*>(pointer);
        });
        return nb::ndarray<nb::numpy, std::int32_t, nb::ndim<1>, nb::c_contig>(
            result, {num_sites}, owner);
    } catch (GCException& error) {
        throw std::runtime_error(
            error.message != nullptr ? error.message : "GCoptimization failed");
    } catch (const std::exception& error) {
        throw std::runtime_error(error.what());
    }
}

nb::ndarray<nb::numpy, std::int32_t, nb::ndim<1>, nb::c_contig>
alpha_expansion_callback(
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig> unary,
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig> pairwise,
    nb::ndarray<const std::int32_t, nb::ndim<2>, nb::c_contig> neighbors,
    int iterations,
    nb::callable callback) {
    const std::size_t num_sites = unary.shape(0);
    const std::size_t num_labels = unary.shape(1);

    if (pairwise.shape(0) != num_labels || pairwise.shape(1) != num_labels) {
        throw nb::value_error("pairwise must have shape (num_labels, num_labels)");
    }
    if (neighbors.shape(1) != 2) {
        throw nb::value_error("neighbors must have shape (edge_count, 2)");
    }

    constexpr double cost_scale = 100.0;
    validate_cost_scale(unary, pairwise);

    try {
        GCoptimizationGeneralGraph gc(
            static_cast<int>(num_sites),
            static_cast<int>(num_labels));

        std::vector<std::int32_t> data(unary.size());
        for (std::size_t i = 0; i < unary.size(); ++i) {
            data[i] = static_cast<std::int32_t>(
                std::llround(unary.data()[i] * cost_scale));
        }
        gc.setDataCost(reinterpret_cast<int*>(data.data()));

        setup_metric_smooth_costs(gc, pairwise, cost_scale);

        for (std::size_t i = 0; i < neighbors.shape(0); ++i) {
            const int site0 = neighbors(i, 0);
            const int site1 = neighbors(i, 1);
            if (site0 < 0 || site1 < 0 ||
                site0 >= static_cast<int>(num_sites) ||
                site1 >= static_cast<int>(num_sites)) {
                throw nb::index_error("neighbor index outside the labelling");
            }
            gc.setNeighbors(site0, site1);
        }

        int pass = 0;
        while (iterations < 0 || pass < iterations) {
            bool changed_this_pass = false;
            for (int alpha = 0; alpha < static_cast<int>(num_labels); ++alpha) {
                const bool changed = gc.alpha_expansion(alpha);
                changed_this_pass = changed_this_pass || changed;
                const long long energy =
                    static_cast<long long>(gc.compute_energy());
                callback(pass, alpha, energy, changed);
            }
            ++pass;
            if (iterations < 0 && !changed_this_pass) {
                break;
            }
        }

        std::int32_t* result = new std::int32_t[num_sites];
        for (std::size_t i = 0; i < num_sites; ++i) {
            result[i] = static_cast<std::int32_t>(
                gc.whatLabel(static_cast<int>(i)));
        }

        nb::capsule owner(result, [](void* pointer) noexcept {
            delete[] static_cast<std::int32_t*>(pointer);
        });
        return nb::ndarray<nb::numpy, std::int32_t, nb::ndim<1>, nb::c_contig>(
            result, {num_sites}, owner);
    } catch (GCException& error) {
        throw std::runtime_error(
            error.message != nullptr ? error.message : "GCoptimization failed");
    } catch (const std::exception& error) {
        throw std::runtime_error(error.what());
    }
}

nb::ndarray<nb::numpy, std::int32_t, nb::ndim<1>, nb::c_contig>
alpha_expansion_capture(
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig> unary,
    nb::ndarray<const float, nb::ndim<2>, nb::c_contig> pairwise,
    nb::ndarray<const std::int32_t, nb::ndim<2>, nb::c_contig> neighbors,
    int iterations,
    nb::callable callback) {
    const std::size_t num_sites = unary.shape(0);
    const std::size_t num_labels = unary.shape(1);

    if (pairwise.shape(0) != num_labels || pairwise.shape(1) != num_labels) {
        throw nb::value_error("pairwise must have shape (num_labels, num_labels)");
    }
    if (neighbors.shape(1) != 2) {
        throw nb::value_error("neighbors must have shape (edge_count, 2)");
    }

    constexpr double cost_scale = 100.0;
    validate_cost_scale(unary, pairwise);
    try {
        GCoptimizationGeneralGraph gc(
            static_cast<int>(num_sites),
            static_cast<int>(num_labels));

        std::vector<std::int32_t> data(unary.size());
        for (std::size_t i = 0; i < unary.size(); ++i) {
            data[i] = static_cast<std::int32_t>(
                std::llround(unary.data()[i] * cost_scale));
        }
        gc.setDataCost(reinterpret_cast<int*>(data.data()));

        setup_metric_smooth_costs(gc, pairwise, cost_scale);

        for (std::size_t i = 0; i < neighbors.shape(0); ++i) {
            const int site0 = neighbors(i, 0);
            const int site1 = neighbors(i, 1);
            gc.setNeighbors(site0, site1);
        }

        int pass = 0;
        while (iterations < 0 || pass < iterations) {
            bool changed_this_pass = false;
            for (int alpha = 0; alpha < static_cast<int>(num_labels); ++alpha) {
                const bool changed = gc.alpha_expansion(alpha);
                changed_this_pass = changed_this_pass || changed;
                const long long energy =
                    static_cast<long long>(gc.compute_energy());

                std::int32_t* frame =
                    new std::int32_t[num_sites];
                for (std::size_t i = 0; i < num_sites; ++i) {
                    frame[i] = static_cast<std::int32_t>(
                        gc.whatLabel(static_cast<int>(i)));
                }
                nb::capsule frame_owner(frame, [](void* pointer) noexcept {
                    delete[] static_cast<std::int32_t*>(pointer);
                });
                nb::ndarray<nb::numpy, std::int32_t, nb::ndim<1>, nb::c_contig>
                    frame_array(frame, {num_sites}, frame_owner);
                callback(
                    pass,
                    alpha,
                    energy,
                    changed,
                    frame_array);
            }
            ++pass;
            if (iterations < 0 && !changed_this_pass) {
                break;
            }
        }

        std::int32_t* result = new std::int32_t[num_sites];
        for (std::size_t i = 0; i < num_sites; ++i) {
            result[i] = static_cast<std::int32_t>(
                gc.whatLabel(static_cast<int>(i)));
        }
        nb::capsule owner(result, [](void* pointer) noexcept {
            delete[] static_cast<std::int32_t*>(pointer);
        });
        return nb::ndarray<nb::numpy, std::int32_t, nb::ndim<1>, nb::c_contig>(
            result, {num_sites}, owner);
    } catch (GCException& error) {
        throw std::runtime_error(
            error.message != nullptr ? error.message : "GCoptimization failed");
    } catch (const std::exception& error) {
        throw std::runtime_error(error.what());
    }
}

nb::ndarray<nb::numpy, std::int32_t, nb::ndim<1>, nb::c_contig>
binary_cut(nb::ndarray<const double, nb::ndim<1>, nb::c_contig> cost0,
           nb::ndarray<const double, nb::ndim<1>, nb::c_contig> cost1,
           nb::ndarray<const std::int32_t, nb::ndim<2>, nb::c_contig> edges,
           nb::ndarray<const double, nb::ndim<1>, nb::c_contig> edge_weights,
           nb::object reverse_weights_object = nb::none()) {
    if (cost0.size() != cost1.size()) {
        throw nb::value_error("cost0 and cost1 must have the same length");
    }
    if (edges.shape(1) != 2) {
        throw nb::value_error("edges must have shape (edge_count, 2)");
    }
    if (edges.shape(0) != edge_weights.size()) {
        throw nb::value_error("edge_weights must have one value per edge");
    }
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> reverse_weights;
    if (!reverse_weights_object.is_none()) {
        reverse_weights = nb::cast<nb::ndarray<
            const double,
            nb::ndim<1>,
            nb::c_contig>>(reverse_weights_object);
        if (reverse_weights.size() != edge_weights.size()) {
            throw nb::value_error(
                "reverse_weights must have one value per edge");
        }
    }

    using GraphType = maxflowLib::Graph<double, double, double>;
    GraphType graph(static_cast<int>(cost0.size()),
                    static_cast<int>(edges.shape(0)));
    GraphType::node_id* nodes = new GraphType::node_id[cost0.size()];
    for (std::size_t i = 0; i < cost0.size(); ++i) {
        nodes[i] = graph.add_node();
        graph.add_tweights(nodes[i], cost1.data()[i], cost0.data()[i]);
    }
    for (std::size_t i = 0; i < edges.shape(0); ++i) {
        const int a = edges(i, 0);
        const int b = edges(i, 1);
        if (a < 0 || b < 0 ||
            a >= static_cast<int>(cost0.size()) ||
            b >= static_cast<int>(cost0.size())) {
            delete[] nodes;
            throw nb::index_error("edge index outside the binary graph");
        }
        const double reverse = reverse_weights_object.is_none()
                                   ? edge_weights.data()[i]
                                   : reverse_weights.data()[i];
        graph.add_edge(nodes[a], nodes[b],
                       edge_weights.data()[i], reverse);
    }

    graph.maxflow();
    std::int32_t* result = new std::int32_t[cost0.size()];
    for (std::size_t i = 0; i < cost0.size(); ++i) {
        result[i] = graph.what_segment(nodes[i], GraphType::SOURCE) ==
                            GraphType::SOURCE
                        ? 0
                        : 1;
    }
    delete[] nodes;

    nb::capsule owner(result, [](void* pointer) noexcept {
        delete[] static_cast<std::int32_t*>(pointer);
    });
    return nb::ndarray<nb::numpy, std::int32_t, nb::ndim<1>, nb::c_contig>(
        result, {cost0.size()}, owner);
}

NB_MODULE(_native, module) {
    module.def("alpha_expansion", &alpha_expansion,
               nb::arg("unary"), nb::arg("pairwise"),
               nb::arg("neighbors"), nb::arg("iterations") = -1);
    module.def("alpha_expansion_callback", &alpha_expansion_callback,
               nb::arg("unary"), nb::arg("pairwise"),
               nb::arg("neighbors"), nb::arg("iterations") = -1,
               nb::arg("callback"));
    module.def("alpha_expansion_capture", &alpha_expansion_capture,
               nb::arg("unary"), nb::arg("pairwise"),
               nb::arg("neighbors"), nb::arg("iterations") = -1,
               nb::arg("callback"));
    module.def("binary_cut", &binary_cut,
               nb::arg("cost0"), nb::arg("cost1"),
               nb::arg("edges"), nb::arg("edge_weights"),
               nb::arg("reverse_weights") = nb::none());
}
