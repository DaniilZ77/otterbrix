#include "diskann_optimize_scan.hpp"

#include <components/expressions/function_expression.hpp>
#include <components/expressions/sort_expression.hpp>
#include <components/logical_plan/node_aggregate.hpp>
#include <components/logical_plan/node_match.hpp>
#include <components/logical_plan/node_sort.hpp>

namespace components::planner::optimizer {

    namespace {
        namespace lp = components::logical_plan;
        namespace ce = components::expressions;

        const ce::sort_expression_t* knn_order(const lp::node_sort_t& sort) {
            if (!sort.read_cap().is_capped() || sort.expressions().size() != 1) {
                return nullptr;
            }
            const auto& expr = sort.expressions().front();
            if (!expr || expr->group() != ce::expression_group::sort) {
                return nullptr;
            }
            const auto* order = static_cast<const ce::sort_expression_t*>(expr.get());
            if (order->order() != ce::sort_order::asc || order->null_order() == ce::sort_null_order::nulls_first) {
                return nullptr;
            }
            return order;
        }

        void try_knn_scan(lp::node_aggregate_t& aggregate, const lp::index_facts_t& indexes) {
            const auto oid = aggregate.table_oid();
            if (oid == catalog::INVALID_OID || aggregate.is_distinct()) {
                return;
            }

            auto& children = aggregate.children();
            auto sort_it = children.end();
            lp::node_t* select = nullptr;
            bool has_filter = false;
            for (auto it = children.begin(); it != children.end(); ++it) {
                auto* child = it->get();
                if (!child) {
                    return;
                }
                switch (child->type()) {
                    case lp::node_type::sort_t:
                        sort_it = it;
                        break;
                    case lp::node_type::match_t:
                        has_filter = !child->expressions().empty();
                        break;
                    case lp::node_type::select_t:
                        select = child;
                        break;
                    case lp::node_type::limit_t:
                        break;
                    default:
                        return;
                }
            }
            if (sort_it == children.end()) {
                return;
            }

            const auto& sort = static_cast<const lp::node_sort_t&>(**sort_it);
            const auto* order = knn_order(sort);
            if (!order) {
                return;
            }
            const auto distance = ce::parse_array_distance(order->operand());
            if (!distance || !indexes.has_index_on(oid, distance->key, lp::index_type::diskann)) {
                return;
            }

            // Restore the SELECT expression before removing Sort and its temporary column.
            if (const auto index = order->projection_index()) {
                if (!select || *index >= select->expressions().size()) {
                    return;
                }
                select->expressions()[*index] = ce::as_expr(order->operand());
            }

            // DiskANN supplies approximate order. With WHERE, only matching rows count toward LIMIT.
            aggregate.set_read_cap(has_filter ? lp::row_cap_t::uncapped() : sort.read_cap());
            aggregate.set_index({lp::index_type::diskann, order->operand()});
            children.erase(sort_it);
        }
    } // namespace

    void diskann_optimize_scan(const lp::node_ptr& root, const lp::index_facts_t& indexes) {
        if (!root) {
            return;
        }
        if (root->type() == lp::node_type::aggregate_t) {
            try_knn_scan(static_cast<lp::node_aggregate_t&>(*root), indexes);
        }
        for (const auto& child : root->children()) {
            diskann_optimize_scan(child, indexes);
        }
    }

} // namespace components::planner::optimizer
