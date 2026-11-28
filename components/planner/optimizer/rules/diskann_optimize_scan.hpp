#pragma once

#include <components/logical_plan/index_facts.hpp>
#include <components/logical_plan/node.hpp>

namespace components::planner::optimizer {

    void diskann_optimize_scan(const logical_plan::node_ptr& root, const logical_plan::index_facts_t& indexes);

} // namespace components::planner::optimizer
