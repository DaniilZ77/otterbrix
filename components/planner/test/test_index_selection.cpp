#include <catch2/catch_test_macros.hpp>

#include <components/expressions/cast_expression.hpp>
#include <components/expressions/compare_expression.hpp>
#include <components/expressions/function_expression.hpp>
#include <components/expressions/scalar_expression.hpp>
#include <components/expressions/sort_expression.hpp>
#include <components/logical_plan/index_facts.hpp>
#include <components/logical_plan/node_aggregate.hpp>
#include <components/logical_plan/node_match.hpp>
#include <components/logical_plan/node_select.hpp>
#include <components/logical_plan/node_sort.hpp>
#include <components/logical_plan/param_storage.hpp>
#include <components/physical_plan/operators/scan/index_scan.hpp>
#include <components/physical_plan/operators/scan/vector_index_scan.hpp>
#include <components/physical_plan_generator/impl/create_plan_aggregate.hpp>
#include <components/physical_plan_generator/impl/create_plan_match.hpp>
#include <components/planner/optimizer.hpp>
#include <components/planner/optimizer/rules/index_selection.hpp>
#include <components/vector/vector_builders.hpp>
#include <services/collection/context_storage.hpp>

#include <initializer_list>
#include <map>
#include <optional>

using namespace components::logical_plan;
using namespace components::expressions;
using key = components::expressions::key_t;

namespace {

    const qualified_name_t table_name{core::schema_t{"database"}, core::relname_t{"collection"}};

    void add_single_field_index(index_facts_t& facts,
                                std::pmr::memory_resource* resource,
                                components::catalog::oid_t table_oid,
                                const char* field,
                                index_type type) {
        auto& info = facts.index_info_slot(table_oid);
        keys_base_storage_t keys(resource);
        keys.push_back(key(resource, field));
        info.keys.push_back(keys);
        components::index::index_description_t desc{keys_base_storage_t(resource), type};
        desc.keys.push_back(key(resource, field));
        info.descriptions.push_back(std::move(desc));
    }

    node_match_ptr
    match_on(std::pmr::memory_resource* resource, components::catalog::oid_t table_oid, const expression_ptr& where) {
        auto node = make_node_match(resource, table_name, where);
        node->set_table_oid(table_oid);
        return node;
    }

    core::parameter_id_t a_parameter(std::pmr::memory_resource* resource, parameter_node_t& params) {
        return params.add_parameter(components::vector::make_scalar(resource, int64_t(42)),
                                    components::vector::parameter_kind::literal);
    }

    const resolved_table_metadata_t* resolved_table_of(components::catalog::oid_t oid) {
        static std::map<components::catalog::oid_t, resolved_table_metadata_t> tables;
        auto& table = tables[oid];
        if (table.columns.empty()) {
            table.table_oid = oid;
            for (std::int32_t position = 0; position < 8; ++position) {
                resolved_column_metadata_t column;
                column.attname = "c" + std::to_string(position);
                column.type = components::types::complex_logical_type{components::types::logical_type::BIGINT};
                column.attnum = position + 1;
                column.chunk_position = position;
                table.columns.push_back(std::move(column));
            }
        }
        return &table;
    }

    expression_ptr
    array_distance(std::pmr::memory_resource* resource, const param_storage& left, const param_storage& right) {
        std::pmr::vector<param_storage> args{resource};
        args.push_back(left);
        args.push_back(right);
        auto distance = make_function_expression(
            resource, function_qualified_name_t{core::function_name_t{"array_distance"}}, std::move(args));
        distance->set_pin({components::compute::array_distance_uid, 0});
        return distance;
    }

    struct vector_table_t {
        core::pmr::otterbrix_resource resource;
        const components::catalog::oid_t oid{789};
        index_facts_t facts{&resource};
        const key embedding{&resource, "embedding"};
        const core::parameter_id_t query{1};
        const core::parameter_id_t radius{2};
        const expression_ptr distance = array_distance(&resource, embedding, query);

        vector_table_t(std::initializer_list<index_type> indexes) {
            for (auto type : indexes) {
                add_single_field_index(facts, &resource, oid, "embedding", type);
            }
        }

        node_match_ptr match(compare_type op, const param_storage& left, const param_storage& right) {
            return match_on(&resource, oid, make_compare_expression(&resource, op, left, right));
        }

        node_match_ptr select_index(compare_type op, const param_storage& left, const param_storage& right) {
            auto node = match(op, left, right);
            components::planner::optimizer::select_indexes(node, facts);
            return node;
        }

        node_aggregate_ptr order_by_distance(sort_order direction, std::optional<size_t> projection_index = {}) {
            auto order = make_sort_expression(&resource, distance, direction);
            order->set_projection_index(projection_index);
            auto sort = make_node_sort(&resource, std::vector<expression_ptr>{order});
            sort->set_keep_computed_keys(projection_index.has_value());
            auto aggregate = make_node_aggregate(&resource, table_name);
            aggregate->set_table_oid(oid);
            aggregate->append_child(sort);
            return aggregate;
        }

        void optimize(const node_aggregate_ptr& aggregate) {
            components::planner::optimize(&resource, aggregate, nullptr, components::graph_execution_context{}, facts);
        }
    };

} // namespace

TEST_CASE("index_selection::a_strict_distance_upper_bound_uses_diskann") {
    vector_table_t table{index_type::diskann};
    auto match = table.select_index(compare_type::lt, table.distance, table.radius);

    REQUIRE(match->index().has_value());
    REQUIRE(match->index()->preferred_type == index_type::diskann);
    REQUIRE(match->index()->key_on_left);
    REQUIRE(match->index()->compare == compare_type::lt);
}

TEST_CASE("index_selection::an_inclusive_distance_bound_uses_diskann_over_an_ordered_index") {
    vector_table_t table{index_type::single, index_type::diskann};
    auto match = table.select_index(compare_type::lte, table.distance, table.radius);

    REQUIRE(match->index().has_value());
    REQUIRE(match->index()->preferred_type == index_type::diskann);
    REQUIRE(match->index()->compare == compare_type::lte);
}

TEST_CASE("index_selection::a_distance_on_the_right_uses_the_mirrored_bound") {
    vector_table_t table{index_type::diskann};
    auto match = table.select_index(compare_type::gt, table.radius, table.distance);

    REQUIRE(match->index().has_value());
    REQUIRE(match->index()->preferred_type == index_type::diskann);
    REQUIRE_FALSE(match->index()->key_on_left);
    REQUIRE(match->index()->compare == compare_type::lt);
}

TEST_CASE("index_selection::a_query_vector_on_the_left_finds_the_diskann_column") {
    vector_table_t table{index_type::diskann};
    auto distance = array_distance(&table.resource, table.query, table.embedding);
    auto match = table.select_index(compare_type::gte, table.radius, distance);

    REQUIRE(match->index().has_value());
    REQUIRE(match->index()->preferred_type == index_type::diskann);
    REQUIRE_FALSE(match->index()->key_on_left);
    REQUIRE(match->index()->compare == compare_type::lte);
}

TEST_CASE("index_selection::a_distance_lower_bound_does_not_use_diskann") {
    vector_table_t table{index_type::diskann};
    auto match = table.select_index(compare_type::gt, table.distance, table.radius);

    REQUIRE_FALSE(match->index().has_value());
}

TEST_CASE("index_selection::a_distance_bound_cannot_use_an_ordered_column_index") {
    vector_table_t table{index_type::single};
    auto match = table.select_index(compare_type::lt, table.distance, table.radius);

    REQUIRE_FALSE(match->index().has_value());
}

TEST_CASE("index_selection::distance_cast_to_integer_does_not_use_diskann") {
    vector_table_t table{index_type::diskann};
    const components::types::complex_logical_type target{components::types::logical_type::INTEGER};
    const expression_ptr cast =
        make_cast_expression(&table.resource, table.distance, target, {}, components::casts::cast_kind::cast);
    auto match = table.select_index(compare_type::lte, cast, table.radius);

    REQUIRE_FALSE(match->index().has_value());
}

TEST_CASE("diskann_optimize_scan::a_distance_limit_selects_knn_and_removes_the_sort") {
    vector_table_t table{index_type::diskann};
    auto aggregate = table.order_by_distance(sort_order::asc);
    auto limit = make_node_limit(&table.resource, limit_t{2, 3});
    aggregate->append_child(limit);
    table.optimize(aggregate);

    REQUIRE(aggregate->index().has_value());
    REQUIRE(aggregate->index()->preferred_type == index_type::diskann);
    REQUIRE(as_expr(aggregate->index()->operand) == table.distance);
    REQUIRE(aggregate->read_cap().rows() == 5);
    REQUIRE(aggregate->children().size() == 1);
    REQUIRE(aggregate->children().front() == limit);
}

TEST_CASE("diskann_optimize_scan::an_unlimited_distance_order_keeps_the_sort") {
    vector_table_t table{index_type::diskann};
    auto aggregate = table.order_by_distance(sort_order::asc);
    table.optimize(aggregate);

    REQUIRE_FALSE(aggregate->index().has_value());
    REQUIRE(aggregate->children().size() == 1);
    REQUIRE(aggregate->children().front()->type() == node_type::sort_t);
}

TEST_CASE("diskann_optimize_scan::descending_distance_keeps_the_sort") {
    vector_table_t table{index_type::diskann};
    auto aggregate = table.order_by_distance(sort_order::desc);
    aggregate->append_child(make_node_limit(&table.resource, limit_t{2}));
    table.optimize(aggregate);

    REQUIRE_FALSE(aggregate->index().has_value());
    REQUIRE(aggregate->children().size() == 2);
    REQUIRE(aggregate->children().front()->type() == node_type::sort_t);
}

TEST_CASE("diskann_optimize_scan::an_ordered_column_index_cannot_order_by_distance") {
    vector_table_t table{index_type::single};
    auto aggregate = table.order_by_distance(sort_order::asc);
    aggregate->append_child(make_node_limit(&table.resource, limit_t{2}));
    table.optimize(aggregate);

    REQUIRE_FALSE(aggregate->index().has_value());
    REQUIRE(aggregate->children().size() == 2);
    REQUIRE(aggregate->children().front()->type() == node_type::sort_t);
}

TEST_CASE("diskann_optimize_scan::removing_the_sort_restores_the_projected_distance") {
    vector_table_t table{index_type::diskann};
    table.distance->key() = key(&table.resource, "d");
    auto aggregate = table.order_by_distance(sort_order::asc, 1);
    auto projection = make_node_select(&table.resource);
    auto id = make_scalar_expression(&table.resource, scalar_type::get_field, key(&table.resource, "id"));
    projection->append_expression(id);
    projection->append_expression(
        make_scalar_expression(&table.resource, scalar_type::get_field, table.distance->key()));
    aggregate->append_child(projection);
    aggregate->append_child(make_node_limit(&table.resource, limit_t{2}));
    table.optimize(aggregate);

    REQUIRE(aggregate->index().has_value());
    REQUIRE(projection->expressions().size() == 2);
    REQUIRE(projection->expressions()[0] == id);
    REQUIRE(projection->expressions()[1] == table.distance);
}

TEST_CASE("diskann_optimize_scan::a_where_filter_leaves_the_knn_scan_uncapped") {
    vector_table_t table{index_type::diskann};
    auto aggregate = table.order_by_distance(sort_order::asc);
    aggregate->append_child(table.match(compare_type::lt, table.distance, table.radius));
    aggregate->append_child(make_node_limit(&table.resource, limit_t{2}));
    table.optimize(aggregate);

    REQUIRE(aggregate->index().has_value());
    REQUIRE(aggregate->index()->preferred_type == index_type::diskann);
    REQUIRE_FALSE(aggregate->read_cap().is_capped());
}

TEST_CASE("index_selection::an_equality_on_a_hashed_column_is_stamped") {
    auto resource = core::pmr::otterbrix_resource();
    auto params = make_parameter_node(&resource);
    constexpr auto oid = components::catalog::oid_t{777};
    index_facts_t facts(&resource);
    add_single_field_index(facts, &resource, oid, "age", index_type::hashed);

    auto match = match_on(
        &resource,
        oid,
        make_compare_expression(&resource, compare_type::eq, key(&resource, "age"), a_parameter(&resource, *params)));
    components::planner::optimizer::select_indexes(match, facts);

    REQUIRE(match->index().has_value());
    REQUIRE(match->index()->key_on_left);
    REQUIRE(match->index()->compare == compare_type::eq);
    REQUIRE(match->index()->preferred_type == index_type::hashed);
}

TEST_CASE("index_selection::a_range_on_an_ordered_column_is_stamped") {
    auto resource = core::pmr::otterbrix_resource();
    auto params = make_parameter_node(&resource);
    constexpr auto oid = components::catalog::oid_t{778};
    index_facts_t facts(&resource);
    add_single_field_index(facts, &resource, oid, "age", index_type::single);

    auto match = match_on(
        &resource,
        oid,
        make_compare_expression(&resource, compare_type::gte, key(&resource, "age"), a_parameter(&resource, *params)));
    components::planner::optimizer::select_indexes(match, facts);

    REQUIRE(match->index().has_value());
    REQUIRE(match->index()->compare == compare_type::gte);
    REQUIRE(match->index()->preferred_type == index_type::single);
}

TEST_CASE("index_selection::a_range_over_only_a_hashed_index_is_not_stamped") {
    auto resource = core::pmr::otterbrix_resource();
    auto params = make_parameter_node(&resource);
    constexpr auto oid = components::catalog::oid_t{779};
    index_facts_t facts(&resource);
    add_single_field_index(facts, &resource, oid, "age", index_type::hashed);

    auto match = match_on(
        &resource,
        oid,
        make_compare_expression(&resource, compare_type::gt, key(&resource, "age"), a_parameter(&resource, *params)));
    components::planner::optimizer::select_indexes(match, facts);

    REQUIRE_FALSE(match->index().has_value());
}

TEST_CASE("index_selection::a_column_equality_cannot_use_diskann") {
    vector_table_t table{index_type::diskann};
    auto match = table.select_index(compare_type::eq, table.embedding, table.query);

    REQUIRE_FALSE(match->index().has_value());
}

TEST_CASE("index_selection::a_column_equality_uses_a_scalar_index_alongside_diskann") {
    vector_table_t table{index_type::diskann, index_type::single};
    auto match = table.select_index(compare_type::eq, table.embedding, table.query);

    REQUIRE(match->index().has_value());
    REQUIRE(match->index()->compare == compare_type::eq);
    REQUIRE(match->index()->preferred_type == index_type::no_valid);
}

TEST_CASE("index_selection::a_column_range_cannot_use_hash_or_diskann") {
    vector_table_t table{index_type::hashed, index_type::diskann};
    auto match = table.select_index(compare_type::lt, table.embedding, table.query);

    REQUIRE_FALSE(match->index().has_value());
}

TEST_CASE("index_selection::a_column_range_uses_the_ordered_index_alongside_diskann") {
    vector_table_t table{index_type::hashed, index_type::diskann, index_type::single};
    auto match = table.select_index(compare_type::lt, table.embedding, table.query);

    REQUIRE(match->index().has_value());
    REQUIRE(match->index()->preferred_type == index_type::single);
}

TEST_CASE("index_selection::a_key_on_the_right_is_stamped_with_the_mirrored_compare") {
    auto resource = core::pmr::otterbrix_resource();
    auto params = make_parameter_node(&resource);
    constexpr auto oid = components::catalog::oid_t{780};
    index_facts_t facts(&resource);
    add_single_field_index(facts, &resource, oid, "age", index_type::single);

    auto match = match_on(
        &resource,
        oid,
        make_compare_expression(&resource, compare_type::lt, a_parameter(&resource, *params), key(&resource, "age")));
    components::planner::optimizer::select_indexes(match, facts);

    REQUIRE(match->index().has_value());
    REQUIRE_FALSE(match->index()->key_on_left);
    REQUIRE(match->index()->compare == compare_type::gt);
}

TEST_CASE("index_selection::a_conjunction_is_not_stamped") {
    auto resource = core::pmr::otterbrix_resource();
    auto params = make_parameter_node(&resource);
    constexpr auto oid = components::catalog::oid_t{781};
    index_facts_t facts(&resource);
    add_single_field_index(facts, &resource, oid, "age", index_type::single);

    auto both = make_compare_union_expression(&resource, compare_type::union_and);
    both->append_child(
        make_compare_expression(&resource, compare_type::gte, key(&resource, "age"), a_parameter(&resource, *params)));
    auto match = match_on(&resource, oid, both);
    components::planner::optimizer::select_indexes(match, facts);

    REQUIRE_FALSE(match->index().has_value());
}

TEST_CASE("index_selection::a_column_against_a_column_is_not_stamped") {
    auto resource = core::pmr::otterbrix_resource();
    constexpr auto oid = components::catalog::oid_t{782};
    index_facts_t facts(&resource);
    add_single_field_index(facts, &resource, oid, "age", index_type::hashed);

    auto match =
        match_on(&resource,
                 oid,
                 make_compare_expression(&resource, compare_type::eq, key(&resource, "age"), key(&resource, "other")));
    components::planner::optimizer::select_indexes(match, facts);

    REQUIRE_FALSE(match->index().has_value());
}

TEST_CASE("index_selection::an_unfoldable_compare_is_not_stamped") {
    auto resource = core::pmr::otterbrix_resource();
    auto params = make_parameter_node(&resource);
    constexpr auto oid = components::catalog::oid_t{783};
    index_facts_t facts(&resource);
    add_single_field_index(facts, &resource, oid, "age", index_type::hashed);

    auto compare =
        make_compare_expression(&resource, compare_type::eq, key(&resource, "age"), a_parameter(&resource, *params));
    compare->make_unfoldable();
    auto match = match_on(&resource, oid, compare);
    components::planner::optimizer::select_indexes(match, facts);

    REQUIRE_FALSE(match->index().has_value());
}

TEST_CASE("index_selection::another_tables_index_does_not_apply") {
    auto resource = core::pmr::otterbrix_resource();
    auto params = make_parameter_node(&resource);
    index_facts_t facts(&resource);
    add_single_field_index(facts, &resource, components::catalog::oid_t{784}, "age", index_type::hashed);

    auto match = match_on(
        &resource,
        components::catalog::oid_t{785},
        make_compare_expression(&resource, compare_type::eq, key(&resource, "age"), a_parameter(&resource, *params)));
    components::planner::optimizer::select_indexes(match, facts);

    REQUIRE_FALSE(match->index().has_value());
}

TEST_CASE("index_selection::optimize_stamps_a_where_under_its_block") {
    auto resource = core::pmr::otterbrix_resource();
    auto params = make_parameter_node(&resource);
    constexpr auto oid = components::catalog::oid_t{786};
    index_facts_t facts(&resource);
    add_single_field_index(facts, &resource, oid, "age", index_type::hashed);

    auto match = match_on(
        &resource,
        oid,
        make_compare_expression(&resource, compare_type::eq, key(&resource, "age"), a_parameter(&resource, *params)));
    auto aggregate = make_node_aggregate(&resource, table_name);
    aggregate->set_table_oid(oid);
    aggregate->append_child(match);
    auto out =
        components::planner::optimize(&resource, aggregate, params.get(), components::graph_execution_context{}, facts);

    REQUIRE(out == aggregate);
    REQUIRE(match->index().has_value());
}

TEST_CASE("index_selection::plan_generation_uses_a_diskann_range_scan") {
    vector_table_t table{};
    auto match = table.match(compare_type::lte, table.distance, table.radius);
    match->set_index({true, compare_type::lte, index_type::diskann});
    services::context_storage_t context(&table.resource, log_t{}, components::catalog::session_catalog_t{});
    context.known_oids.insert(table.oid);
    context.table_metadata[table.oid] = resolved_table_of(table.oid);

    auto planned = services::planner::impl::create_plan_match(context, match, row_cap_t::uncapped());
    REQUIRE_FALSE(planned.has_error());
    REQUIRE(planned.value()->type() == components::operators::operator_type::vector_index_scan);
    const auto& scan = static_cast<const components::operators::vector_index_scan&>(*planned.value());
    REQUIRE(scan.preferred_index_type() == index_type::diskann);
    REQUIRE(scan.search_type() == components::operators::vector_search_type::range);
    REQUIRE(scan.key() == table.embedding);
    REQUIRE(scan.query_parameter() == table.query);
    REQUIRE(scan.radius_parameter() == table.radius);
    REQUIRE(scan.inclusive());
}

TEST_CASE("index_selection::plan_generation_keeps_an_indexed_where_as_a_filter_over_knn") {
    vector_table_t table{};
    auto match = table.match(compare_type::eq, key(&table.resource, "c1"), core::parameter_id_t{3});
    match->set_index({true, compare_type::eq, index_type::hashed});
    auto aggregate = make_node_aggregate(&table.resource, table_name);
    aggregate->set_table_oid(table.oid);
    aggregate->set_index({index_type::diskann, table.distance});
    aggregate->append_child(match);

    services::context_storage_t context(&table.resource, log_t{}, components::catalog::session_catalog_t{});
    context.known_oids.insert(table.oid);
    context.table_metadata[table.oid] = resolved_table_of(table.oid);
    components::compute::function_registry_t registry(&table.resource);
    auto planned = services::planner::impl::create_plan_aggregate(context, registry, aggregate, limit_t::all());
    REQUIRE_FALSE(planned.has_error());
    REQUIRE(planned.value()->type() == components::operators::operator_type::match);
    const auto source = planned.value()->left();
    REQUIRE(source);
    REQUIRE(source->type() == components::operators::operator_type::vector_index_scan);
    const auto& scan = static_cast<const components::operators::vector_index_scan&>(*source);
    REQUIRE(scan.search_type() == components::operators::vector_search_type::knn);
    REQUIRE(scan.preferred_index_type() == index_type::diskann);
    REQUIRE(scan.key() == table.embedding);
    REQUIRE(scan.query_parameter() == table.query);
}

TEST_CASE("index_selection::plan_generation_reads_the_stamp") {
    auto resource = core::pmr::otterbrix_resource();
    auto params = make_parameter_node(&resource);
    constexpr auto oid = components::catalog::oid_t{787};
    services::context_storage_t context(&resource, log_t{}, components::catalog::session_catalog_t{});
    context.known_oids.insert(oid);
    context.table_metadata[oid] = resolved_table_of(oid);
    context.parameters = &params->parameters();

    auto match = match_on(
        &resource,
        oid,
        make_compare_expression(&resource, compare_type::lt, a_parameter(&resource, *params), key(&resource, "age")));
    match->set_index({false, compare_type::gt, index_type::single});

    auto planned = services::planner::impl::create_plan_match(context, match, row_cap_t::uncapped());
    REQUIRE_FALSE(planned.has_error());
    REQUIRE(planned.value()->type() == components::operators::operator_type::index_scan);
    const auto* scan = static_cast<const components::operators::index_scan*>(planned.value().get());
    REQUIRE(scan->compare_type() == compare_type::gt);
    REQUIRE(scan->preferred_index_type() == index_type::single);
}

TEST_CASE("index_selection::plan_generation_without_a_stamp_reads_no_index") {
    auto resource = core::pmr::otterbrix_resource();
    auto params = make_parameter_node(&resource);
    constexpr auto oid = components::catalog::oid_t{788};
    services::context_storage_t context(&resource, log_t{}, components::catalog::session_catalog_t{});
    context.known_oids.insert(oid);
    context.table_metadata[oid] = resolved_table_of(oid);
    context.parameters = &params->parameters();

    auto match = match_on(
        &resource,
        oid,
        make_compare_expression(&resource, compare_type::eq, key(&resource, "c0"), a_parameter(&resource, *params)));

    auto planned = services::planner::impl::create_plan_match(context, match, row_cap_t::uncapped());
    REQUIRE_FALSE(planned.has_error());
    REQUIRE(planned.value()->type() != components::operators::operator_type::index_scan);
}

TEST_CASE("index_selection::mirror_compare") {
    using components::planner::optimizer::mirror_compare;
    REQUIRE(mirror_compare(compare_type::lt) == compare_type::gt);
    REQUIRE(mirror_compare(compare_type::gt) == compare_type::lt);
    REQUIRE(mirror_compare(compare_type::lte) == compare_type::gte);
    REQUIRE(mirror_compare(compare_type::gte) == compare_type::lte);
    REQUIRE(mirror_compare(compare_type::eq) == compare_type::eq);
    REQUIRE(mirror_compare(compare_type::ne) == compare_type::ne);
}
