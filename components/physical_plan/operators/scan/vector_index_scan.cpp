#include "vector_index_scan.hpp"

#include <algorithm>
#include <components/vector/vector_builders.hpp>
#include <core/executor.hpp>
#include <cstdint>
#include <optional>
#include <services/disk/manager_disk.hpp>
#include <services/index/manager_index.hpp>
#include <utility>

namespace components::operators {

    namespace {
        core::result_wrapper_t<vector::vector_t> make_query_vector(std::pmr::memory_resource* resource,
                                                                   const vector::vector_t& parameter) {
            if (!parameter.is_null(0)) {
                return vector::make_constant_copy(resource, parameter);
            }

            // ORDER BY with a NULL query ties all rows. Use the origin only for index traversal.
            const auto& type = parameter.type();
            if (type.type() != types::logical_type::ARRAY || type.child_type().type() != types::logical_type::FLOAT) {
                return core::error_t{core::error_code_t::datatype_mismatch,
                                     std::pmr::string{"vector search expects an array of FLOAT values", resource}};
            }
            vector::vector_t query(resource, type, 1);
            const auto dimensions = type.extension_as<types::array_logical_type_extension>()->size();
            std::fill_n(query.entry().data<float>(), dimensions, 0.0f);
            return query;
        }
    } // namespace

    vector_index_scan::vector_index_scan(std::pmr::memory_resource* resource,
                                         log_t log,
                                         catalog::oid_t table_oid,
                                         const expressions::key_t& key,
                                         core::parameter_id_t query,
                                         logical_plan::index_type preferred_type,
                                         std::vector<size_t> projected_cols,
                                         std::pmr::vector<types::complex_logical_type> page_types,
                                         logical_plan::row_cap_t cap,
                                         vector_search_type search_type,
                                         core::parameter_id_t radius,
                                         bool inclusive)
        : read_only_operator_t(resource, log, operator_type::vector_index_scan)
        , table_oid_(table_oid)
        , preferred_type_(preferred_type)
        , key_(key, resource)
        , query_(query)
        , search_type_(search_type)
        , radius_(radius)
        , inclusive_(inclusive)
        , projected_cols_(std::move(projected_cols))
        , page_types_(std::move(page_types))
        , cap_(cap) {}

    std::pmr::vector<std::pmr::string> vector_index_scan::explain_details_impl() const {
        std::pmr::vector<std::pmr::string> details{resource_};
        if (preferred_type_ == logical_plan::index_type::diskann) {
            details.emplace_back("Index Type: DiskANN");
        }
        details.emplace_back(search_type_ == vector_search_type::knn ? "Search Type: kNN" : "Search Type: Range");
        details.emplace_back("Metric: L2");
        return details;
    }

    actor_zeta::unique_future<vector_index_scan::batch_result_t>
    vector_index_scan::next_batch(pipeline::context_t* ctx) {
        if (cursor_id_ != 0) {
            auto [_s, sf] = actor_zeta::otterbrix::send(ctx->index_address,
                                                        &services::index::manager_index_t::knn_search,
                                                        ctx->session,
                                                        cursor_id_,
                                                        table_oid_,
                                                        index::keys_base_storage_t{},
                                                        preferred_type_,
                                                        vector::vector_t{resource_, types::logical_type::NA},
                                                        uint64_t{0},
                                                        false);
            co_return co_await std::move(sf);
        }

        assert(!started_ && !holds_open_cursor());
        started_ = true;
        double radius = 0.0;
        if (search_type_ == vector_search_type::range) {
            if (ctx->parameters.is_null(query_) || ctx->parameters.is_null(radius_)) {
                co_return services::index::vector_search_batch_t{std::pmr::vector<int64_t>{resource_}};
            }
            const auto& bound = ctx->parameters.at(radius_);
            if (bound.type().type() != types::logical_type::DOUBLE) {
                co_return core::error_t{core::error_code_t::datatype_mismatch,
                                        std::pmr::string{"vector search radius must be DOUBLE", resource_}};
            }
            radius = bound.get_value<double>(0);
        }
        if (!ctx->index_address) {
            co_return core::error_t{core::error_code_t::internal_error,
                                    std::pmr::string{"vector search requires an index service", resource_}};
        }

        auto query = make_query_vector(resource_, ctx->parameters.at(query_));
        if (query.has_error()) {
            co_return query.error();
        }

        // Pin physical row ids before the first probe and until the last storage fetch.
        auto [_h, hf] = actor_zeta::otterbrix::send(ctx->disk_address,
                                                    &services::disk::manager_disk_t::storage_open_scan_hold,
                                                    ctx->session,
                                                    table_oid_);
        auto hold = co_await std::move(hf);
        if (hold.has_error()) {
            co_return hold.error();
        }
        hold_id_ = hold.value();
        const bool hides_own_deletes = ctx->txn.sees_commands_before == 0;
        if (search_type_ == vector_search_type::range) {
            auto [_s, sf] = actor_zeta::otterbrix::send(ctx->index_address,
                                                        &services::index::manager_index_t::range_search,
                                                        ctx->session,
                                                        table_oid_,
                                                        index::keys_base_storage_t{{key_}},
                                                        preferred_type_,
                                                        std::move(query.value()),
                                                        radius,
                                                        inclusive_,
                                                        ctx->txn.transaction_id,
                                                        hides_own_deletes);
            co_return co_await std::move(sf);
        }
        auto [_s, sf] = actor_zeta::otterbrix::send(ctx->index_address,
                                                    &services::index::manager_index_t::knn_search,
                                                    ctx->session,
                                                    cursor_id_,
                                                    table_oid_,
                                                    index::keys_base_storage_t{{key_}},
                                                    preferred_type_,
                                                    std::move(query.value()),
                                                    ctx->txn.transaction_id,
                                                    hides_own_deletes);
        co_return co_await std::move(sf);
    }

    actor_zeta::unique_future<core::error_t> vector_index_scan::fetch_rows(pipeline::context_t* ctx) {
        auto result = co_await next_batch(ctx);
        if (result.has_error()) {
            co_return result.error();
        }
        const auto& batch = result.value();
        cursor_id_ = batch.cursor_id;
        if (batch.row_ids.empty()) {
            co_return core::error_t::no_error();
        }
        auto [_f, ff] = actor_zeta::otterbrix::send(ctx->disk_address,
                                                    &services::disk::manager_disk_t::storage_fetch,
                                                    ctx->session,
                                                    table_oid_,
                                                    table::make_row_id_batch(resource_, batch.row_ids),
                                                    projected_cols_,
                                                    ctx->txn,
                                                    table::fetch_visibility_t::SNAPSHOT,
                                                    remaining_limit_,
                                                    batch.built_compact_epoch);
        auto rows = co_await std::move(ff);
        if (rows.has_error()) {
            co_return rows.error();
        }
        chunks_ = std::move(rows.value());
        if (remaining_limit_ > 0) {
            for (const auto& chunk : chunks_) {
                remaining_limit_ -= static_cast<int64_t>(chunk.size());
            }
        }
        position_ = 0;
        co_return core::error_t::no_error();
    }

    actor_zeta::unique_future<core::result_wrapper_t<std::optional<vector::data_chunk_t>>>
    vector_index_scan::source_next(pipeline::context_t* ctx) {
        // An entire batch may be invisible under MVCC and consume none of the cap.
        while (position_ == chunks_.size() && remaining_limit_ != 0 && (!started_ || cursor_id_ != 0)) {
            auto error = co_await fetch_rows(ctx);
            if (error.contains_error() || cursor_id_ == 0 || remaining_limit_ == 0) {
                co_await release_cursor(ctx);
            }
            if (error.contains_error()) {
                set_error(error);
                mark_failed();
                co_return error;
            }
        }
        if (position_ < chunks_.size()) {
            emitted_ = true;
            co_return std::move(chunks_[position_++]);
        }
        if (!emitted_) {
            emitted_ = true;
            co_return vector::data_chunk_t{resource_, page_types_, 0};
        }
        co_return std::nullopt;
    }

    actor_zeta::unique_future<void> vector_index_scan::release_cursor(pipeline::context_t* ctx) {
        if (const auto id = std::exchange(cursor_id_, uint64_t{0})) {
            auto [_i, ic] = actor_zeta::otterbrix::send(ctx->index_address,
                                                        &services::index::manager_index_t::close_vector_cursor,
                                                        ctx->session,
                                                        id);
            co_await std::move(ic);
        }
        if (const auto id = std::exchange(hold_id_, uint64_t{0})) {
            auto [_d, dc] = actor_zeta::otterbrix::send(ctx->disk_address,
                                                        &services::disk::manager_disk_t::storage_close_cursor,
                                                        ctx->session,
                                                        table_oid_,
                                                        id);
            co_await std::move(dc);
        }
    }

    void vector_index_scan::reset_pipeline_state() noexcept {
        remaining_limit_ = cap_.to_disk();
        started_ = false;
        emitted_ = false;
        chunks_.clear();
        position_ = 0;
    }

} // namespace components::operators
