#pragma once

#include <components/expressions/compare_expression.hpp>
#include <components/logical_plan/node_create_index.hpp>
#include <components/logical_plan/node_limit.hpp>
#include <components/physical_plan/operators/operator.hpp>
#include <services/index/index_types.hpp>

#include <optional>

namespace components::operators {

    enum class vector_search_type : uint8_t
    {
        knn,
        range
    };

    // Range returns all matches in one reply. Only kNN can resume after an MVCC shortfall.
    class vector_index_scan final : public read_only_operator_t {
    public:
        vector_index_scan(std::pmr::memory_resource* resource,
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
                          bool inclusive);

        const expressions::key_t& key() const noexcept { return key_; }
        logical_plan::index_type preferred_index_type() const noexcept { return preferred_type_; }
        core::parameter_id_t query_parameter() const noexcept { return query_; }
        vector_search_type search_type() const noexcept { return search_type_; }
        core::parameter_id_t radius_parameter() const noexcept { return radius_; }
        bool inclusive() const noexcept { return inclusive_; }

        pipeline_role role() const noexcept override { return pipeline_role::source; }
        actor_zeta::unique_future<core::result_wrapper_t<std::optional<vector::data_chunk_t>>>
        source_next(pipeline::context_t* ctx) override;
        bool holds_open_cursor() const noexcept override { return cursor_id_ != 0 || hold_id_ != 0; }
        actor_zeta::unique_future<void> release_cursor(pipeline::context_t* ctx) override;
        void reset_pipeline_state() noexcept override;

    private:
        void explain_impl(const explain_sink& s) const override {
            explain_begin(s, table_oid_);
            s.end();
        }
        std::pmr::vector<std::pmr::string> explain_details_impl() const override;

        using batch_result_t = core::result_wrapper_t<services::index::vector_search_batch_t>;
        actor_zeta::unique_future<batch_result_t> next_batch(pipeline::context_t* ctx);
        actor_zeta::unique_future<core::error_t> fetch_rows(pipeline::context_t* ctx);

        const catalog::oid_t table_oid_;
        const logical_plan::index_type preferred_type_;
        const expressions::key_t key_;
        const core::parameter_id_t query_;
        const vector_search_type search_type_;
        const core::parameter_id_t radius_;
        const bool inclusive_;
        const std::vector<size_t> projected_cols_;
        const std::pmr::vector<types::complex_logical_type> page_types_;
        const logical_plan::row_cap_t cap_;
        int64_t remaining_limit_{cap_.to_disk()};

        uint64_t cursor_id_{0};
        uint64_t hold_id_{0};
        bool started_{false};
        bool emitted_{false};
        std::pmr::vector<vector::data_chunk_t> chunks_{resource_};
        size_t position_{0};
    };

} // namespace components::operators
