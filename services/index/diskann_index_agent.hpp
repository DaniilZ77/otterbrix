#pragma once

#include "index_types.hpp"
#include "index_agent_contract.hpp"

#include <core/result_wrapper.hpp>

#include <actor-zeta.hpp>
#include <actor-zeta/actor/actor_mixin.hpp>
#include <actor-zeta/actor/dispatch_traits.hpp>
#include <actor-zeta/detail/future.hpp>

#include <components/catalog/catalog_oids.hpp>
#include <components/log/log.hpp>
#include <components/session/session.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <memory_resource>
#include <unordered_map>
#include <vector>

namespace diskann {
    template<typename T, typename TagT, typename LabelT>
    class Index;
}

namespace services::index {
    using diskann_point_t = std::pmr::vector<float>;

    class diskann_index_agent_t final : public actor_zeta::basic_actor<diskann_index_agent_t> {
        using session_id_t = components::session::session_id_t;

    public:
        template<typename T>
        using unique_future = actor_zeta::unique_future<T>;

        using agent_ptr_t = std::unique_ptr<diskann_index_agent_t, actor_zeta::pmr::deleter_t>;

        [[nodiscard]] static core::result_wrapper_t<agent_ptr_t> create(std::pmr::memory_resource* resource,
                                                                        components::catalog::oid_t table_oid,
                                                                        components::catalog::oid_t index_oid,
                                                                        uint64_t dimensions,
                                                                        log_t& log);

        diskann_index_agent_t(std::pmr::memory_resource* resource,
                              components::catalog::oid_t table_oid,
                              components::catalog::oid_t index_oid,
                              uint64_t dimensions,
                              log_t& log);
        ~diskann_index_agent_t();

        [[nodiscard]] components::catalog::oid_t table_oid() const noexcept { return table_oid_; }
        [[nodiscard]] components::catalog::oid_t index_oid() const noexcept { return index_oid_; }

        unique_future<void> drop(session_id_t session);
        unique_future<core::error_t> clear(session_id_t session);
        unique_future<core::error_t> stage_inserts(session_id_t session, uint64_t txn_id, key_batch_t values);
        unique_future<core::error_t> stage_deletes(session_id_t session, uint64_t txn_id, key_batch_t values);
        unique_future<core::error_t> commit_inserts(session_id_t session, uint64_t txn_id, uint64_t commit_id);
        unique_future<core::error_t> commit_deletes(session_id_t session, uint64_t txn_id, uint64_t commit_id);
        unique_future<core::error_t> revert_inserts(session_id_t session, uint64_t txn_id);
        unique_future<core::error_t> revert_deletes(session_id_t session, uint64_t txn_id);
        unique_future<core::error_t> force_flush(session_id_t session);

        unique_future<core::result_wrapper_t<vector_search_batch_t>> knn_search(session_id_t session,
                                                                                uint64_t cursor_id,
                                                                                components::vector::vector_t query,
                                                                                uint64_t txn_id,
                                                                                bool hides_own_deletes);
        unique_future<core::result_wrapper_t<vector_search_batch_t>> range_search(session_id_t session,
                                                                                  components::vector::vector_t query,
                                                                                  double radius,
                                                                                  bool inclusive,
                                                                                  uint64_t txn_id,
                                                                                  bool hides_own_deletes);
        unique_future<void> close_cursor(session_id_t session, uint64_t cursor_id);

        static constexpr auto index_type_v = components::logical_plan::index_type::diskann;
        static constexpr bool supports_ordered_probe_v = false;

        using dispatch_traits = actor_zeta::implements<vector_index_agent_contract,
                                                       &diskann_index_agent_t::drop,
                                                       &diskann_index_agent_t::clear,
                                                       &diskann_index_agent_t::stage_inserts,
                                                       &diskann_index_agent_t::stage_deletes,
                                                       &diskann_index_agent_t::commit_inserts,
                                                       &diskann_index_agent_t::commit_deletes,
                                                       &diskann_index_agent_t::revert_inserts,
                                                       &diskann_index_agent_t::revert_deletes,
                                                       &diskann_index_agent_t::force_flush,
                                                       &diskann_index_agent_t::knn_search,
                                                       &diskann_index_agent_t::range_search,
                                                       &diskann_index_agent_t::close_cursor>;

        auto make_type() const noexcept -> const char*;
        actor_zeta::behavior_t behavior(actor_zeta::mailbox::message* msg);

    private:
        using graph_t = diskann::Index<float, uint64_t, uint32_t>;
        struct diskann_cursor_t;

        core::result_wrapper_t<diskann_point_t> query_point_(const components::vector::vector_t& query);
        core::result_wrapper_t<diskann_cursor_t>
        open_scan_(const diskann_point_t& query_point, uint64_t txn_id, bool hides_own_deletes);
        vector_search_batch_t advance_scan_(uint64_t cursor_id, diskann_cursor_t& cursor);

        void insert_point(int64_t row_id, const diskann_point_t& point);
        void remove_point(int64_t row_id);
        core::error_t for_each_point(const key_batch_t& bucket, auto&& on_point);

        log_t log_;
        components::catalog::oid_t table_oid_;
        components::catalog::oid_t index_oid_;
        const uint64_t dimensions_;
        bool is_dropped_{false};
        std::unique_ptr<graph_t> graph_;
        std::pmr::unordered_map<uint64_t, std::unique_ptr<diskann_cursor_t>> cursors_;
        uint64_t next_cursor_id_{1};

        using pending_txn_map_t = std::pmr::unordered_map<uint64_t, key_batch_t>;
        pending_txn_map_t pending_inserts_;
        pending_txn_map_t pending_deletes_;

        template<typename ApplyFn>
        core::error_t publish_buckets(pending_txn_map_t& buckets, uint64_t txn_id, ApplyFn&& apply);
    };

    static_assert(vector_index_agent_impl<diskann_index_agent_t>,
                  "diskann_index_agent_t does not satisfy the vector index agent contract");

    using diskann_index_agent_ptr = diskann_index_agent_t::agent_ptr_t;

} // namespace services::index
