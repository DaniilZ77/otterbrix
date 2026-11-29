#pragma once

#include "index_types.hpp"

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
#include <optional>
#include <unordered_map>
#include <vector>

namespace diskann {
    template<typename T, typename TagT, typename LabelT>
    class Index;
}

namespace services::index {

    struct diskann_candidate_t {
        int64_t row_id;
        float distance;
    };

    using diskann_cursor_id_t = uint64_t;

    class diskann_index_agent_t final : public actor_zeta::basic_actor<diskann_index_agent_t> {
        using session_id_t = components::session::session_id_t;
        using graph_t = diskann::Index<float, uint64_t, uint32_t>;

    public:
        template<typename T>
        using unique_future = actor_zeta::unique_future<T>;

        using agent_ptr_t = std::unique_ptr<diskann_index_agent_t, actor_zeta::pmr::deleter_t>;

        [[nodiscard]] static core::result_wrapper_t<agent_ptr_t> create(std::pmr::memory_resource* resource,
                                                                        components::catalog::oid_t table_oid,
                                                                        components::catalog::oid_t index_oid,
                                                                        uint32_t dimensions,
                                                                        size_t max_points,
                                                                        log_t& log);

        diskann_index_agent_t(std::pmr::memory_resource* resource,
                              components::catalog::oid_t table_oid,
                              components::catalog::oid_t index_oid,
                              uint32_t dimensions,
                              size_t max_points,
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
        unique_future<core::result_wrapper_t<diskann_cursor_id_t>>
        read_rows(session_id_t session, std::vector<float> query, uint32_t search_list_size, uint64_t txn_id);
        unique_future<core::result_wrapper_t<std::optional<diskann_candidate_t>>>
        next_row(session_id_t session, diskann_cursor_id_t cursor_id);
        unique_future<core::error_t> close_read(session_id_t session, diskann_cursor_id_t cursor_id);
        unique_future<core::error_t> force_flush(session_id_t session);

        using dispatch_traits = actor_zeta::dispatch_traits<&diskann_index_agent_t::drop,
                                                            &diskann_index_agent_t::clear,
                                                            &diskann_index_agent_t::stage_inserts,
                                                            &diskann_index_agent_t::stage_deletes,
                                                            &diskann_index_agent_t::commit_inserts,
                                                            &diskann_index_agent_t::commit_deletes,
                                                            &diskann_index_agent_t::revert_inserts,
                                                            &diskann_index_agent_t::revert_deletes,
                                                            &diskann_index_agent_t::read_rows,
                                                            &diskann_index_agent_t::force_flush,
                                                            &diskann_index_agent_t::next_row,
                                                            &diskann_index_agent_t::close_read>;

        auto make_type() const noexcept -> const char*;
        actor_zeta::behavior_t behavior(actor_zeta::mailbox::message* msg);

    private:
        log_t log_;
        components::catalog::oid_t table_oid_;
        components::catalog::oid_t index_oid_;
        uint32_t dimensions_;
        size_t max_points_;
        bool is_dropped_{false};
        std::unique_ptr<graph_t> graph_;
        using pending_txn_map_t = std::pmr::unordered_map<uint64_t, key_batch_t>;
        pending_txn_map_t pending_inserts_;
        pending_txn_map_t pending_deletes_;

        class search_cursor_t;
        struct cursor_state_t {
            session_id_t session;
            std::unique_ptr<search_cursor_t> iterator;
        };
        diskann_cursor_id_t next_cursor_id_{1};
        std::pmr::unordered_map<diskann_cursor_id_t, cursor_state_t> cursors_;
    };

    using diskann_index_agent_ptr = diskann_index_agent_t::agent_ptr_t;

} // namespace services::index
