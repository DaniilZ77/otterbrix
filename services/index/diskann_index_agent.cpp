#include "diskann_index_agent.hpp"
#include "core/result_wrapper.hpp"
#include "log/log.hpp"
#include <actor-zeta/actor/dispatch.hpp>
#include <actor-zeta/actor/dispatch_traits.hpp>

namespace services::index {
    core::result_wrapper_t<diskann_index_agent_t::agent_ptr_t>
    diskann_index_agent_t::create(std::pmr::memory_resource* resource,
                                components::catalog::oid_t table_oid,
                                components::catalog::oid_t index_oid,
                                uint32_t dimensions,
                                size_t max_points,
                                log_t& log) {
        return actor_zeta::spawn<diskann_index_agent_t>(resource, table_oid, index_oid, dimensions, max_points, log);
    }

    diskann_index_agent_t::diskann_index_agent_t(std::pmr::memory_resource* resource,
                              components::catalog::oid_t table_oid,
                              components::catalog::oid_t index_oid,
                              uint32_t dimensions,
                              size_t max_points,
                              log_t& log)
        : actor_zeta::basic_actor<diskann_index_agent_t>(resource)
        , log_(log.clone())
        , table_oid_(table_oid)
        , index_oid_(index_oid)
        , dimensions_(dimensions)
        , max_points_(max_points) {
        trace(log_,
              "diskann_index_agent::create index_oid={} (table_oid={})",
              static_cast<unsigned>(index_oid),
              static_cast<unsigned>(table_oid));
    }

    diskann_index_agent_t::~diskann_index_agent_t() {
        trace(log_, "delete diskann_index_agent_t");
    }

    actor_zeta::behavior_t diskann_index_agent_t::behavior(actor_zeta::mailbox::message* msg) {
        switch (msg->command()) {
            case actor_zeta::msg_id<diskann_index_agent_t, &diskann_index_agent_t::drop>:
                co_await actor_zeta::dispatch(this, &diskann_index_agent_t::drop, msg);
                break;
            case actor_zeta::msg_id<diskann_index_agent_t, &diskann_index_agent_t::clear>:
                co_await actor_zeta::dispatch(this, &diskann_index_agent_t::clear, msg);
                break;
            case actor_zeta::msg_id<diskann_index_agent_t, &diskann_index_agent_t::stage_inserts>:
                co_await actor_zeta::dispatch(this, &diskann_index_agent_t::stage_inserts, msg);
                break;
            case actor_zeta::msg_id<diskann_index_agent_t, &diskann_index_agent_t::stage_deletes>:
                co_await actor_zeta::dispatch(this, &diskann_index_agent_t::stage_deletes, msg);
                break;
            case actor_zeta::msg_id<diskann_index_agent_t, &diskann_index_agent_t::commit_inserts>:
                co_await actor_zeta::dispatch(this, &diskann_index_agent_t::commit_inserts, msg);
                break;
            case actor_zeta::msg_id<diskann_index_agent_t, &diskann_index_agent_t::commit_deletes>:
                co_await actor_zeta::dispatch(this, &diskann_index_agent_t::commit_deletes, msg);
                break;
            case actor_zeta::msg_id<diskann_index_agent_t, &diskann_index_agent_t::revert_inserts>:
                co_await actor_zeta::dispatch(this, &diskann_index_agent_t::revert_inserts, msg);
                break;
            case actor_zeta::msg_id<diskann_index_agent_t, &diskann_index_agent_t::revert_deletes>:
                co_await actor_zeta::dispatch(this, &diskann_index_agent_t::revert_deletes, msg);
                break;
            case actor_zeta::msg_id<diskann_index_agent_t, &diskann_index_agent_t::next_row>:
                co_await actor_zeta::dispatch(this, &diskann_index_agent_t::next_row, msg);
                break;
            case actor_zeta::msg_id<diskann_index_agent_t, &diskann_index_agent_t::close_read>:
                co_await actor_zeta::dispatch(this, &diskann_index_agent_t::close_read, msg);
                break;
            case actor_zeta::msg_id<diskann_index_agent_t, &diskann_index_agent_t::read_rows>:
                co_await actor_zeta::dispatch(this, &diskann_index_agent_t::read_rows, msg);
                break;
            case actor_zeta::msg_id<diskann_index_agent_t, &diskann_index_agent_t::force_flush>:
                co_await actor_zeta::dispatch(this, &diskann_index_agent_t::force_flush, msg);
                break;
            default:
                break;
        }
    }

    auto diskann_index_agent_t::make_type() const noexcept -> const char* { return "diskann_index_agent"; }

    diskann_index_agent_t::unique_future<void> diskann_index_agent_t::drop(session_id_t session) {
        trace(log_, "diskann_index_agent_t::drop, session: {}", session.data());
        // TODO: drop graph
        pending_inserts_.clear();
        pending_deletes_.clear();
        is_dropped_ = true;
        co_return;
    }

    diskann_index_agent_t::unique_future<core::error_t> diskann_index_agent_t::clear(session_id_t session) {
        trace(log_, "diskann_index_agent_t::clear, session: {}", session.data());
        if (is_dropped_) {
            co_return core::error_t{
                core::error_code_t::internal_error,
                std::pmr::string{"diskann_index_agent_t::clear: the index has been dropped", resource()}};
        }
        // TODO: clear graph and return error
        pending_inserts_.erase(0);
        pending_deletes_.erase(0);
        co_return core::error_t::no_error();
    }

    diskann_index_agent_t::unique_future<core::error_t>
    diskann_index_agent_t::stage_inserts(session_id_t session, uint64_t txn_id, key_batch_t values) {
        trace(log_,
              "diskann_index_agent_t::stage_inserts: {}, txn_id: {}, session: {}",
              values.size(),
              txn_id,
              session.data());
        if (is_dropped_) {
            co_return core::error_t{
                core::error_code_t::internal_error,
                std::pmr::string{"diskann_index_agent_t::stage_inserts: the index has been dropped", resource()}};
        }
        append_key_batch(&pending_inserts_.try_emplace(txn_id, resource()).first->second, values, resource());
        co_return core::error_t::no_error();
    }

    diskann_index_agent_t::unique_future<core::error_t>
    diskann_index_agent_t::stage_deletes(session_id_t session, uint64_t txn_id, key_batch_t values) {
        trace(log_,
              "diskann_index_agent_t::stage_deletes: {}, txn_id: {}, session: {}",
              values.size(),
              txn_id,
              session.data());
        if (is_dropped_) {
            co_return core::error_t{
                core::error_code_t::internal_error,
                std::pmr::string{"diskann_index_agent_t::stage_deletes: the index has been dropped", resource()}};
        }
        append_key_batch(&pending_deletes_.try_emplace(txn_id, resource()).first->second, values, resource());
        co_return core::error_t::no_error();
    }

    diskann_index_agent_t::unique_future<core::error_t>
    diskann_index_agent_t::commit_inserts(session_id_t session, uint64_t txn_id, uint64_t commit_id) {
        trace(log_,
              "diskann_index_agent_t::commit_inserts, txn_id: {}, commit_id: {}, session: {}",
              txn_id,
              commit_id,
              session.data());
        if (is_dropped_) {
            co_return core::error_t{
                core::error_code_t::internal_error,
                std::pmr::string{"diskann_index_agent_t::commit_inserts: the index has been dropped", resource()}};
        }
        // TODO: not implemented
        co_return core::error_t::no_error();
    }

    diskann_index_agent_t::unique_future<core::error_t>
    diskann_index_agent_t::commit_deletes(session_id_t session, uint64_t txn_id, uint64_t commit_id) {
        trace(log_,
              "diskann_index_agent_t::commit_deletes, txn_id: {}, commit_id: {}, session: {}",
              txn_id,
              commit_id,
              session.data());
        if (is_dropped_) {
            co_return core::error_t{
                core::error_code_t::internal_error,
                std::pmr::string{"diskann_index_agent_t::commit_deletes: the index has been dropped", resource()}};
        }
        // TODO: not implemented
        co_return core::error_t::no_error();
    }

    diskann_index_agent_t::unique_future<core::error_t> diskann_index_agent_t::revert_inserts(session_id_t session,
                                                                                          uint64_t txn_id) {
        trace(log_, "diskann_index_agent_t::revert_inserts, txn_id: {}, session: {}", txn_id, session.data());
        if (is_dropped_) {
            co_return core::error_t{
                core::error_code_t::internal_error,
                std::pmr::string{"diskann_index_agent_t::revert_inserts: the index has been dropped", resource()}};
        }
        pending_inserts_.erase(txn_id);
        co_return core::error_t::no_error();
    }

    diskann_index_agent_t::unique_future<core::error_t> diskann_index_agent_t::revert_deletes(session_id_t session,
                                                                                          uint64_t txn_id) {
        trace(log_, "diskann_index_agent_t::revert_deletes, txn_id: {}, session: {}", txn_id, session.data());
        if (is_dropped_) {
            co_return core::error_t{
                core::error_code_t::internal_error,
                std::pmr::string{"diskann_index_agent_t::revert_deletes: the index has been dropped", resource()}};
        }
        pending_deletes_.erase(txn_id);
        co_return core::error_t::no_error();
    }

    diskann_index_agent_t::unique_future<core::result_wrapper_t<diskann_cursor_id_t>>
    diskann_index_agent_t::read_rows(session_id_t session,
                                    std::vector<float> query,
                                    uint32_t search_list_size,
                                    uint64_t txn_id) {
        trace(log_, "diskann_index_agent_t::read_rows, session: {}", session.data());
        if (is_dropped_) {
            co_return core::error_t{
                core::error_code_t::internal_error,
                std::pmr::string{"diskann_index_agent_t::read_rows: the index has been dropped", resource()}};
        }
        // TODO: not implemented
        co_return core::error_t::no_error();
    }

    diskann_index_agent_t::unique_future<core::result_wrapper_t<std::optional<diskann_candidate_t>>>
    diskann_index_agent_t::next_row(session_id_t session, diskann_cursor_id_t cursor_id) {
        trace(log_, "diskann_index_agent_t::next_row, session: {}", session.data());
        if (is_dropped_) {
            co_return core::error_t{
                core::error_code_t::internal_error,
                std::pmr::string{"diskann_index_agent_t::next_row: the index has been dropped", resource()}};
        }
        // TODO: not implemented
        co_return core::error_t::no_error();
    }
    
    diskann_index_agent_t::unique_future<core::error_t> diskann_index_agent_t::close_read(session_id_t session, diskann_cursor_id_t cursor_id) {
        trace(log_, "diskann_index_agent_t::next_row, session: {}", session.data());
        if (is_dropped_) {
            co_return core::error_t{
                core::error_code_t::internal_error,
                std::pmr::string{"diskann_index_agent_t::next_row: the index has been dropped", resource()}};
        }
        // TODO: not implemented
        co_return core::error_t::no_error();
    }

    diskann_index_agent_t::unique_future<core::error_t> diskann_index_agent_t::force_flush(session_id_t session) {
        trace(log_, "diskann_index_agent_t::force_flush, session: {}", session.data());
        if (is_dropped_) {
            co_return core::error_t::no_error();
        }
        // TODO: not implemented
        co_return core::error_t::no_error();
    }
}