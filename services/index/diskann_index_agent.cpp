#include "diskann_index_agent.hpp"

// DiskANN's utils.h uses _mm_prefetch.
#include <xmmintrin.h>
#include <index.h>
#include <core/operations_helper.hpp>

#include <actor-zeta/actor/dispatch.hpp>
#include <actor-zeta/spawn.hpp>

#include <algorithm>
#include <cmath>
#include <optional>
#include <span>
#include <unordered_set>

namespace services::index {

    namespace {

        constexpr uint32_t diskann_search_list_size = 100;

        struct diskann_candidate_t {
            int64_t row_id;
            float distance;
        };

        bool within_radius(float squared_distance, double radius, bool inclusive) noexcept {
            const auto order = core::float_order(std::sqrt(static_cast<double>(squared_distance)), radius);
            return inclusive ? order <= 0 : order < 0;
        }

    } // namespace

    struct diskann_index_agent_t::diskann_cursor_t {
        graph_t::Iterator iterator;
        std::pmr::vector<diskann_candidate_t> pending_candidates;
        std::pmr::unordered_set<int64_t> deleted_ids;
        size_t pending_offset{0};
        std::optional<diskann_candidate_t> graph_candidate;

        diskann_cursor_t(graph_t& graph,
                         const diskann_point_t& query,
                         std::pmr::vector<diskann_candidate_t> pending,
                         std::pmr::unordered_set<int64_t> deleted);
        void advance_graph();
        std::optional<diskann_candidate_t> next();
        bool exhausted() const noexcept { return !graph_candidate && pending_offset == pending_candidates.size(); }
    };

    core::result_wrapper_t<diskann_index_agent_t::agent_ptr_t>
    diskann_index_agent_t::create(std::pmr::memory_resource* resource,
                                  components::catalog::oid_t table_oid,
                                  components::catalog::oid_t index_oid,
                                  uint64_t dimensions,
                                  log_t& log) {
        if (dimensions == 0) {
            return core::error_t{core::error_code_t::invalid_parameter,
                                 std::pmr::string{"DiskANN dimensions must be positive", resource}};
        }
        return actor_zeta::spawn<diskann_index_agent_t>(resource, table_oid, index_oid, dimensions, log);
    }

    diskann_index_agent_t::diskann_index_agent_t(std::pmr::memory_resource* resource,
                                                 components::catalog::oid_t table_oid,
                                                 components::catalog::oid_t index_oid,
                                                 uint64_t dimensions,
                                                 log_t& log)
        : actor_zeta::basic_actor<diskann_index_agent_t>(resource)
        , log_(log.clone())
        , table_oid_(table_oid)
        , index_oid_(index_oid)
        , dimensions_(dimensions)
        , cursors_(resource)
        , pending_inserts_(resource)
        , pending_deletes_(resource) {
        auto write = std::make_shared<diskann::IndexWriteParameters>(
            diskann::IndexWriteParametersBuilder(diskann_search_list_size, 32).with_num_threads(1).build());
        auto search = std::make_shared<diskann::IndexSearchParams>(16, 1);
        graph_ = std::make_unique<graph_t>(diskann::Metric::L2,
                                            dimensions_,
                                            components::vector::DEFAULT_VECTOR_CAPACITY,
                                            write,
                                            search,
                                            1,
                                            true,
                                            true);
        // Incremental inserts require the graph's single frozen entry point.
        const diskann_point_t origin(dimensions_, 0.0f, resource);
        graph_->set_start_points(origin.data(), origin.size());
        trace(log_,
              "diskann_index_agent::create index_oid={} (table_oid={})",
              static_cast<unsigned>(index_oid),
              static_cast<unsigned>(table_oid));
    }

    diskann_index_agent_t::~diskann_index_agent_t() { trace(log_, "delete diskann_index_agent_t"); }

    auto diskann_index_agent_t::make_type() const noexcept -> const char* { return "diskann_index_agent"; }

    void diskann_index_agent_t::insert_point(int64_t row_id, const diskann_point_t& point) {
        // DiskANN reserves tag 0; physical row ids start at 0.
        graph_->insert_point(point.data(), static_cast<uint64_t>(row_id) + 1);
    }

    void diskann_index_agent_t::remove_point(int64_t row_id) {
        graph_->lazy_delete(static_cast<uint64_t>(row_id) + 1);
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
            case actor_zeta::msg_id<diskann_index_agent_t, &diskann_index_agent_t::close_cursor>:
                co_await actor_zeta::dispatch(this, &diskann_index_agent_t::close_cursor, msg);
                break;
            case actor_zeta::msg_id<diskann_index_agent_t, &diskann_index_agent_t::force_flush>:
                co_await actor_zeta::dispatch(this, &diskann_index_agent_t::force_flush, msg);
                break;
            case actor_zeta::msg_id<diskann_index_agent_t, &diskann_index_agent_t::knn_search>:
                co_await actor_zeta::dispatch(this, &diskann_index_agent_t::knn_search, msg);
                break;
            case actor_zeta::msg_id<diskann_index_agent_t, &diskann_index_agent_t::range_search>:
                co_await actor_zeta::dispatch(this, &diskann_index_agent_t::range_search, msg);
                break;
            default:
                break;
        }
    }

    diskann_index_agent_t::unique_future<void> diskann_index_agent_t::drop(session_id_t session) {
        trace(log_, "diskann_index_agent_t::drop, session: {}", session.data());
        cursors_.clear();
        graph_.reset();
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
        cursors_.clear();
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
        using namespace components::types;
        for (const auto& [keys, count] : values.keys) {
            if (count == 0) {
                continue;
            }
            if (keys.type().type() != logical_type::ARRAY || keys.type().child_type().type() != logical_type::FLOAT) {
                co_return core::error_t{core::error_code_t::datatype_mismatch,
                                        std::pmr::string{"DiskANN expects an array of FLOAT values", resource()}};
            }
            const auto width = keys.type().extension_as<array_logical_type_extension>()->size();
            if (width != dimensions_) {
                co_return core::error_t{
                    core::error_code_t::invalid_parameter,
                    std::pmr::string{"DiskANN column dimension does not match the index", resource()}};
            }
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
        co_return publish_buckets(pending_inserts_, txn_id, [this](int64_t row_id, const diskann_point_t& point) {
            insert_point(row_id, point);
        });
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
        co_return publish_buckets(pending_deletes_, txn_id, [this](int64_t row_id, const diskann_point_t&) {
            remove_point(row_id);
        });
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

    diskann_index_agent_t::diskann_cursor_t::diskann_cursor_t(graph_t& graph,
                                                              const diskann_point_t& query,
                                                              std::pmr::vector<diskann_candidate_t> pending,
                                                              std::pmr::unordered_set<int64_t> deleted)
        : iterator(graph, query.data(), diskann_search_list_size)
        , pending_candidates(std::move(pending))
        , deleted_ids(std::move(deleted)) {
        advance_graph();
    }

    void diskann_index_agent_t::diskann_cursor_t::advance_graph() {
        graph_candidate.reset();
        while (const auto candidate = iterator.next()) {
            const auto row_id = static_cast<int64_t>(candidate->tag - 1);
            if (!deleted_ids.contains(row_id)) {
                graph_candidate = diskann_candidate_t{row_id, candidate->distance};
                return;
            }
        }
    }

    std::optional<diskann_candidate_t> diskann_index_agent_t::diskann_cursor_t::next() {
        if (pending_offset < pending_candidates.size() &&
            (!graph_candidate || pending_candidates[pending_offset].distance < graph_candidate->distance)) {
            return pending_candidates[pending_offset++];
        }
        auto candidate = graph_candidate;
        if (candidate) {
            advance_graph();
        }
        return candidate;
    }

    core::result_wrapper_t<diskann_point_t>
    diskann_index_agent_t::query_point_(const components::vector::vector_t& query) {
        if (is_dropped_) {
            return core::error_t{core::error_code_t::internal_error,
                                 std::pmr::string{"DiskANN index has been dropped", resource()}};
        }
        using namespace components::types;
        if (query.type().type() != logical_type::ARRAY || query.type().child_type().type() != logical_type::FLOAT) {
            return core::error_t{core::error_code_t::datatype_mismatch,
                                 std::pmr::string{"DiskANN expects an array of FLOAT values", resource()}};
        }
        const auto* array = query.type().extension_as<array_logical_type_extension>();
        if (array->size() != dimensions_) {
            return core::error_t{core::error_code_t::invalid_parameter,
                                 std::pmr::string{"DiskANN query dimension does not match the index", resource()}};
        }
        if (query.is_null(0)) {
            return core::error_t{core::error_code_t::invalid_parameter,
                                 std::pmr::string{"DiskANN query cannot be NULL", resource()}};
        }

        diskann_point_t query_point(resource());
        query_point.reserve(dimensions_);
        for (size_t i = 0; i < dimensions_; ++i) {
            const auto element = query.resolve_nested_element(0, std::span{&i, 1}, 0);
            if (element.is_null) {
                return core::error_t{core::error_code_t::invalid_parameter,
                                     std::pmr::string{"DiskANN coordinates cannot be NULL", resource()}};
            }
            query_point.push_back(element.leaf->get_value<float>(element.index));
        }

        return query_point;
    }

    core::result_wrapper_t<diskann_index_agent_t::diskann_cursor_t>
    diskann_index_agent_t::open_scan_(const diskann_point_t& query_point, uint64_t txn_id, bool hides_own_deletes) {
        std::pmr::unordered_set<int64_t> deleted_ids(resource());
        const auto drop_bucket = [&](uint64_t bucket_id) {
            if (auto it = pending_deletes_.find(bucket_id); it != pending_deletes_.end()) {
                deleted_ids.insert(it->second.ids.begin(), it->second.ids.end());
            }
        };
        drop_bucket(0);
        if (txn_id != 0 && hides_own_deletes) {
            drop_bucket(txn_id);
        }

        std::pmr::vector<diskann_candidate_t> pending(resource());
        const auto add_bucket = [&](uint64_t bucket_id) -> core::error_t {
            auto it = pending_inserts_.find(bucket_id);
            if (it == pending_inserts_.end()) {
                return core::error_t::no_error();
            }
            return for_each_point(it->second, [&](int64_t row_id, const diskann_point_t& point) {
                if (deleted_ids.contains(row_id)) {
                    return;
                }
                float distance = 0.0f;
                for (size_t i = 0; i < point.size(); ++i) {
                    const float diff = point[i] - query_point[i];
                    distance += diff * diff;
                }
                pending.push_back({row_id, distance});
            });
        };
        if (auto error = add_bucket(0); error.contains_error()) {
            return error;
        }
        if (txn_id != 0) {
            if (auto error = add_bucket(txn_id); error.contains_error()) {
                return error;
            }
        }
        std::ranges::sort(pending, {}, &diskann_candidate_t::distance);

        return diskann_cursor_t(*graph_, query_point, std::move(pending), std::move(deleted_ids));
    }

    diskann_index_agent_t::unique_future<core::result_wrapper_t<vector_search_batch_t>>
    diskann_index_agent_t::knn_search(session_id_t session,
                                      uint64_t cursor_id,
                                      components::vector::vector_t query,
                                      uint64_t txn_id,
                                      bool hides_own_deletes) {
        trace(log_, "diskann_index_agent_t::knn_search, session: {}", session.data());
        if (cursor_id != 0) {
            const auto it = cursors_.find(cursor_id);
            if (it == cursors_.end()) {
                co_return core::error_t{core::error_code_t::undefined_cursor,
                                        std::pmr::string{"DiskANN cursor not found", resource()}};
            }
            auto batch = advance_scan_(cursor_id, *it->second);
            if (batch.cursor_id == 0) {
                cursors_.erase(it);
            }
            co_return batch;
        }

        auto point = query_point_(query);
        if (point.has_error()) {
            co_return point.error();
        }
        auto scan = open_scan_(point.value(), txn_id, hides_own_deletes);
        if (scan.has_error()) {
            co_return scan.error();
        }
        cursor_id = next_cursor_id_++;
        auto batch = advance_scan_(cursor_id, scan.value());
        if (batch.cursor_id != 0) {
            cursors_.emplace(cursor_id, std::make_unique<diskann_cursor_t>(std::move(scan.value())));
        }
        co_return batch;
    }

    diskann_index_agent_t::unique_future<core::result_wrapper_t<vector_search_batch_t>>
    diskann_index_agent_t::range_search(session_id_t session,
                                        components::vector::vector_t query,
                                        double radius,
                                        bool inclusive,
                                        uint64_t txn_id,
                                        bool hides_own_deletes) {
        trace(log_, "diskann_index_agent_t::range_search, session: {}", session.data());
        auto point = query_point_(query);
        if (point.has_error()) {
            co_return point.error();
        }
        std::pmr::vector<int64_t> rows(resource());
        if (!within_radius(0.0f, radius, inclusive)) {
            co_return vector_search_batch_t{std::move(rows)};
        }
        auto scan = open_scan_(point.value(), txn_id, hides_own_deletes);
        if (scan.has_error()) {
            co_return scan.error();
        }
        while (const auto candidate = scan.value().next()) {
            if (!within_radius(candidate->distance, radius, inclusive)) {
                break;
            }
            rows.push_back(candidate->row_id);
        }
        co_return vector_search_batch_t{std::move(rows)};
    }

    vector_search_batch_t diskann_index_agent_t::advance_scan_(uint64_t cursor_id, diskann_cursor_t& cursor) {
        std::pmr::vector<int64_t> rows(resource());
        rows.reserve(components::vector::DEFAULT_VECTOR_CAPACITY);
        while (rows.size() < components::vector::DEFAULT_VECTOR_CAPACITY && !cursor.exhausted()) {
            rows.push_back(cursor.next()->row_id);
        }
        return vector_search_batch_t{std::move(rows), cursor.exhausted() ? 0 : cursor_id};
    }

    diskann_index_agent_t::unique_future<void> diskann_index_agent_t::close_cursor(session_id_t session,
                                                                                   uint64_t cursor_id) {
        trace(log_, "diskann_index_agent_t::close_cursor, session: {}", session.data());
        cursors_.erase(cursor_id);
        co_return;
    }

    diskann_index_agent_t::unique_future<core::error_t> diskann_index_agent_t::force_flush(session_id_t session) {
        trace(log_, "diskann_index_agent_t::force_flush, session: {}", session.data());
        co_return core::error_t::no_error();
    }

    core::error_t diskann_index_agent_t::for_each_point(const key_batch_t& bucket, auto&& on_point) {
        size_t offset = 0;
        for (const auto& [keys, rows] : bucket.keys) {
            const int64_t* ids = bucket.ids.data() + offset;
            offset += rows;

            for (size_t row = 0; row < rows; ++row) {
                if (keys.is_null(row)) {
                    continue;
                }
                diskann_point_t point(resource());
                point.reserve(dimensions_);
                for (size_t i = 0; i < dimensions_; ++i) {
                    const auto element = keys.resolve_nested_element(row, std::span{&i, 1}, 0);

                    if (element.is_null) {
                        return core::error_t{core::error_code_t::invalid_parameter,
                                             std::pmr::string{"DiskANN coordinates cannot be NULL", resource()}};
                    }
                    point.push_back(element.leaf->get_value<float>(element.index));
                }
                on_point(ids[row], point);
            }
        }
        return core::error_t::no_error();
    }

    template<typename ApplyFn>
    core::error_t diskann_index_agent_t::publish_buckets(pending_txn_map_t& buckets, uint64_t txn_id, ApplyFn&& apply) {
        const auto publish_one = [&](uint64_t bucket_id) -> core::error_t {
            auto it = buckets.find(bucket_id);
            if (it == buckets.end()) {
                return core::error_t::no_error();
            }
            RETURN_IF_ERROR(for_each_point(it->second, apply));
            buckets.erase(it);
            return core::error_t::no_error();
        };
        RETURN_IF_ERROR(publish_one(txn_id));
        if (txn_id != 0) {
            RETURN_IF_ERROR(publish_one(0));
        }
        return core::error_t::no_error();
    }
} // namespace services::index
