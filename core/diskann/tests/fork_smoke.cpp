#ifdef __SSE__
#include <xmmintrin.h> // Upstream utils.h uses _mm_prefetch without this include.
#endif
#include <index.h>
#include <parameters.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <vector>

namespace {
using index_t = diskann::Index<float, uint64_t>;

bool distance_matches(float actual, float expected) {
    return std::abs(actual - expected) <= 1e-5f;
}

bool contains(index_t& index, const std::array<float, 8>& query, uint64_t wanted) {
    std::array<uint64_t, 8> tags{};
    std::array<float, 8> distances{};
    std::vector<float*> vectors;
    const auto found = index.search_with_tags(query.data(), tags.size(), 16, tags.data(), distances.data(), vectors);
    for (size_t i = 0; i < found; ++i) {
        if (tags[i] == wanted) {
            return true;
        }
    }
    return false;
}
} // namespace

int main() {
    try {
        auto write = std::make_shared<diskann::IndexWriteParameters>(
            diskann::IndexWriteParametersBuilder(24, 8).with_num_threads(1).build());
        auto search = std::make_shared<diskann::IndexSearchParams>(16, 1);
        index_t index(diskann::Metric::L2, 8, 16, write, search, 0, true, true);

        std::vector<float> data(16 * 8, 0.0f);
        std::vector<uint64_t> tags(16);
        for (size_t i = 0; i < tags.size(); ++i) {
            data[i * 8] = static_cast<float>(i * 10);
            tags[i] = static_cast<uint64_t>(i + 1);
        }
        index.build(data.data(), tags.size(), tags);
        if (index.enable_delete() != 0) {
            return 1;
        }

        {
            std::array<bool, 16> seen{};
            size_t count = 0;
            index_t::Iterator it(index, data.data(), 1);
            while (const auto result = it.next()) {
                const auto tag = result->tag;
                if (tag == 0 || tag > seen.size() || seen[tag - 1]) {
                    return 8;
                }
                // Only the first coordinate varies. DiskANN returns squared L2.
                const float delta = data[(tag - 1) * 8] - data[0];
                if (!distance_matches(result->distance, delta * delta)) {
                    std::cerr << "Unexpected distance for tag " << tag << ": " << result->distance << '\n';
                    return 14;
                }
                seen[tag - 1] = true;
                ++count;
            }
            if (count <= 1 || it.next().has_value()) {
                return 9;
            }
        }

        const std::array<float, 8> query_for_15{140.0f};
        if (!contains(index, query_for_15, 15)) {
            return 10;
        }
        {
            const std::array<float, 8> query_for_16{150.0f};
            index_t::Iterator it(index, query_for_16.data(), 16);
            const auto first = it.next();
            if (!first || first->tag != 16 || !distance_matches(first->distance, 0.0f) || index.lazy_delete(15) != 0) {
                return 11;
            }
            const auto second = it.next();
            if (!second || second->tag != 14 || !distance_matches(second->distance, 400.0f)) {
                std::cerr << "Expected tag 14 at squared distance 400 after deleting tag 15\n";
                return 15;
            }
            while (const auto item = it.next()) {
                if (item->tag == 15) {
                    return 12;
                }
            }
        }
        if (contains(index, query_for_15, 15) || index.lazy_delete(15) != -1) {
            return 13;
        }

        const std::array<float, 8> inserted{1000.0f, 1.0f};
        if (index.insert_point(inserted.data(), 100) != 0 ||
            index.get_max_points() <= 16 || !contains(index, inserted, 100)) {
            return 2;
        }
        if (index.inplace_delete(100) != 0 || contains(index, inserted, 100)) {
            return 3;
        }
        if (index.inplace_delete(100) == 0) {
            return 4;
        }
        for (size_t i = 0; i < 4; ++i) {
            std::array<float, 8> query{};
            query[0] = static_cast<float>(i * 10);
            if (!contains(index, query, tags[i]) || index.inplace_delete(tags[i]) != 0 ||
                contains(index, query, tags[i])) {
                return 7;
            }
        }
        const std::array<float, 8> zero{};
        bool zero_rejected = false;
        try {
            index.insert_point(zero.data(), 0);
        } catch (const diskann::ANNException&) {
            zero_rejected = true;
        }
        if (!zero_rejected) {
            return 5;
        }
        std::cout << "IP-DiskANN fork smoke passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 6;
    }
}
