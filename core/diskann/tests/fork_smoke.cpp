#include <xmmintrin.h> // Upstream utils.h uses _mm_prefetch without this include.
#include <index.h>
#include <parameters.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <vector>

namespace {
using index_t = diskann::Index<float, uint64_t>;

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
            for (index_t::Iterator it(index, data.data(), 1); it.has_value(); ++it) {
                const auto tag = *it;
                if (tag == 0 || tag > seen.size() || seen[tag - 1]) {
                    return 8;
                }
                seen[tag - 1] = true;
                ++count;
            }
            if (count <= 1) {
                return 9;
            }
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
