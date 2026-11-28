#include "test_config.hpp"

#include <catch2/catch_approx.hpp>
#include <components/cursor/cursor.hpp>

using test_helpers::exec;

TEST_CASE("integration::cpp::array_distance") {
    auto config = test_helpers::make_test_config(integration_fixture_path("test_array_distance"));
    test_spaces space(config);
    auto* db = space.dispatcher();

    SECTION("Euclidean distance returns DOUBLE") {
        auto result = exec(db, "SELECT array_distance(ARRAY[0.0, 0.0], ARRAY[3.0, 4.0]);");
        REQUIRE(result->is_success());
        REQUIRE(result->size() == 1);
        auto distance = result->get<double>(0, 0);
        REQUIRE_FALSE(distance.has_error());
        CHECK(distance.value() == Catch::Approx(5.0));
    }

    SECTION("mixed FLOAT and DOUBLE arrays preserve DOUBLE precision") {
        auto result = exec(db, "SELECT array_distance(ARRAY[16777216::FLOAT], ARRAY[16777217.0]);");
        REQUIRE(result->is_success());
        REQUIRE(result->size() == 1);
        auto distance = result->get<double>(0, 0);
        REQUIRE_FALSE(distance.has_error());
        CHECK(distance.value() == Catch::Approx(1.0));
    }

    SECTION("different dimensions are rejected") {
        CHECK(exec(db, "SELECT array_distance(ARRAY[1.0], ARRAY[1.0, 2.0]);")->is_error());
    }
}

TEST_CASE("integration::cpp::array_distance uses DiskANN with a FLOAT array literal") {
    auto config = test_helpers::make_test_config(integration_fixture_path("test_array_distance_diskann"));
    test_spaces space(config);
    auto* db = space.dispatcher();
    REQUIRE(exec(db, "CREATE SCHEMA db;")->is_success());
    REQUIRE(exec(db, "CREATE TABLE db.docs (id BIGINT, v FLOAT[2]);")->is_success());
    REQUIRE(exec(db, "INSERT INTO db.docs VALUES (1, ARRAY[6.0, 8.0]), (2, ARRAY[3.0, 4.0]);")->is_success());
    REQUIRE(exec(db, "CREATE INDEX docs_v ON db.docs USING diskann (v);")->is_success());

    for (const std::string sql : {"SELECT id FROM db.docs ORDER BY array_distance(v, ARRAY[0::FLOAT, 0::FLOAT]) LIMIT 1;",
                                  "SELECT id FROM db.docs WHERE array_distance(v, ARRAY[0::FLOAT, 0::FLOAT]) <= 5.0;"}) {
        CAPTURE(sql);
        auto plan = exec(db, "EXPLAIN " + sql);
        REQUIRE(plan->is_success());
        std::string text;
        for (size_t row = 0; row < plan->size(); ++row) {
            auto line = plan->get<std::string_view>(0, row);
            REQUIRE_FALSE(line.has_error());
            text += line.value();
        }
        INFO(text);
        CHECK(text.find("Vector Index Scan") != std::string::npos);
        CHECK(text.find("Sort") == std::string::npos);

        auto result = exec(db, sql);
        REQUIRE(result->is_success());
        REQUIRE(result->size() == 1);
        auto id = result->get<int64_t>(0, 0);
        REQUIRE_FALSE(id.has_error());
        CHECK(id.value() == 2);
    }
}
