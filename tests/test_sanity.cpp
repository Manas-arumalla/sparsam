#include <gtest/gtest.h>

#include <string_view>

#include "sparsam/version.hpp"

TEST(Sanity, VersionMatchesProject) {
  // SPARSAM_VERSION comes from CMake's project(VERSION ...) in both the
  // library and this test — a broken plumbing path fails here.
  EXPECT_STREQ(sparsam::version(), SPARSAM_VERSION);
  EXPECT_FALSE(std::string_view(sparsam::version()).empty());
}
