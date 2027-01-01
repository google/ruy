/* Copyright 2019 Google LLC. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "ruy/allocator.h"

#include <cstddef>
#include <limits>
#include <vector>

#include "ruy/context.h"
#include "ruy/context_get_ctx.h"
#include "ruy/ctx.h"
#include "ruy/gtest_wrapper.h"
#include "ruy/matrix.h"
#include "ruy/mul_params.h"
#include "ruy/path.h"
#include "ruy/platform.h"
#include "ruy/ruy.h"
#include "ruy/strategy_controls.h"

extern "C" const char *__asan_default_options() {
  return "allocator_may_return_null=1";
}
extern "C" const char *__msan_default_options() {
  return "allocator_may_return_null=1";
}
extern "C" const char *__tsan_default_options() {
  return "allocator_may_return_null=1";
}

namespace ruy {

struct AllocatorTestPeer {
  static void TriggerConsolidationOom(Allocator *allocator) {
    // Put one 64-byte fallback block in fallback_blocks_, then inflate size_ so
    // FreeAll()'s SystemAlignedAlloc(new_size) requests ~PTRDIFF_MAX bytes and
    // deterministically fails (returning nullptr) without exhausting RAM.
    allocator->FreeAll();
    allocator->current_ = allocator->size_;
    allocator->AllocateBytes(64);
    allocator->size_ = std::numeric_limits<std::ptrdiff_t>::max() - 4096;
    allocator->FreeAll();
  }

  static void* ptr(const Allocator& allocator) { return allocator.ptr_; }
  static std::ptrdiff_t size(const Allocator& allocator) {
    return allocator.size_;
  }
  static std::ptrdiff_t current(const Allocator& allocator) {
    return allocator.current_;
  }
  static std::size_t fallback_block_count(const Allocator& allocator) {
    return allocator.fallback_blocks_.size();
  }
  static std::ptrdiff_t fallback_blocks_total_size(const Allocator& allocator) {
    return allocator.fallback_blocks_total_size_;
  }
};

namespace {

TEST(AllocatorTest, ReturnsValidMemory) {
  Allocator allocator;
  int *p;
  allocator.Allocate(1, &p);
  ASSERT_NE(p, nullptr);

  // If this is bogus memory, ASan will cause this test to fail.
  *p = 42;

  allocator.FreeAll();
}

TEST(AllocatorTest, NoLeak) {
  Allocator allocator;
  // Allocate and free some ridiculously large total amount of memory, so
  // that a leak will hopefully cause some sort of resource exhaustion.
  //
  // Despite the large number of allocations, this test is actually quite
  // fast, since our fast-path allocation logic is very fast.
  constexpr int kNumAllocations = 100 * 1024;
  constexpr int kAllocationSize = 1024 * 1024;
  for (int i = 0; i < kNumAllocations; i++) {
    char *p;
    allocator.Allocate(kAllocationSize, &p);
    allocator.FreeAll();
  }
}

TEST(AllocatorTest, IncreasingSizes) {
  Allocator allocator;
  // Allocate sizes that increase by small amounts across FreeAll calls.
  for (int i = 1; i < 100 * 1024; i++) {
    char *p;
    allocator.Allocate(i, &p);
    allocator.FreeAll();
  }
}

TEST(AllocatorTest, ManySmallAllocations) {
  Allocator allocator;
  // Allocate many small allocations between FreeAll calls.
  for (int i = 0; i < 10 * 1024; i += 100) {
    for (int j = 0; j < i; j++) {
      char *p;
      allocator.Allocate(1, &p);
    }
    allocator.FreeAll();
  }
}

TEST(AllocatorTest, DestructorHandlesMainBumpPtr) {
  // This is a white-box test.
  Allocator allocator;
  allocator.AllocateBytes(1);
  allocator.FreeAll();
  // After the call to FreeAll, the allocator will consolidate all of the memory
  // into the main bump-ptr allocator's block, which we then expect to be freed
  // in the destructor.
  //
  // We have no test assertions -- we primarily expect that this trigger a leak
  // checker and cause the test to fail.
}

TEST(AllocatorTest, DestructorHandlesFallbackBlocks) {
  // This is a white-box test.
  Allocator allocator;
  // Since we just created the allocator, this will allocate a fallback block,
  // which we then expect to be freed in the destructor.
  //
  // We have no test assertions -- we primarily expect that this trigger a leak
  // checker and cause the test to fail.
  allocator.AllocateBytes(1);
}

TEST(AllocatorTest, AvoidAliasing) {
  Allocator allocator;
  // Run twice with a FreeAll in between, just in case some future
  // change of internal logic makes that bug-prone.
  for (int repeat = 0; repeat < 2; repeat++) {
    for (int i = 1; i < 100; i++) {
      const void *to_avoid =
          reinterpret_cast<const void *>(0x1234567890123ull + 123 * i);
      void *ptr = allocator.AllocateBytesAvoidingAliasingWith(i * 10, to_avoid);
      auto unsigned_low_bits = [](const void *p) {
        return static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(p));
      };
      static constexpr int kMinPeriod = 1024;
      std::uint32_t unsigned_diff =
          (unsigned_low_bits(ptr) - unsigned_low_bits(to_avoid)) % kMinPeriod;
      std::uint32_t unsigned_diff_mod = unsigned_diff % kMinPeriod;
      ASSERT_TRUE(unsigned_diff_mod >= (kMinPeriod / 4) &&
                  unsigned_diff_mod <= 3 * (kMinPeriod / 4));
    }
    allocator.FreeAll();
  }
}

TEST(AllocatorTest, MulSurvivesConsolidationOom) {
  Context context;
  context.set_max_num_threads(1);
  alignas(1024) float lhs_data[125 * 4] = {};
  alignas(1024) float rhs_data[4 * 4] = {};
  float bias_data[125] = {};
  float dst_data[125 * 4] = {};
  for (int i = 0; i < 125; ++i) {
    lhs_data[i * 4] = 2.0f;
    bias_data[i] = 1.0f;
  }
  rhs_data[0] = 3.0f;

  Matrix<float> lhs;
  MakeSimpleLayout(125, 4, Order::kRowMajor, lhs.mutable_layout());
  lhs.set_data(lhs_data);
  Matrix<float> rhs;
  MakeSimpleLayout(4, 4, Order::kColMajor, rhs.mutable_layout());
  rhs.set_data(rhs_data);
  Matrix<float> dst;
  MakeSimpleLayout(125, 4, Order::kColMajor, dst.mutable_layout());
  dst.set_data(dst_data);
  MulParams<float, float> mul_params;
  mul_params.set_bias(bias_data);

  AllocatorTestPeer::TriggerConsolidationOom(
      get_ctx(&context)->GetMainAllocator());
  Mul<kAllPaths>(lhs, rhs, mul_params, &context, &dst);
  EXPECT_EQ(dst_data[0], 7.0f);
}

TEST(AllocatorTest, ReleaseMemoryFreshAndIdempotent) {
  Allocator allocator;
  EXPECT_EQ(AllocatorTestPeer::ptr(allocator), nullptr);
  EXPECT_EQ(AllocatorTestPeer::size(allocator), 0);
  EXPECT_EQ(AllocatorTestPeer::current(allocator), 0);
  EXPECT_EQ(AllocatorTestPeer::fallback_block_count(allocator), 0u);
  EXPECT_EQ(AllocatorTestPeer::fallback_blocks_total_size(allocator), 0);

  allocator.ReleaseMemory();
  allocator.ReleaseMemory();

  EXPECT_EQ(AllocatorTestPeer::ptr(allocator), nullptr);
  EXPECT_EQ(AllocatorTestPeer::size(allocator), 0);
  EXPECT_EQ(AllocatorTestPeer::current(allocator), 0);
  EXPECT_EQ(AllocatorTestPeer::fallback_block_count(allocator), 0u);
  EXPECT_EQ(AllocatorTestPeer::fallback_blocks_total_size(allocator), 0);
}

TEST(AllocatorTest, ReleaseMemoryFreesConsolidatedAndFallbackBlocks) {
  Allocator allocator;
  void* p1 = allocator.AllocateBytes(4096);
  ASSERT_NE(p1, nullptr);
  allocator.FreeAll();
  EXPECT_NE(AllocatorTestPeer::ptr(allocator), nullptr);
  EXPECT_GE(AllocatorTestPeer::size(allocator), 4096);

  // Also allocate a fallback block exceeding the consolidated buffer.
  void* p2 = allocator.AllocateBytes(8192);
  ASSERT_NE(p2, nullptr);
  EXPECT_EQ(AllocatorTestPeer::fallback_block_count(allocator), 1u);

  allocator.ReleaseMemory();
  EXPECT_EQ(AllocatorTestPeer::ptr(allocator), nullptr);
  EXPECT_EQ(AllocatorTestPeer::size(allocator), 0);
  EXPECT_EQ(AllocatorTestPeer::current(allocator), 0);
  EXPECT_EQ(AllocatorTestPeer::fallback_block_count(allocator), 0u);
  EXPECT_EQ(AllocatorTestPeer::fallback_blocks_total_size(allocator), 0);

  // Double-release is a clean no-op and subsequent allocations still work.
  allocator.ReleaseMemory();
  int* p3 = allocator.Allocate<int>(16);
  ASSERT_NE(p3, nullptr);
  p3[0] = 123;
  p3[15] = 456;
  EXPECT_EQ(p3[0], 123);
  EXPECT_EQ(p3[15], 456);
  allocator.FreeAll();
  EXPECT_NE(AllocatorTestPeer::ptr(allocator), nullptr);
  EXPECT_GT(AllocatorTestPeer::size(allocator), 0);
  allocator.ReleaseMemory();
  EXPECT_EQ(AllocatorTestPeer::ptr(allocator), nullptr);
  EXPECT_EQ(AllocatorTestPeer::size(allocator), 0);
}

TEST(AllocatorTest, ContextReleaseAllocatorMemoryMultiThreadedAndBitExact) {
  constexpr int kRows = 128;
  constexpr int kDepth = 128;
  constexpr int kCols = 128;
  constexpr int kNumThreads = 4;
#if RUY_PLATFORM_EMSCRIPTEN
  // GetTentativeThreadCount() forces single-threaded execution on Emscripten
  // (b/139927184), taking TrMul's simple loop which allocates exclusively from
  // main_allocator_ and leaves per-thread allocators empty.
  constexpr int kExpectedThreadCount = 0;
#else
  constexpr int kExpectedThreadCount = kNumThreads;
#endif

  std::vector<float> lhs_data(kRows * kDepth);
  std::vector<float> rhs_data(kDepth * kCols);
  for (int i = 0; i < kRows * kDepth; ++i) {
    lhs_data[i] = static_cast<float>((i % 17) - 8) * 0.25f;
  }
  for (int i = 0; i < kDepth * kCols; ++i) {
    rhs_data[i] = static_cast<float>((i % 13) - 6) * 0.5f;
  }

  Matrix<float> lhs;
  MakeSimpleLayout(kRows, kDepth, Order::kRowMajor, lhs.mutable_layout());
  lhs.set_data(lhs_data.data());
  Matrix<float> rhs;
  MakeSimpleLayout(kDepth, kCols, Order::kColMajor, rhs.mutable_layout());
  rhs.set_data(rhs_data.data());
  MulParams<float, float> mul_params;

  Context context;
  context.set_max_num_threads(kNumThreads);
  context.set_num_threads_strategy(NumThreadsStrategy::kForceMaxNumThreads);

  // Fresh context release is safe before any Mul or thread-resource creation.
  context.ReleaseAllocatorMemory();

  std::vector<float> dst_before(kRows * kCols, 0.0f);
  Matrix<float> dst1;
  MakeSimpleLayout(kRows, kCols, Order::kColMajor, dst1.mutable_layout());
  dst1.set_data(dst_before.data());

  Mul<kAllPaths>(lhs, rhs, mul_params, &context, &dst1);

  Ctx* ctx = get_ctx(&context);
  ASSERT_NE(ctx->GetMainAllocator(), nullptr);
  EXPECT_NE(AllocatorTestPeer::ptr(*ctx->GetMainAllocator()), nullptr);
  EXPECT_GT(AllocatorTestPeer::size(*ctx->GetMainAllocator()), 0);
  for (int t = 0; t < kExpectedThreadCount; ++t) {
    Allocator* thread_alloc = ctx->GetThreadSpecificAllocator(t);
    ASSERT_NE(thread_alloc, nullptr);
    EXPECT_NE(AllocatorTestPeer::ptr(*thread_alloc), nullptr);
    EXPECT_GT(AllocatorTestPeer::size(*thread_alloc), 0);
  }

  // Release main and all per-thread allocator buffers.
  context.ReleaseAllocatorMemory();
  EXPECT_EQ(AllocatorTestPeer::ptr(*ctx->GetMainAllocator()), nullptr);
  EXPECT_EQ(AllocatorTestPeer::size(*ctx->GetMainAllocator()), 0);
  for (int t = 0; t < kExpectedThreadCount; ++t) {
    Allocator* thread_alloc = ctx->GetThreadSpecificAllocator(t);
    EXPECT_EQ(AllocatorTestPeer::ptr(*thread_alloc), nullptr);
    EXPECT_EQ(AllocatorTestPeer::size(*thread_alloc), 0);
  }

  // Double-release is idempotent.
  context.ReleaseAllocatorMemory();

  // Subsequent Mul produces bit-exact results.
  std::vector<float> dst_after(kRows * kCols, 0.0f);
  Matrix<float> dst2;
  MakeSimpleLayout(kRows, kCols, Order::kColMajor, dst2.mutable_layout());
  dst2.set_data(dst_after.data());

  Mul<kAllPaths>(lhs, rhs, mul_params, &context, &dst2);
  EXPECT_EQ(dst_after, dst_before);

  context.ReleaseAllocatorMemory();
  EXPECT_EQ(AllocatorTestPeer::ptr(*ctx->GetMainAllocator()), nullptr);
  EXPECT_EQ(AllocatorTestPeer::size(*ctx->GetMainAllocator()), 0);
}

}  // namespace
}  // namespace ruy

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
