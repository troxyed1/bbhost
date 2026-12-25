// The host's walk of the occlusion items (host/occlusion_count.h): a dump holds
// the samples of every query before it, whichever submission it lies in; an
// unmeasured draw, a query not available and, imprecise, any nonzero result
// read plainly visible; and a stream cut into submissions anywhere counts as it
// does whole.
#include "host/occlusion_count.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace {
int g_failed = 0;
void check_that(bool ok, const char* what, int line) {
    if (ok) return;
    if (++g_failed <= 40) std::printf("FAIL (line %d): %s\n", line, what);
}
#define CHECK(x) check_that((x), #x, __LINE__)
}  // namespace

int main(int argc, char** argv) {
    using namespace occlusion_count;
    // The shader's own figure for a draw not measured: compare mode wants the same total from both.
    {
        std::ifstream in(argc > 1 ? argv[1] : "");
        const std::string shader((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const std::string name = "const uint64_t kUnmeasured = ";
        const std::size_t at = shader.find(name);
        CHECK(at != std::string::npos);
        if (at != std::string::npos) CHECK(std::strtoull(shader.c_str() + at + name.size(), nullptr, 0) == kUnmeasured);
    }
    // Begin, a query, end: hidden (0), then 7 samples, then one never answered.
    {
        Totals t;
        Seen seen;
        const std::uint64_t results[] = {0, 1, 7, 1, 9, 0};
        std::uint64_t held[6] = {};
        const Item items[] = {{kItemDumpHeld, 0, 0, 0}, {kItemQuery, 0, 0, 0}, {kItemDumpHeld, 1, 0, 0},
                              {kItemDumpHeld, 2, 0, 0}, {kItemQuery, 1, 0, 0}, {kItemDumpHeld, 3, 0, 0},
                              {kItemDumpHeld, 4, 0, 0}, {kItemQuery, 2, 0, 0}, {kItemDumpHeld, 5, 0, 0}};
        CHECK(walk(t, items, 9, results, true, held, seen));
        CHECK(held[1] - held[0] == 0);
        CHECK(held[3] - held[2] == 7);
        CHECK(held[5] - held[4] == kUnmeasured);
        CHECK(seen.written == 6 && seen.not_ready == 1 && seen.unavailable == 1);
        CHECK(!t.bad && t.acc == 0);
    }
    // Not precise: a nonzero result is plainly visible, a zero stays hidden.
    {
        Totals t;
        Seen seen;
        const std::uint64_t results[] = {1, 1, 0, 1};
        std::uint64_t held[2] = {};
        const Item items[] = {{kItemQuery, 0, 0, 0}, {kItemDumpHeld, 0, 0, 0}, {kItemQuery, 1, 0, 0}, {kItemDumpHeld, 1, 0, 0}};
        CHECK(walk(t, items, 4, results, false, held, seen));
        CHECK(held[0] == kUnmeasured && held[1] == held[0]);
    }
    // What only the GPU can take is refused.
    {
        Totals t;
        Seen seen;
        const Item items[] = {{kItemPredicate, 0, 0, 0}};
        CHECK(!walk(t, items, 1, nullptr, true, nullptr, seen));
    }
    // Random streams: the counts against a plain sum, whole and cut anywhere.
    std::mt19937 rng(11);
    for (int round = 0; round < 2000; ++round) {
        const std::size_t n = 1 + rng() % 200;
        std::vector<Item> items;
        std::vector<std::uint64_t> results, want;
        std::uint64_t sum = 0;
        for (std::size_t k = 0; k < n; ++k) {
            const std::uint32_t r = rng() % 8;
            if (r < 3) {
                items.push_back({kItemDumpHeld, static_cast<std::uint32_t>(want.size()), 0, 0});
                want.push_back(sum);
            } else if (r == 3) {
                items.push_back({kItemUnmeasured, 0, 0, 0});
                sum += kUnmeasured;
            } else {
                const std::uint64_t samples = rng() % 3 ? rng() % 5000 : 0, available = rng() % 16 != 0;
                items.push_back({kItemQuery, static_cast<std::uint32_t>(results.size() / 2), 0, 0});
                results.push_back(samples);
                results.push_back(available);
                sum += available ? samples : kUnmeasured;
            }
        }
        results.resize(results.size() + 2);
        std::vector<std::uint64_t> whole(want.size() + 1), cut(want.size() + 1);
        Totals a, b;
        Seen sa, sb;
        CHECK(walk(a, items.data(), n, results.data(), true, whole.data(), sa));
        for (std::size_t at = 0; at < n;) {
            const std::size_t take = std::min<std::size_t>(n - at, 1 + rng() % 20);
            CHECK(walk(b, items.data() + at, take, results.data(), true, cut.data(), sb));
            at += take;
        }
        for (std::size_t k = 0; k < want.size(); ++k) CHECK(whole[k] == want[k] && cut[k] == want[k]);
        CHECK(a.total + a.acc == sum && b.total + b.acc == sum);
        CHECK(sa.not_ready == sb.not_ready && sa.unavailable == sb.unavailable && sa.written == want.size());
    }
    if (g_failed) {
        std::printf("%d checks failed\n", g_failed);
        return 1;
    }
    std::printf("occlusion count: all checks passed\n");
    return 0;
}
