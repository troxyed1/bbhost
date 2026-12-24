// host/steady_load.h: BBHOST_STEADY_LOAD's value, and a job's length finding
// its target from any start without ever leaving its bounds.
#include "host/steady_load.h"

#include <cstdint>
#include <cstdio>

static int g_failures = 0;
#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

int main() {
    using namespace steady_load;
    CHECK(groups_of(nullptr) == 0);
    CHECK(groups_of("") == 0);
    CHECK(groups_of("0") == 0);
    CHECK(groups_of("-3") == 0);
    CHECK(groups_of("off") == 0);
    CHECK(groups_of("128x") == 0);
    CHECK(groups_of("128") == 128);
    CHECK(!gated_of(nullptr) && !gated_of("") && gated_of("upscale"));
    CHECK(groups_of("999999") == kMaxGroups);

    // GPUs from very slow to very fast (ms a turn): within a fifth of the target in 20 jobs.
    for (double per_turn : {0.05, 0.004, 0.0004, 0.00001}) {
        std::uint32_t turns = kFirstTurns;
        for (int i = 0; i < 20; ++i) turns = next_turns(turns, turns * per_turn);
        CHECK(turns * per_turn > kTargetMs * 0.8 && turns * per_turn < kTargetMs * 1.2);
    }
    // One reading moves it by a factor of two at most, and the bounds hold.
    CHECK(next_turns(1000, 1000.0) == 500);
    CHECK(next_turns(1000, 0.001) == 2000);
    CHECK(next_turns(1000, 0.0) == 2000);
    CHECK(next_turns(kMinTurns, 1000.0) == kMinTurns);
    CHECK(next_turns(kMaxTurns, 0.001) == kMaxTurns);

    if (g_failures) return 1;
    std::printf("steady_load_test: ok\n");
    return 0;
}
