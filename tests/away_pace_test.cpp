// The frame rate while the player is in another window (engine/away_pace.h).
#include "engine/away_pace.h"

#include <cstdio>

namespace {
int g_fail = 0;
#define CHECK(c)                                                     \
    do {                                                             \
        if (!(c)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                \
        }                                                            \
    } while (0)
}  // namespace

int main() {
    using away_pace::rate;
    using away_pace::target_s;
    constexpr float k30 = 1.0f / 30.0f, k60 = 1.0f / 60.0f, k480 = 1.0f / 480.0f;
    CHECK(target_s(k480, false, false, 30) == k480);  // in front: as chosen
    CHECK(target_s(k480, true, false, 30) == k30);
    CHECK(target_s(k60, true, false, 30) == k30);
    CHECK(target_s(k480, true, false, 60) == k60);
    CHECK(target_s(0.1f, true, false, 30) == 0.1f);   // a slower rate of the player's own stays
    CHECK(target_s(0.0f, true, false, 30) == 0.0f);   // a loading screen waits for nothing
    CHECK(target_s(k480, true, true, 30) == k480);    // Fixed timestep: no slow motion
    CHECK(target_s(k480, true, false, 0) == k480);    // switched off
    CHECK(rate(0) == 0 && rate(-1) == 0 && rate(10) == 30 && rate(60) == 60 && rate(5000) == 960);
    if (g_fail) return 1;
    std::printf("away_pace_test: ok\n");
    return 0;
}
