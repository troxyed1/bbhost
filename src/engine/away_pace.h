#pragma once

#include <algorithm>

// The frame rate while the player is in another window, as a pure rule, which
// engine/frame_rate.cpp applies every frame and tests/away_pace_test.cpp
// checks.

namespace away_pace {

// 30 at most (BBHOST_AWAY_FPS=<n>, 30 to 960; 0: as with the window in front).
// Below 30 the game would run slow: its longest step is 1/30 s.
inline int rate(int asked) { return asked <= 0 ? 0 : std::clamp(asked, 30, 960); }

// The seconds a frame is held to: `target` as it is, or the away rate's where
// that is longer. None for a frame with no target (a loading screen, the
// game's own 30), nor under the Fixed timestep, whose frame moves the game by
// the rate chosen whatever it took: held longer it would be slow motion.
inline float target_s(float target, bool away, bool fixed_step, int away_fps) {
    if (!away || fixed_step || away_fps <= 0 || !(target > 0.0f)) return target;
    return std::max(target, 1.0f / static_cast<float>(away_fps));
}

}  // namespace away_pace
