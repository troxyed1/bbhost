// The turn away from a wall (decomp/camera/follow_camera.cpp, P17) goes as far
// in a second at every frame rate as at the game's own 30: its start, its
// degree's floor, its growth, its limit and its fade are per-frame in the
// game's code. Our step alone: no eboot. The few things it reads and calls of
// the game stand in memory of the test's own at the addresses they have in the
// game.
#include "decomp/decomp.h"
#include "engine/camera_target.h"
#include "engine/frame_rate_step.h"
#include "engine/mouse_camera.h"
#include "engine/mouse_camera_step.h"
#include "engine/mouse_camera_stubs.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <sys/mman.h>

void follow_cam_update(std::uint8_t* cam, std::uint8_t* chr, void* world, float dt);
// The step's other references into bbhost, which the test does not run.
std::uint64_t g_decomp_slide = 0x400000;
void decomp_add(const DecompFunction&) {}
void mouse_camera_compare_begin() { mouse_camera::begin_update(); }

namespace {

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

int g_failed = 0;
void check(bool ok, const char* what) {
    std::printf("%s: %s\n", ok ? "ok" : "FAILED", what);
    if (!ok) ++g_failed;
}

template <class T>
void put(u8* p, std::size_t at, T v) {
    std::memcpy(p + at, &v, sizeof v);
}
float get(const u8* p, std::size_t at) {
    float v;
    std::memcpy(&v, p + at, 4);
    return v;
}
void put3(u8* p, std::size_t at, float x, float y, float z, float w) {
    put(p, at, x);
    put(p, at + 4, y);
    put(p, at + 8, z);
    put(p, at + 12, w);
}

// ---- the game's part --------------------------------------------------------

float host_fsin(u32 quadrant, u32, float x) { return (quadrant & 1) ? std::cos(x) : std::sin(x); }
float host_atan2f(float y, float x) { return std::atan2(y, x); }
float host_tanf(float x) { return std::tan(x); }
void quat_from_axis_angle(float* out, const float*, float) { std::memset(out, 0, 16); }
// The character never turns here: the matrix is its position alone.
void matrix_from_transform(const float* transform, float* m) {
    std::memset(m, 0, 64);
    m[0] = m[5] = m[10] = 1.0f;
    std::memcpy(m + 12, transform, 16);
}
// A wall on one side while g_wall: of the step's two side probes, the first hits.
int g_casts = 0;
bool g_wall = false;
bool side_wall(void*, u32, const float*, const float*, float* hit, float*, float, float* fraction) {
    if (hit) return false;  // the camera's own collision
    *fraction = 0.5f;
    return g_casts++ % 2 == 0 && g_wall;
}

u8* at(u64 bn) { return reinterpret_cast<u8*>(static_cast<std::uintptr_t>(bn)); }
template <class F>
void stub(u64 bn, F* f) {
    u8* p = at(bn);  // jmp [rip+0]
    p[0] = 0xff;
    p[1] = 0x25;
    std::memset(p + 2, 0, 4);
    put(p, 6, reinterpret_cast<u64>(f));
}

alignas(16) u8 g_gsm[0x20], g_repo[0xa00], g_chr[0x400], g_ctrl[0x300], g_box[0x80], g_physics[0x400], g_pad[0x80];

bool make_game() {
    constexpr u64 lo = 0x400000, hi = 0x5a00000;
    void* p = mmap(at(lo), hi - lo, PROT_READ | PROT_WRITE | PROT_EXEC,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
    if (p != at(lo)) return false;
    stub(0x2fbe518, &host_fsin);
    stub(0x2fbe648, &host_tanf);
    stub(0x2fbe698, &host_atan2f);
    stub(0x848e80, &quat_from_axis_angle);
    stub(0x83d4d0, &matrix_from_transform);
    stub(0x1c090e0, &side_wall);
    put(at(0x5956678), 0, &g_gsm[0]);
    put(at(0x5940340), 0, &g_repo[0]);  // no LockCamParam in it: the camera keeps its values
    put(at(0x4d25e68), 0, 0.1f);
    put(at(0x4d25e94), 0, 1.0f / 30.0f);
    at(0x5527a94)[0] = 1;  // steers around walls
    at(0x183dcfe)[0] = 1;  // and is armed while neither probe hits
    put(g_chr, 0x58, &g_ctrl[0]);
    put(g_chr, 0x3b0, &g_box[0]);
    put(g_box, 0x68, &g_physics[0]);
    put(g_ctrl, 0x80, &g_pad[0]);
    g_physics[0x326] = 1;  // turns about Y alone
    return true;
}

// ---- a camera ---------------------------------------------------------------

constexpr float kDistance = 4.0f;
constexpr std::size_t kYaw = 0x144;

struct Camera {
    alignas(16) u8 b[0x350]{};

    // Behind the character, looking along +Z, at rest.
    Camera() {
        put3(b, 0x10, 1, 0, 0, 0);
        put3(b, 0x20, 0, 1, 0, 0);
        put3(b, 0x30, 0, 0, 1, 0);
        for (std::size_t p : {0x40u, 0xe0u, 0xf0u, 0x100u}) put3(b, p, 0, 0, -kDistance, 1);
        for (std::size_t p : {0x90u, 0xa0u, 0xb0u, 0xc0u, 0xd0u}) put3(b, p, 0, 0, 0, 1);
        put(b, 0x50, 0.75f);
        for (std::size_t p : {0x180u, 0x184u, 0x188u}) put(b, p, kDistance);
        put(b, 0x18c, 0.2f);
        for (std::size_t p : {0x198u, 0x19cu, 0x1a0u}) put(b, p, 0.4f);           // the chases' weights a frame
        put(b, 0x1a4, 0.3f);
        put(b, 0x1a8, 0.9f);
        for (std::size_t p : {0x1acu, 0x1b0u, 0x1b4u, 0x1b8u, 0x1c4u, 0x1c8u, 0x1ccu}) put(b, p, 0.2f);
        put(b, 0x1d8, 0.2f);
        put(b, 0x1dc, 0.2f);
        put(b, 0x1e0, 0.2f);
        put(b, 0x1e4, 0.5f);
        put(b, 0x1e8, 0.5f);
        put(b, 0x1ec, 1.2f);
        put(b, 0x1f0, -1.2f);
        put(b, 0x1f4, 1.2f);
        put(b, 0x1f8, -1.2f);
        put(b, 0x200, 1.0f);
        for (std::size_t p = 0x204; p <= 0x230; p += 4) put(b, p, 2.0f);
        put(b, 0x240, 0.2f);
        put(b, 0x268, 1.0f);
        put(b, 0x29c, 3.0f);
        put(b, 0x2a4, 3.0f);
        put(b, 0x2b0, 3.0f);
        put(b, 0x2b8, 0.5f);
        put(b, 0x2bc, 3.0f);
        put(b, 0x2c0, 0.2f);
        put(b, 0x2c4, 0.3f);
        for (std::size_t p : {0x320u, 0x324u, 0x328u}) put(b, p, -1);
        b[0x334] = 1;
    }
    void step(float dt, void* world) {
        put3(g_physics, 0x1e0, 0, 0, 0, 1);
        std::memset(g_gsm, 0xff, sizeof g_gsm);
        g_casts = 0;
        follow_cam_update(b, g_chr, world, dt);
    }
    float yaw() const { return get(b, kYaw); }
};

// How far the camera has turned, by time: the wall on one side for `wall_s`,
// then none until a second is up. fps 0: the game's own 30, nothing converted.
struct Turned {
    float early, at_wall, after;  // at 0.1 s, when the wall ends, and at the end
};
Turned turn(int fps, float rate, float max_rate, float decay, float wall_s) {
    const int n = fps ? fps : 30;
    const float dt = 1.0f / static_cast<float>(n);
    frame_rate_step::g_frame_seconds.store(fps ? dt : 0.0f);
    frame_rate_step::g_camera_tuned_fps.store(fps ? 30 : 0);
    int world = 0;
    Camera c;
    put(c.b, 0x29c, rate);
    put(c.b, 0x2a4, rate);
    put(c.b, 0x2b0, max_rate);
    put(c.b, 0x2b4, decay);
    g_wall = false;
    c.step(dt, &world);  // nothing beside it: the escape is armed
    Turned t{};
    const int wall_frames = static_cast<int>(std::lround(wall_s * static_cast<float>(n))), early = n / 10;
    for (int f = 1; f <= n; ++f) {
        g_wall = f <= wall_frames;
        c.step(dt, &world);
        if (f == early) t.early = std::fabs(c.yaw());
        if (f == wall_frames) t.at_wall = std::fabs(c.yaw());
    }
    t.after = std::fabs(c.yaw());
    return t;
}

}  // namespace

int main() {
    if (!make_game()) {
        std::printf("follow_camera_wall: 0x400000 is taken\n");
        return 1;
    }
    constexpr float kDegree = 0.0174532924f;
    const struct { const char* name; float rate, max_rate, decay; } walls[] = {
        {"a slow turn", 40.0f, 60.0f, 0.8f}, {"a turn that grows", 45.0f, 400.0f, 0.9f}, {"a fast one", 200.0f, 180.0f, 0.8f}};
    for (const auto& w : walls) {
        const auto at_rate = [&w](int fps) { return turn(fps, w.rate * kDegree, w.max_rate * kDegree, w.decay, 0.4f); };
        const Turned game = at_rate(0);
        std::printf("%s: the game's own %.2f, %.2f, %.2f degrees\n", w.name, game.early / kDegree, game.at_wall / kDegree, game.after / kDegree);
        check(game.after > game.at_wall && game.at_wall > 10.0f * kDegree, "the game's own turn, and its fade");
        const Turned same = at_rate(30);
        check(same.early == game.early && same.at_wall == game.at_wall && same.after == game.after, "a converted 30 is the game's to the bit");
        for (int fps : {60, 90, 120, 240, 960}) {
            const Turned t = at_rate(fps);
            std::printf("  %d fps: %.2f, %.2f, %.2f degrees\n", fps, t.early / kDegree, t.at_wall / kDegree, t.after / kDegree);
            // A turn that grows does so in steps at 30 and evenly above it: up
            // to half a 30 fps frame's growth ahead, which tells most early on.
            const auto near = [](float a, float b, float share) { return std::fabs(a - b) < share * b; };
            check(near(t.early, game.early, 0.3f) && near(t.at_wall, game.at_wall, 0.1f) && near(t.after, game.after, 0.1f),
                  "as far, as soon, at this rate");
        }
    }
    // Under 30 degrees a second the game's camera does not turn: nor at any rate.
    bool still = true;
    for (int fps : {0, 30, 60, 120, 240}) still = still && turn(fps, 25.0f * kDegree, 90.0f * kDegree, 0.8f, 0.4f).after == 0.0f;
    check(still, "a turn under the degree a 30 fps frame is none at every rate");
    return g_failed ? 1 : 0;
}
