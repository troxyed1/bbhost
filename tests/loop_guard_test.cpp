// host/loop_guard.h: a loop whose count comes out of memory is given the test
// that ends it, one that counts between constants is not, and nothing else of
// a module changes. Each module is made by the lifts' own builder and run here
// by a small interpreter, with a sound count and with a garbled one.
#include "gcn/spirv.h"
#include "host/loop_guard.h"

#include <cstdint>
#include <cstdio>
#include <map>
#include <vector>

static int g_failures = 0;
#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

namespace {

using Words = std::vector<std::uint32_t>;

// How a loop is written: its exit test in the header with the merge block as
// the true target, with it as the false one, behind a block of its own (a
// `break` as compilers write it), or in the continue block (a do-while).
enum Shape { kExitTrue, kExitFalse, kBreakBlock, kDoWhile, kNoTest };

// for (i = 0; i < count; ++i) sum += i; out = sum - `count` the word in `in`, or 16.
Words loop_module(Shape shape, bool constant, spv::ExecutionModel model = spv::EmGLCompute) {
    spv::Module b;
    const auto t_void = b.type_void(), t_u32 = b.type_int(32, false), t_bool = b.type_bool();
    const auto p_private = b.type_pointer(spv::ScPrivate, t_u32);
    const auto in = b.global_variable(p_private, spv::ScPrivate), out = b.global_variable(p_private, spv::ScPrivate);
    const auto zero = b.const_u32(0), one = b.const_u32(1), sixteen = b.const_u32(16);
    const auto fn = b.begin_function(t_void, b.type_function(t_void, {}));
    const auto entry = b.label();
    const auto count = constant ? sixteen : b.load(t_u32, in);
    const auto header = b.fresh(), body = b.fresh(), cont = b.fresh(), merge = b.fresh(), leave = b.fresh();
    b.emit_void(spv::OpBranch, {header});
    b.label(header);
    const auto i = b.emit(spv::OpPhi, t_u32, {zero, entry, zero, cont});
    const auto sum = b.emit(spv::OpPhi, t_u32, {zero, entry, zero, cont});
    const auto past = b.emit(spv::OpUGreaterThanEqual, t_bool, {i, count});
    const auto within = b.emit(spv::OpULessThan, t_bool, {i, count});
    b.emit_void(spv::OpLoopMerge, {merge, cont, 0u});
    if (shape == kExitTrue) b.emit_void(spv::OpBranchConditional, {past, merge, body});
    if (shape == kExitFalse) b.emit_void(spv::OpBranchConditional, {within, body, merge});
    if (shape == kDoWhile || shape == kNoTest) b.emit_void(spv::OpBranch, {body});
    if (shape == kBreakBlock) {
        const auto test = b.fresh();
        b.emit_void(spv::OpBranch, {test});
        b.label(test);
        b.emit_void(spv::OpSelectionMerge, {body, 0u});
        b.emit_void(spv::OpBranchConditional, {past, leave, body});
        b.label(leave);
        b.emit_void(spv::OpBranch, {merge});
    }
    b.label(body);
    const auto added = b.emit(spv::OpIAdd, t_u32, {sum, i});
    b.emit_void(spv::OpBranch, {cont});
    b.label(cont);
    const auto next = b.emit(spv::OpIAdd, t_u32, {i, one});
    if (shape == kDoWhile) {
        const auto again = b.emit(spv::OpULessThan, t_bool, {next, count});
        b.emit_void(spv::OpBranchConditional, {again, header, merge});
    } else {
        b.emit_void(spv::OpBranch, {header});
    }
    b.set_operand(i, 2, next);
    b.set_operand(sum, 2, added);
    b.label(merge);
    b.store(out, shape == kDoWhile ? added : sum);
    b.emit_void(spv::OpReturn, {});
    b.end_function();
    b.entry_point(model, fn, "main", {in, out});
    return b.assemble();
}

// The modules above, run: the instructions they hold and no others. `turns`:
// the branches back to a block already passed; it gives up after `limit`.
struct Run {
    bool ok = false, ended = false;
    std::uint32_t out = 0;
    std::uint64_t turns = 0;
};
Run run(const Words& w, std::uint32_t count, std::uint64_t limit) {
    Run r;
    std::map<std::uint32_t, std::uint32_t> val, mem;
    std::map<std::uint32_t, std::size_t> label;
    std::vector<std::uint32_t> globals;
    std::size_t start = 0;
    for (std::size_t i = 5; i < w.size(); i += w[i] >> 16) {
        const std::uint32_t op = w[i] & 0xffff;
        if (op == 43) val[w[i + 2]] = w[i + 3];
        if (op == 59 && !start) globals.push_back(w[i + 2]);
        if (op == 248) {
            label[w[i + 1]] = i;
            if (!start) start = i;
        }
    }
    if (globals.size() != 2) return r;
    mem[globals[0]] = count;
    std::uint32_t at = w[start + 1], from = 0;
    std::map<std::uint32_t, std::uint32_t> phis;
    for (std::size_t i = start;;) {
        const std::uint32_t op = w[i] & 0xffff;
        const std::size_t len = w[i] >> 16;
        if (op != 245 && !phis.empty()) {  // a block's phis take their values together
            for (const auto& [id, v] : phis) val[id] = v;
            phis.clear();
        }
        std::uint32_t to = 0;
        switch (op) {
        case 248: case 246: case 247: break;
        case 59: mem[w[i + 2]] = len > 4 ? val[w[i + 4]] : 0; break;
        case 61: val[w[i + 2]] = mem[w[i + 3]]; break;
        case 62: mem[w[i + 1]] = val[w[i + 2]]; break;
        case 128: val[w[i + 2]] = val[w[i + 3]] + val[w[i + 4]]; break;
        case 166: val[w[i + 2]] = val[w[i + 3]] | val[w[i + 4]]; break;
        case 167: val[w[i + 2]] = val[w[i + 3]] & val[w[i + 4]]; break;
        case 172: val[w[i + 2]] = val[w[i + 3]] > val[w[i + 4]]; break;
        case 174: val[w[i + 2]] = val[w[i + 3]] >= val[w[i + 4]]; break;
        case 176: val[w[i + 2]] = val[w[i + 3]] < val[w[i + 4]]; break;
        case 178: val[w[i + 2]] = val[w[i + 3]] <= val[w[i + 4]]; break;
        case 245:
            for (std::size_t k = 3; k + 1 < len; k += 2)
                if (w[i + k + 1] == from) phis[w[i + 2]] = val[w[i + k]];
            break;
        case 249: to = w[i + 1]; break;
        case 250: to = val[w[i + 1]] ? w[i + 2] : w[i + 3]; break;
        case 253: r.ok = r.ended = true; r.out = mem[globals[1]]; return r;
        default: std::fprintf(stderr, "the interpreter has no op %u\n", op); return r;
        }
        if (to) {
            if (label[to] <= i && ++r.turns > limit) {
                r.ok = true;
                return r;
            }
            from = at;
            at = to;
            i = label[to];
        } else {
            i += len;
        }
    }
}

}  // namespace

int main() {
    using loop_guard::apply;
    constexpr std::uint32_t kBudget = 1000, kGarbled = 0x3f800000u;  // 1.0f, taken for a count
    Words out;
    for (const Shape shape : {kExitTrue, kExitFalse, kBreakBlock, kDoWhile}) {
        const Words w = loop_module(shape, false);
        const loop_guard::Result g = apply(w, kBudget, out);
        CHECK(g.changed && g.guarded == 1 && !g.constant && !g.unguarded);
        // A sound count: what the module gave before, to the budget's last turn.
        for (const std::uint32_t count : {1u, 2u, 77u, 999u}) {
            const Run before = run(w, count, 1u << 20), after = run(out, count, 1u << 20);
            CHECK(before.ended && after.ended && before.out == after.out && before.turns == after.turns);
        }
        if (shape != kDoWhile) CHECK(run(out, 0, 100).ended && run(out, 0, 100).out == 0);
        // A garbled one: on and on before, out at the budget now, past the loop.
        CHECK(!run(w, kGarbled, 100000).ended);
        const Run after = run(out, kGarbled, 100000);
        CHECK(after.ended && after.turns <= kBudget);
        // A second pass finds the loop as it would any other: the module is still well formed.
        Words twice;
        CHECK(apply(out, kBudget, twice).guarded == 1 && run(twice, 77, 1u << 20).out == run(w, 77, 1u << 20).out);
    }

    // Constant bounds: bounded as it is, and the driver's to unroll.
    for (const Shape shape : {kExitTrue, kExitFalse, kBreakBlock, kDoWhile}) {
        const loop_guard::Result g = apply(loop_module(shape, true), kBudget, out);
        CHECK(!g.changed && !g.guarded && g.constant == 1);
    }

    // No exit at all: said, not touched.
    const loop_guard::Result none = apply(loop_module(kNoTest, false), kBudget, out);
    CHECK(!none.changed && none.unguarded == 1);

    // Another stage, no budget, no module, one cut short: left alone.
    const Words w = loop_module(kExitTrue, false);
    CHECK(!apply(loop_module(kExitTrue, false, spv::EmFragment), kBudget, out).changed);
    CHECK(!apply(w, 0, out).changed && !apply({}, kBudget, out).changed);
    Words cut = w;
    cut.resize(cut.size() - 3);  // (the end of the store before the return)
    CHECK(!apply(cut, kBudget, out).changed);

    if (g_failures) return 1;
    std::printf("loop guard: ok\n");
    return 0;
}
