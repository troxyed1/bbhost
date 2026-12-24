#pragma once
// A bound on the loops of the game's compute shaders (BBHOST_LOOP_GUARD).
//
// A loop whose count comes out of memory runs for as long as that memory says.
// The particle simulation (CS_VFX_StandardParticle) once took the float bits of
// a buffer rewritten under it for its counts and held the GPU for minutes
// (hle/video.cpp, g_flip_after_gpu): past a couple of seconds the system resets
// the GPU, and the run is over. That cause is gone, but a count that is wrong
// for any other reason - a buffer read a frame late, a bit a GPU at the edge of
// its voltage got wrong - would still cost the device rather than a frame's
// particles.
//
// Here each invocation counts the turns it makes through such loops, all of
// them together, and past the budget every one of them takes its own exit at
// its next test. No block and no edge is added: the condition of a branch that
// leaves the loop is or'ed with "over budget", so the values the code after the
// loop takes are the ones that exit gives it anyway. Done on a finished
// module's words as they are handed to the driver, as host/fp_contract.h does:
// nothing the translation cache or the manifests hold changes.
//
// Left as they are: loops that count from a constant to a constant, which are
// bounded and which the driver unrolls; and, counted, loops with no exit test
// that every turn passes (the translator's program-counter dispatcher).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace loop_guard {

// Turns an invocation may make. The game's own loops are a few to a few hundred
// turns long; a quarter of a million short ones are some milliseconds.
constexpr std::uint32_t kDefaultBudget = 1u << 18;

struct Result {
    bool changed = false;          // `out` holds the guarded module
    std::uint32_t guarded = 0;     // loops given the test
    std::uint32_t constant = 0;    // loops left: constant bounds
    std::uint32_t unguarded = 0;   // loops left: no exit test every turn passes
};

namespace detail {

enum : std::uint32_t {
    kEntryPoint = 15, kTypeBool = 20, kTypeInt = 21, kTypePointer = 32, kConstant = 43, kFunction = 54, kFunctionEnd = 56,
    kVariable = 59, kLoad = 61, kStore = 62, kIAdd = 128, kLogicalOr = 166, kLogicalAnd = 167, kUGreaterThan = 172,
    kULessThanEqual = 178, kPhi = 245, kLoopMerge = 246, kSelectionMerge = 247, kLabel = 248,
    kBranch = 249, kBranchConditional = 250, kSwitch = 251, kKill = 252, kUnreachable = 255,
    kStorageFunction = 7, kModelCompute = 5,
};

struct Block {
    std::uint32_t label = 0;
    std::size_t first = 0;       // the word after its label
    std::size_t term = 0;        // its terminator
    std::size_t merge = 0;       // its merge instruction, 0: none
    std::vector<std::uint32_t> next;
};

struct Function {
    std::size_t vars = 0;  // where its variables go: after its first label
    std::vector<Block> blocks;
    std::map<std::uint32_t, std::size_t> by_label;
};

}  // namespace detail

inline Result apply(const std::vector<std::uint32_t>& in, std::uint32_t budget, std::vector<std::uint32_t>& out) {
    using namespace detail;
    Result res;
    const std::size_t n = in.size();
    if (n < 5 || in[0] != 0x07230203u || !budget) return res;
    const auto op_at = [&](std::size_t i) { return in[i] & 0xffffu; };
    const auto len_at = [&](std::size_t i) { return static_cast<std::size_t>(in[i] >> 16); };

    // The module: its types, its integer constants, what defines each id a loop's test can lead to, its functions' blocks.
    std::uint32_t t_uint = 0, t_bool = 0, t_ptr = 0, model = ~0u;
    std::size_t first_function = 0;
    std::set<std::uint32_t> constants;
    std::map<std::uint32_t, std::size_t> defs;
    std::vector<Function> functions;
    for (std::size_t i = 5; i < n;) {
        const std::size_t len = len_at(i);
        const std::uint32_t op = op_at(i);
        if (!len || len > n - i) return Result{};
        if (op == kEntryPoint && len >= 2 && model == ~0u) model = in[i + 1];
        if (op == kTypeInt && len == 4 && in[i + 2] == 32 && in[i + 3] == 0) t_uint = in[i + 1];
        if (op == kTypeBool && len == 2) t_bool = in[i + 1];
        if (op == kTypePointer && len == 4 && in[i + 2] == kStorageFunction && t_uint && in[i + 3] == t_uint) t_ptr = in[i + 1];
        if (op == kConstant && len == 4) constants.insert(in[i + 2]);
        if (op == kFunction) {
            if (!first_function) first_function = i;
            functions.emplace_back();
        }
        if (!functions.empty()) {
            Function& f = functions.back();
            if (op == kLabel && len == 2) {
                Block b;
                b.label = in[i + 1];
                b.first = i + 2;
                if (f.blocks.empty()) f.vars = b.first;
                f.by_label[b.label] = f.blocks.size();
                f.blocks.push_back(b);
            } else if (!f.blocks.empty()) {
                Block& b = f.blocks.back();
                if (op == kLoopMerge || op == kSelectionMerge) b.merge = i;
                if (op == kBranch && len == 2) b.next = {in[i + 1]};
                if (op == kBranchConditional && len >= 4) b.next = {in[i + 2], in[i + 3]};
                if (op == kSwitch) {
                    // (32-bit selectors: pairs of literal and label after the default)
                    for (std::size_t k = 2; k < len; k += 2) b.next.push_back(in[i + k]);
                }
                if (op >= kBranch && op <= kUnreachable) b.term = i;
                if (len >= 3 && (op == kPhi || op == kIAdd || (op >= 172 && op <= 179))) defs[in[i + 2]] = i;
            }
        }
        i += len;
    }
    if (model != kModelCompute || !first_function) return Result{};

    // What goes in, by the word it goes in front of; and the operands that change.
    std::map<std::size_t, std::vector<std::uint32_t>> before;
    std::map<std::size_t, std::uint32_t> replace;
    std::uint32_t bound = in[3];
    std::vector<std::uint32_t> declared;
    const auto put = [](std::vector<std::uint32_t>& w, std::uint32_t op, std::initializer_list<std::uint32_t> operands) {
        w.push_back(static_cast<std::uint32_t>(operands.size() + 1) << 16 | op);
        w.insert(w.end(), operands);
    };
    std::uint32_t c_zero = 0, c_one = 0, c_budget = 0;
    const auto declare = [&] {
        if (c_zero) return;
        if (!t_bool) put(declared, kTypeBool, {t_bool = bound++});
        if (!t_uint) put(declared, kTypeInt, {t_uint = bound++, 32, 0});
        if (!t_ptr) put(declared, kTypePointer, {t_ptr = bound++, kStorageFunction, t_uint});
        put(declared, kConstant, {t_uint, c_zero = bound++, 0});
        put(declared, kConstant, {t_uint, c_one = bound++, 1});
        put(declared, kConstant, {t_uint, c_budget = bound++, budget});
    };
    const auto def = [&](std::uint32_t id, std::uint32_t op) -> std::size_t {
        const auto it = defs.find(id);
        return it != defs.end() && op_at(it->second) == op ? it->second : 0;
    };

    for (Function& f : functions) {
        std::uint32_t counter = 0;
        // A phi of `header` that starts at a constant and moves by a constant each turn.
        const auto counts = [&](std::uint32_t id, const Block& header) {
            if (const std::size_t add = def(id, kIAdd)) {
                if (constants.count(in[add + 3])) id = in[add + 4];
                else if (constants.count(in[add + 4])) id = in[add + 3];
            }
            const std::size_t phi = def(id, kPhi);
            if (!phi || len_at(phi) != 7 || phi < header.first || phi > header.term) return false;
            for (const auto& [from, step] : {std::pair{in[phi + 3], in[phi + 5]}, std::pair{in[phi + 5], in[phi + 3]}}) {
                const std::size_t add = def(step, kIAdd);
                if (constants.count(from) && add &&
                    ((in[add + 3] == id && constants.count(in[add + 4])) || (in[add + 4] == id && constants.count(in[add + 3]))))
                    return true;
            }
            return false;
        };
        for (const Block& header : f.blocks) {
            if (!header.merge || op_at(header.merge) != kLoopMerge) continue;
            const std::uint32_t merge = in[header.merge + 1], cont = in[header.merge + 2];
            // Whether a target leaves the loop: its merge block, or a block that does nothing but go there on.
            const auto leaves = [&](std::uint32_t label) {
                if (label == merge) return true;
                if (label == header.label || label == cont) return false;
                const auto it = f.by_label.find(label);
                return it != f.by_label.end() && op_at(f.blocks[it->second].term) == kBranch && f.blocks[it->second].next[0] == merge;
            };
            // Whether every turn passes `test`: without it the continue target's back edge is not reached from the header.
            const auto every_turn = [&](std::uint32_t test) {
                if (test == header.label) return true;
                std::set<std::uint32_t> seen = {header.label, merge};
                std::vector<std::uint32_t> todo = {header.label};
                while (!todo.empty()) {
                    const auto it = f.by_label.find(todo.back());
                    todo.pop_back();
                    if (it == f.by_label.end()) return false;
                    for (const std::uint32_t to : f.blocks[it->second].next) {
                        if (to == header.label) return false;
                        if (to != test && seen.insert(to).second) todo.push_back(to);
                    }
                }
                return true;
            };
            // The loop's exit tests that every turn passes, a test of constant bounds first: with one the loop is bounded.
            const Block* test = nullptr;
            bool bounded = false;
            std::set<std::uint32_t> seen = {header.label, merge};
            std::vector<std::uint32_t> todo = {header.label};
            while (!todo.empty() && !bounded) {
                const auto it = f.by_label.find(todo.back());
                todo.pop_back();
                if (it == f.by_label.end()) continue;
                const Block& b = f.blocks[it->second];
                if (op_at(b.term) == kBranchConditional && leaves(b.next[0]) != leaves(b.next[1]) && every_turn(b.label)) {
                    if (!test) test = &b;
                    const auto cmp = defs.find(in[b.term + 1]);
                    if (cmp != defs.end() && op_at(cmp->second) >= 172 && op_at(cmp->second) <= 179) {
                        const std::uint32_t x = in[cmp->second + 3], y = in[cmp->second + 4];
                        bounded = (constants.count(x) && counts(y, header)) || (constants.count(y) && counts(x, header));
                    }
                }
                for (const std::uint32_t to : b.next)
                    if (seen.insert(to).second) todo.push_back(to);
            }
            if (bounded) {
                ++res.constant;
                continue;
            }
            // (A block that tests for two loops at once has had its condition replaced: one test is enough for one of them.)
            if (!test || replace.count(test->term + 1)) {
                ++res.unguarded;
                continue;
            }
            declare();
            if (!counter) {
                counter = bound++;
                put(before[f.vars], kVariable, {t_ptr, counter, kStorageFunction, c_zero});
            }
            const bool on_true = leaves(test->next[0]);
            const std::uint32_t turns = bound++, more = bound++, over = bound++, cond = bound++;
            std::vector<std::uint32_t>& w = before[test->merge ? test->merge : test->term];
            put(w, kLoad, {t_uint, turns, counter});
            put(w, kIAdd, {t_uint, more, turns, c_one});
            put(w, kStore, {counter, more});
            put(w, on_true ? kUGreaterThan : kULessThanEqual, {t_bool, over, more, c_budget});
            put(w, on_true ? kLogicalOr : kLogicalAnd, {t_bool, cond, in[test->term + 1], over});
            replace[test->term + 1] = cond;
            ++res.guarded;
        }
    }
    if (!res.guarded) return res;
    before[first_function].insert(before[first_function].begin(), declared.begin(), declared.end());
    out.clear();
    out.reserve(n + declared.size() + 32 * res.guarded);
    for (std::size_t i = 0; i < n; ++i) {
        if (const auto it = before.find(i); it != before.end()) out.insert(out.end(), it->second.begin(), it->second.end());
        const auto r = replace.find(i);
        out.push_back(r != replace.end() ? r->second : in[i]);
    }
    out[3] = bound;
    res.changed = true;
    return res;
}

}  // namespace loop_guard
