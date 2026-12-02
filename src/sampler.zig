const std = @import("std");

pub const Params = struct {
    temp: f32 = 0.8,
    top_k: usize = 40,
    top_p: f32 = 0.95,
    min_p: f32 = 0.05,
    /// Divides positive / multiplies negative logits of recent tokens (1 = off).
    repeat_penalty: f32 = 1.0,
    seed: u64 = 0,

    /// DRY (Don't Repeat Yourself) repetition penalty multiplier (0 = off, 0.8 recommended).
    dry_multiplier: f32 = 0.0,
    /// DRY exponential penalty base.
    dry_base: f32 = 1.75,
    /// Minimum matching sequence length before DRY penalty applies.
    dry_allowed_length: usize = 2,
    /// Lookback context length in tokens for repetition detection.
    dry_range: usize = 1024,

    /// XTC (Exclude Top Choices) chance to exclude top-choice tokens (0 = off, 0.1-0.5 recommended).
    xtc_probability: f32 = 0.0,
    /// XTC minimum probability threshold for tokens to be eligible for exclusion (default: 0.1, <= 0.5).
    xtc_threshold: f32 = 0.1,
    /// XTC minimum number of tokens to keep after exclusion (default: 1).
    xtc_min_keep: usize = 1,
};

/// Tokens considered by the repetition penalty.
pub const repeat_last_n = 64;
pub const max_history = 4096;
pub const max_breakers = 16;

const Cand = struct { id: u32, v: f32 };

/// Filter chain in llama.cpp's default order: repetition penalty, DRY penalty,
/// top-k, top-p, min-p, temperature, then XTC.
pub const Sampler = struct {
    p: Params,
    rng: std.Random.DefaultPrng,
    cand: []Cand,
    recent: [repeat_last_n]u32 = undefined,
    n_recent: usize = 0,
    history: [max_history]u32 = undefined,
    n_history: usize = 0,
    breakers: [max_breakers]u32 = undefined,
    n_breakers: usize = 0,

    pub fn init(gpa: std.mem.Allocator, vocab: usize, p: Params) !Sampler {
        return .{
            .p = p,
            .rng = .init(p.seed),
            .cand = try gpa.alloc(Cand, vocab),
            .n_recent = 0,
            .n_history = 0,
            .n_breakers = 0,
        };
    }

    pub fn deinit(s: *Sampler, gpa: std.mem.Allocator) void {
        gpa.free(s.cand);
    }

    pub fn reset(s: *Sampler) void {
        s.n_recent = 0;
        s.n_history = 0;
    }

    pub fn addBreaker(s: *Sampler, tok: u32) void {
        if (s.n_breakers < max_breakers) {
            s.breakers[s.n_breakers] = tok;
            s.n_breakers += 1;
        }
    }

    pub fn isBreaker(s: *const Sampler, tok: u32) bool {
        for (s.breakers[0..s.n_breakers]) |b| {
            if (b == tok) return true;
        }
        return false;
    }

    /// Record a token that entered the context (prompt or generated).
    pub fn accept(s: *Sampler, tok: u32) void {
        s.recent[s.n_recent % repeat_last_n] = tok;
        s.n_recent += 1;
        s.history[s.n_history & (max_history - 1)] = tok;
        s.n_history += 1;
    }

    fn applyPenalty(s: *const Sampler, logits: []f32) void {
        if (!(s.p.repeat_penalty > 0.0) or !std.math.isFinite(s.p.repeat_penalty) or s.p.repeat_penalty == 1.0) return;
        const n = @min(s.n_recent, repeat_last_n);
        for (s.recent[0..n], 0..) |tok, i| {
            // Each distinct token is penalized once.
            if (tok >= logits.len) continue;
            if (std.mem.indexOfScalar(u32, s.recent[0..i], tok) != null) continue;
            const l = &logits[tok];
            if (!std.math.isFinite(l.*)) continue;
            l.* = if (l.* > 0) l.* / s.p.repeat_penalty else l.* * s.p.repeat_penalty;
        }
    }

    /// DRY (Don't Repeat Yourself) Sampler: linear-time Z-algorithm based repetition
    /// suppression that penalizes continuation tokens extending matching previous n-grams.
    pub fn applyDry(s: *const Sampler, logits: []f32) void {
        if (!(s.p.dry_multiplier > 0.0) or !std.math.isFinite(s.p.dry_multiplier) or
            !(s.p.dry_base >= 1.0) or !std.math.isFinite(s.p.dry_base) or s.p.dry_range == 0) return;
        const min_len = @max(1, s.p.dry_allowed_length);
        const L: usize = @min(s.n_history, @min(s.p.dry_range, max_history));
        if (L <= min_len) return;

        const cur_pos = s.n_history - 1;

        // Step 1: Look for sequence breakers in reversed stream R to limit repetition depth
        var rep_limit: usize = L;
        for (0..L) |k| {
            const tok = s.history[(cur_pos -% k) & (max_history - 1)];
            if (s.isBreaker(tok)) {
                rep_limit = k;
                break;
            }
        }
        if (rep_limit < min_len) return;

        // Step 2: Z-algorithm on the reversed token sequence.
        // R[k] is s.history[(cur_pos -% k) & (max_history - 1)].
        // z[i] is the length of common prefix between R[0..] and R[i..].
        // This runs in exact linear time O(L) without dynamic allocations.
        var z: [max_history]u16 = undefined;
        z[0] = 0;
        var l: usize = 0;
        var r: usize = 0;
        for (1..L) |i| {
            if (i <= r) {
                z[i] = @intCast(@min(r - i + 1, z[i - l]));
            } else {
                z[i] = 0;
            }
            const max_z = @min(L - i, rep_limit);
            while (z[i] < max_z) {
                const tok_pref = s.history[(cur_pos -% z[i]) & (max_history - 1)];
                const tok_curr = s.history[(cur_pos -% (i + z[i])) & (max_history - 1)];
                if (tok_pref != tok_curr) break;
                z[i] += 1;
            }
            if (z[i] > 0 and i + z[i] - 1 > r) {
                l = i;
                r = i + z[i] - 1;
            }
        }

        // Step 3: Collect maximum repeat length for each continuation token
        const max_penalized = 128;
        var pen_toks: [max_penalized]u32 = undefined;
        var pen_lens: [max_penalized]usize = undefined;
        var n_pen: usize = 0;

        for (1..L) |k| {
            const rlen = z[k];
            if (rlen >= min_len) {
                const cont_tok = s.history[(cur_pos -% (k - 1)) & (max_history - 1)];
                if (s.isBreaker(cont_tok)) continue;

                var found = false;
                for (pen_toks[0..n_pen], 0..) |pt, pi| {
                    if (pt == cont_tok) {
                        pen_lens[pi] = @max(pen_lens[pi], rlen);
                        found = true;
                        break;
                    }
                }
                if (!found and n_pen < max_penalized) {
                    pen_toks[n_pen] = cont_tok;
                    pen_lens[n_pen] = rlen;
                    n_pen += 1;
                }
            }
        }

        // Step 4: Apply exponential penalty to logits
        const max_penalty: f32 = 1e6;
        const max_exp: f32 = if (s.p.dry_base > 1.0001) 88.0 / @log(s.p.dry_base) else 100.0;
        for (pen_toks[0..n_pen], pen_lens[0..n_pen]) |tok, rlen| {
            if (tok < logits.len and std.math.isFinite(logits[tok])) {
                const repeat_exp: f32 = @floatFromInt(rlen - s.p.dry_allowed_length);
                const exp = @min(repeat_exp, max_exp);
                const raw_pen = s.p.dry_multiplier * std.math.pow(f32, s.p.dry_base, exp);
                const penalty = if (std.math.isFinite(raw_pen)) @min(raw_pen, max_penalty) else max_penalty;
                logits[tok] -= penalty;
            }
        }
    }

    /// Pick the next token with its confidence margin; `logits` is modified in place by the penalty.
    pub fn sampleWithMargin(s: *Sampler, logits: []f32) SampleResult {
        if (logits.len == 0) return .{ .tok = 0, .margin = 0 };
        s.applyPenalty(logits);
        s.applyDry(logits);
        const inv_t = 1.0 / s.p.temp;
        if (!(s.p.temp > 0) or !std.math.isFinite(inv_t)) return argmaxWithMargin(logits);

        // Top-k via a small sorted buffer (descending).
        var n: usize = 0;
        const k = @min(if (s.p.top_k == 0 or s.p.top_k > logits.len) logits.len else s.p.top_k, s.cand.len);
        if (k == 0) return argmaxWithMargin(logits);
        var fast_margin: ?f32 = null;
        var dropped_exp: f32 = 0;
        if (k == logits.len) {
            const need_min_p_filter = s.p.min_p > 0.0 and s.p.min_p <= 1.0 and std.math.isFinite(s.p.min_p);
            const need_top_p = s.p.top_p < 1.0;
            var use_fast_scan = false;
            var mx_scan: f32 = -std.math.inf(f32);
            if (need_min_p_filter or need_top_p) {
                var second_mx: f32 = -std.math.inf(f32);
                var n_finite: usize = 0;
                var has_pos_inf = false;
                for (logits) |v| {
                    if (std.math.isNan(v)) continue;
                    if (v == std.math.inf(f32)) {
                        has_pos_inf = true;
                        break;
                    }
                    if (v <= -std.math.inf(f32)) continue;
                    n_finite += 1;
                    if (v >= mx_scan) {
                        second_mx = mx_scan;
                        mx_scan = v;
                    } else if (v > second_mx) {
                        second_mx = v;
                    }
                }
                if (!has_pos_inf and n_finite > 0) {
                    use_fast_scan = true;
                    fast_margin = if (n_finite >= 2) mx_scan - second_mx else 10.0;
                }
            }
            if (use_fast_scan) {
                const cut_exp = mx_scan - 20.0;
                const thresh = if (need_min_p_filter) @max(mx_scan + @log(s.p.min_p) - 1e-5, cut_exp - 1e-5) else cut_exp;
                for (logits, 0..) |v, i| {
                    if (std.math.isNan(v) or v <= -std.math.inf(f32)) continue;
                    if (v >= thresh) {
                        s.cand[n] = .{ .id = @intCast(i), .v = v };
                        n += 1;
                    } else if (need_top_p and v > cut_exp) {
                        dropped_exp += @exp(v - mx_scan);
                    }
                }
                std.mem.sort(Cand, s.cand[0..n], {}, gt);
            } else {
                for (logits, 0..) |v, i| {
                    if (std.math.isNan(v)) continue;
                    s.cand[n] = .{ .id = @intCast(i), .v = v };
                    n += 1;
                }
                std.mem.sort(Cand, s.cand[0..n], {}, gt);
            }
        } else {
            for (logits, 0..) |v, i| {
                if (std.math.isNan(v)) continue;
                if (n == k and v <= s.cand[k - 1].v) continue;
                var j = if (n < k) n else k - 1;
                if (n < k) n += 1;
                while (j > 0 and s.cand[j - 1].v < v) : (j -= 1) s.cand[j] = s.cand[j - 1];
                s.cand[j] = .{ .id = @intCast(i), .v = v };
            }
        }
        if (n == 0) return .{ .tok = 0, .margin = 0 };
        const mx = s.cand[0].v;
        if (!std.math.isFinite(mx)) return .{ .tok = s.cand[0].id, .margin = 0.0 };
        // Exclude -inf (grammar-masked / vocab-pruned) candidates so they can never be drawn.
        var finite_n: usize = 1;
        while (finite_n < n and s.cand[finite_n].v > -std.math.inf(f32)) : (finite_n += 1) {}
        n = finite_n;
        const c = s.cand[0..n];
        const margin: f32 = fast_margin orelse if (n >= 2) mx - c[1].v else 10.0;

        // Apply min_p logit cutoff (equivalent to exp(v - mx) >= min_p) once before @exp.
        var keep = n;
        if (s.p.top_p < 1) {
            var total_p: f32 = dropped_exp;
            if (inv_t == 1.0) {
                for (c) |*e| {
                    const p = @exp(e.v - mx);
                    e.v = p;
                    total_p += p;
                }
                var acc: f32 = 0;
                for (c, 0..) |e, i| {
                    acc += e.v;
                    if (acc >= s.p.top_p * total_p) {
                        keep = i + 1;
                        break;
                    }
                }
                if (s.p.min_p > 0) {
                    for (c[0..keep], 0..) |e, i| if (e.v < s.p.min_p) {
                        keep = @max(i, 1);
                        break;
                    };
                }
                var total: f32 = 0;
                for (c[0..keep]) |e| total += e.v;
                // Jump straight to XTC / draw since e.v already holds exp((v - mx) * 1.0).
                var start_idx: usize = 0;
                if (s.p.xtc_probability > 0.0 and s.p.xtc_threshold > 0.0 and s.p.xtc_threshold <= 0.5 and keep >= 2 and total > 0.0) {
                    if (s.rng.random().float(f32) < s.p.xtc_probability) {
                        const inv_tot = 1.0 / total;
                        var pos_last: usize = 0;
                        for (c[0..keep], 0..) |e, i| {
                            if (e.v * inv_tot >= s.p.xtc_threshold) pos_last = i else break;
                        }
                        const min_keep = @max(1, s.p.xtc_min_keep);
                        if (keep - pos_last >= min_keep and pos_last > 0) {
                            start_idx = pos_last;
                            total = 0;
                            for (c[start_idx..keep]) |e| total += e.v;
                        }
                    }
                }
                var r = s.rng.random().float(f32) * total;
                var last_pos: u32 = c[start_idx].id;
                for (c[start_idx..keep]) |e| {
                    if (e.v > 0) last_pos = e.id;
                    r -= e.v;
                    if (r <= 0 and e.v > 0) return .{ .tok = e.id, .margin = margin };
                }
                return .{ .tok = last_pos, .margin = margin };
            }
            for (c) |e| total_p += @exp(e.v - mx);
            var acc: f32 = 0;
            for (c, 0..) |e, i| {
                acc += @exp(e.v - mx);
                if (acc >= s.p.top_p * total_p) {
                    keep = i + 1;
                    break;
                }
            }
        }
        if (s.p.min_p > 0) {
            const min_logit = mx + @log(s.p.min_p);
            for (c[0..keep], 0..) |e, i| if (e.v < min_logit) {
                keep = @max(i, 1);
                break;
            };
        }

        // Temperature on the survivors, then draw.
        var total: f32 = 0;
        for (c[0..keep]) |*e| {
            e.v = @exp((e.v - mx) * inv_t);
            total += e.v;
        }

        // XTC (Exclude Top Choices): if top token(s) have >= threshold probability,
        // prune the top choices with chance `xtc_probability`, encouraging creative
        // and natural phrasing without degrading coherence.
        var start_idx: usize = 0;
        if (s.p.xtc_probability > 0.0 and s.p.xtc_threshold > 0.0 and s.p.xtc_threshold <= 0.5 and keep >= 2 and total > 0.0) {
            const chance = s.rng.random().float(f32);
            if (chance < s.p.xtc_probability) {
                const inv_tot = 1.0 / total;
                var pos_last: usize = 0;
                for (c[0..keep], 0..) |e, i| {
                    const prob = e.v * inv_tot;
                    if (prob >= s.p.xtc_threshold) {
                        pos_last = i;
                    } else {
                        break;
                    }
                }
                const min_keep = @max(1, s.p.xtc_min_keep);
                if (keep - pos_last >= min_keep and pos_last > 0) {
                    start_idx = pos_last;
                    total = 0;
                    for (c[start_idx..keep]) |e| total += e.v;
                }
            }
        }

        var r = s.rng.random().float(f32) * total;
        var last_pos: u32 = c[start_idx].id;
        for (c[start_idx..keep]) |e| {
            if (e.v > 0) last_pos = e.id;
            r -= e.v;
            if (r <= 0 and e.v > 0) return .{ .tok = e.id, .margin = margin };
        }
        return .{ .tok = last_pos, .margin = margin };
    }

    /// Pick the next token; `logits` is modified in place by the penalty.
    pub fn sample(s: *Sampler, logits: []f32) u32 {
        return s.sampleWithMargin(logits).tok;
    }

    fn gt(_: void, a: Cand, b: Cand) bool {
        return a.v > b.v;
    }
};

/// Speculative Prompt Lookup Decoding (Tree of Hypotheses & n-gram candidate draft).
/// Searches the context history for matching n-grams, builds candidate hypothesis branches,
/// and ranks candidates based on n-gram order, occurrence frequency, and recency.
pub const max_tree_branches: usize = 4;
pub const max_branch_len: usize = 8;

pub const CandidateBranch = struct {
    tokens: [max_branch_len]u32,
    len: usize,
    score: u32,
    freq: u16,
};

pub const CandidateTree = struct {
    branches: [max_tree_branches]CandidateBranch,
    count: usize,

    pub fn init() CandidateTree {
        return .{
            .branches = undefined,
            .count = 0,
        };
    }

    pub fn best(self: *const CandidateTree) ?*const CandidateBranch {
        if (self.count == 0) return null;
        var best_idx: usize = 0;
        var best_score: u32 = self.branches[0].score;
        for (self.branches[1..self.count], 1..) |*b, i| {
            if (b.score > best_score) {
                best_score = b.score;
                best_idx = i;
            }
        }
        return &self.branches[best_idx];
    }

    pub fn secondBest(self: *const CandidateTree) ?*const CandidateBranch {
        if (self.count < 2) return null;
        var best_idx: usize = 0;
        var best_score: u32 = self.branches[0].score;
        for (self.branches[1..self.count], 1..) |*b, i| {
            if (b.score > best_score) {
                best_score = b.score;
                best_idx = i;
            }
        }
        var sec_idx: ?usize = null;
        var sec_score: u32 = 0;
        for (self.branches[0..self.count], 0..) |*b, i| {
            if (i == best_idx) continue;
            if (sec_idx == null or b.score > sec_score) {
                sec_score = b.score;
                sec_idx = i;
            }
        }
        return if (sec_idx) |idx| &self.branches[idx] else null;
    }

    pub fn findAlternative(self: *const CandidateTree, first_tok: u32) ?*const CandidateBranch {
        var best_branch: ?*const CandidateBranch = null;
        for (self.branches[0..self.count]) |*b| {
            if (b.len > 1 and b.tokens[0] == first_tok) {
                if (best_branch == null or b.score > best_branch.?.score) best_branch = b;
            }
        }
        return best_branch;
    }
};

pub const PromptLookup = struct {
    fn addOrUpdateBranch(tree: *CandidateTree, tokens: []const u32, base_score: u32, recency: u32) void {
        if (tokens.len == 0) return;
        const len = @min(tokens.len, max_branch_len);
        for (tree.branches[0..tree.count]) |*b| {
            const common = @min(b.len, len);
            if (std.mem.eql(u32, b.tokens[0..common], tokens[0..common])) {
                b.freq += 1;
                b.score += 25;
                if (len > b.len) {
                    @memcpy(b.tokens[b.len..len], tokens[b.len..len]);
                    b.len = len;
                }
                return;
            }
        }
        if (tree.count < max_tree_branches) {
            var b = &tree.branches[tree.count];
            @memcpy(b.tokens[0..len], tokens[0..len]);
            b.len = len;
            b.freq = 1;
            b.score = base_score + recency;
            tree.count += 1;
        }
    }

    pub fn buildTree(history: []const u32, max_k: usize, tree: *CandidateTree) void {
        tree.count = 0;
        if (history.len < 2 or max_k == 0) return;
        const min_start = if (history.len > 4096) history.len - 4096 else 0;

        // 1. Try 4-gram match across recent historical occurrences
        if (history.len >= 5) {
            const target = history[history.len - 4 ..][0..4];
            const search_len = history.len - 4;
            var idx: usize = search_len;
            var matches: usize = 0;
            while (idx > min_start and matches < 8) {
                idx -= 1;
                if (std.mem.eql(u32, history[idx .. idx + 4], target)) {
                    const start = idx + 4;
                    const avail = @min(max_k, history.len - start);
                    if (avail > 0) {
                        matches += 1;
                        const recency: u32 = @intCast(@min(20, (idx * 20) / (search_len + 1)));
                        addOrUpdateBranch(tree, history[start .. start + avail], 100, recency);
                    }
                }
            }
        }

        // 2. Try 3-gram match if fewer than 2 distinct candidate branches found
        if (tree.count < 2 and history.len >= 4) {
            const target = history[history.len - 3 ..][0..3];
            const search_len = history.len - 3;
            var idx: usize = search_len;
            var matches: usize = 0;
            while (idx > min_start and matches < 8) {
                idx -= 1;
                if (std.mem.eql(u32, history[idx .. idx + 3], target)) {
                    const start = idx + 3;
                    const avail = @min(max_k, history.len - start);
                    if (avail > 0) {
                        matches += 1;
                        const recency: u32 = @intCast(@min(20, (idx * 20) / (search_len + 1)));
                        addOrUpdateBranch(tree, history[start .. start + avail], 60, recency);
                    }
                }
            }
        }

        // 3. Try 2-gram match (draft at most 2 tokens)
        if (tree.count < 2 and history.len >= 3) {
            const target = history[history.len - 2 ..][0..2];
            const search_len = history.len - 2;
            var idx: usize = search_len;
            var matches: usize = 0;
            while (idx > min_start and matches < 8) {
                idx -= 1;
                if (std.mem.eql(u32, history[idx .. idx + 2], target)) {
                    const start = idx + 2;
                    const avail = @min(@min(max_k, 2), history.len - start);
                    if (avail > 0) {
                        matches += 1;
                        const recency: u32 = @intCast(@min(20, (idx * 20) / (search_len + 1)));
                        addOrUpdateBranch(tree, history[start .. start + avail], 30, recency);
                    }
                }
            }
        }

        // 4. Try 1-gram Markov follower match if no branches yet
        if (tree.count == 0 and history.len >= 2) {
            const last_tok = history[history.len - 1];
            const search_len = history.len - 1;
            var idx: usize = search_len;
            var matches: usize = 0;
            while (idx > min_start and matches < 8) {
                idx -= 1;
                if (history[idx] == last_tok and idx + 1 < history.len) {
                    const avail = @min(@min(max_k, 2), history.len - (idx + 1));
                    if (avail > 0) {
                        matches += 1;
                        const recency: u32 = @intCast(@min(20, (idx * 20) / (search_len + 1)));
                        addOrUpdateBranch(tree, history[idx + 1 .. idx + 1 + avail], 10, recency);
                    }
                }
            }
        }
    }

    pub fn find(history: []const u32, max_k: usize, out: []u32) usize {
        var tree = CandidateTree.init();
        buildTree(history, max_k, &tree);
        if (tree.best()) |b| {
            const avail = @min(b.len, out.len);
            @memcpy(out[0..avail], b.tokens[0..avail]);
            return avail;
        }
        return 0;
    }
};

test "PromptLookup finds continuation of matching 3-gram and 2-gram" {
    const hist = [_]u32{ 10, 20, 30, 40, 50, 60, 99, 10, 20, 30 };
    var draft: [4]u32 = undefined;
    const n3 = PromptLookup.find(&hist, 3, &draft);
    try std.testing.expectEqual(3, n3);
    try std.testing.expectEqualSlices(u32, &.{ 40, 50, 60 }, draft[0..3]);

    const hist2 = [_]u32{ 1, 2, 88, 99, 5, 6, 1, 2 };
    const n2 = PromptLookup.find(&hist2, 2, &draft);
    try std.testing.expectEqual(2, n2);
    try std.testing.expectEqualSlices(u32, &.{ 88, 99 }, draft[0..2]);

    const hist4 = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30, 40 };
    const n4 = PromptLookup.find(&hist4, 3, &draft);
    try std.testing.expectEqual(3, n4);
    try std.testing.expectEqualSlices(u32, &.{ 50, 60, 70 }, draft[0..3]);
}

test "PromptLookup buildTree finds multiple candidate branches and ranks frequency" {
    // Pattern [1, 2]:
    // branch [8, 9] occurs once
    // branch [3, 4] occurs twice
    const hist = [_]u32{
        1,   2,   8,   9,
        100, 200, 1,   2,
        3,   4,   300, 400,
        1,   2,   3,   4,
        500, 1,   2,
    };
    var tree = CandidateTree.init();
    PromptLookup.buildTree(&hist, 4, &tree);
    try std.testing.expect(tree.count >= 2);
    const best = tree.best().?;
    // [3, 4] occurs twice -> higher score than [8, 9]
    try std.testing.expectEqualSlices(u32, &.{ 3, 4 }, best.tokens[0..best.len]);

    // Alternative branch starting with 8 is found
    const alt = tree.findAlternative(8);
    try std.testing.expect(alt != null);
    try std.testing.expectEqualSlices(u32, &.{ 8, 9 }, alt.?.tokens[0..alt.?.len]);

    const sec = tree.secondBest().?;
    try std.testing.expectEqualSlices(u32, &.{ 8, 9 }, sec.tokens[0..sec.len]);
}

const V8f = @Vector(8, f32);
const V8u = @Vector(8, u32);

pub const SampleResult = struct {
    tok: u32,
    margin: f32,
};

pub fn argmaxWithMargin(x: []const f32) SampleResult {
    if (x.len == 0) return .{ .tok = 0, .margin = 0 };
    if (x.len == 1) {
        return .{ .tok = 0, .margin = if (std.math.isFinite(x[0])) 10.0 else 0.0 };
    }
    if (x.len < 16) {
        var best_val: f32 = -std.math.inf(f32);
        var second_val: f32 = -std.math.inf(f32);
        var best_idx: usize = 0;
        for (x, 0..) |v, i| {
            if (v > best_val) {
                second_val = best_val;
                best_val = v;
                best_idx = i;
            } else if (v > second_val) {
                second_val = v;
            }
        }
        const margin: f32 = if (!std.math.isFinite(best_val)) 0.0 else if (second_val > -std.math.inf(f32)) best_val - second_val else 10.0;
        return .{ .tok = @intCast(best_idx), .margin = margin };
    }

    var max0: V8f = @splat(-std.math.inf(f32));
    var max1: V8f = @splat(-std.math.inf(f32));
    var sec0: V8f = @splat(-std.math.inf(f32));
    var sec1: V8f = @splat(-std.math.inf(f32));
    var idx0: V8u = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
    var idx1: V8u = .{ 8, 9, 10, 11, 12, 13, 14, 15 };
    var cur_idx0: V8u = idx0;
    var cur_idx1: V8u = idx1;
    const step: V8u = @splat(16);

    var i: usize = 0;
    while (i + 16 <= x.len) : (i += 16) {
        const v0: V8f = x[i..][0..8].*;
        const v1: V8f = x[i + 8 ..][0..8].*;
        const m0 = v0 > max0;
        const m1 = v1 > max1;
        const s0 = v0 > sec0;
        const s1 = v1 > sec1;
        sec0 = @select(f32, m0, max0, @select(f32, s0, v0, sec0));
        sec1 = @select(f32, m1, max1, @select(f32, s1, v1, sec1));
        max0 = @select(f32, m0, v0, max0);
        idx0 = @select(u32, m0, cur_idx0, idx0);
        max1 = @select(f32, m1, v1, max1);
        idx1 = @select(u32, m1, cur_idx1, idx1);
        cur_idx0 +%= step;
        cur_idx1 +%= step;
    }

    var best_val: f32 = -std.math.inf(f32);
    var second_val: f32 = -std.math.inf(f32);
    var best_idx: u32 = 0;

    inline for (0..8) |j| {
        const v0 = max0[j];
        if (v0 > best_val or (v0 == best_val and idx0[j] < best_idx)) {
            second_val = best_val;
            best_val = v0;
            best_idx = idx0[j];
        } else if (v0 > second_val) {
            second_val = v0;
        }
        if (sec0[j] > second_val) second_val = sec0[j];
    }
    inline for (0..8) |j| {
        const v1 = max1[j];
        if (v1 > best_val or (v1 == best_val and idx1[j] < best_idx)) {
            second_val = best_val;
            best_val = v1;
            best_idx = idx1[j];
        } else if (v1 > second_val) {
            second_val = v1;
        }
        if (sec1[j] > second_val) second_val = sec1[j];
    }

    while (i < x.len) : (i += 1) {
        if (x[i] > best_val) {
            second_val = best_val;
            best_val = x[i];
            best_idx = @intCast(i);
        } else if (x[i] > second_val) {
            second_val = x[i];
        }
    }

    const margin: f32 = if (!std.math.isFinite(best_val)) 0.0 else if (second_val > -std.math.inf(f32)) best_val - second_val else 10.0;
    return .{ .tok = best_idx, .margin = margin };
}

pub fn argmax(x: []const f32) u32 {
    return argmaxWithMargin(x).tok;
}

test "argmax correctness" {
    var arr: [1000]f32 = @splat(-100.0);
    arr[42] = 50.0;
    try std.testing.expectEqual(@as(u32, 42), argmax(&arr));

    arr[42] = -100.0;
    arr[999] = 100.0;
    try std.testing.expectEqual(@as(u32, 999), argmax(&arr));

    arr[999] = -100.0;
    arr[0] = 12.0;
    try std.testing.expectEqual(@as(u32, 0), argmax(&arr));

    arr[0] = -100.0;
    arr[7] = 88.0;
    try std.testing.expectEqual(@as(u32, 7), argmax(&arr));
}

test "DRY sampler penalty and sequence breaker" {
    const gpa = std.testing.allocator;
    var smp = try Sampler.init(gpa, 100, .{
        .dry_multiplier = 0.8,
        .dry_base = 2.0,
        .dry_allowed_length = 2,
        .dry_range = 1024,
    });
    defer smp.deinit(gpa);

    // Sequence: [1, 2, 3, 4, 1, 2]
    // Suffix [1, 2] matches earlier [1, 2], whose continuation is 3.
    const seq1 = [_]u32{ 1, 2, 3, 4, 1, 2 };
    for (seq1) |t| smp.accept(t);

    var logits: [100]f32 = @splat(10.0);
    smp.applyDry(&logits);

    // Token 3 should be penalized by 0.8 * (2.0^0) = 0.8 -> 9.2
    try std.testing.expectApproxEqAbs(@as(f32, 9.2), logits[3], 1e-4);
    // Other tokens like 4 or 5 should remain 10.0
    try std.testing.expectEqual(@as(f32, 10.0), logits[4]);
    try std.testing.expectEqual(@as(f32, 10.0), logits[5]);

    // Now accept token 3 so sequence is [1, 2, 3, 4, 1, 2, 3]
    smp.accept(3);
    var logits2: [100]f32 = @splat(10.0);
    smp.applyDry(&logits2);

    // Suffix [1, 2, 3] matches earlier [1, 2, 3] of length 3, continuation is 4.
    // Penalty is 0.8 * (2.0^(3-2)) = 1.6 -> 8.4
    try std.testing.expectApproxEqAbs(@as(f32, 8.4), logits2[4], 1e-4);

    // Test sequence breaker: mark token 4 as breaker
    smp.addBreaker(4);
    var logits3: [100]f32 = @splat(10.0);
    smp.applyDry(&logits3);
    // Token 4 is a breaker, so it should NOT be penalized
    try std.testing.expectEqual(@as(f32, 10.0), logits3[4]);
}

test "min_p sampler prunes low probability candidates" {
    const gpa = std.testing.allocator;
    var smp = try Sampler.init(gpa, 10, .{
        .temp = 1.0,
        .top_k = 10,
        .top_p = 1.0,
        .min_p = 0.10, // prunes candidates with p < 0.10 * p_max
        .repeat_penalty = 1.0,
    });
    defer smp.deinit(gpa);

    // Token 0: logit 10.0 (p_rel = exp(0) = 1.0)
    // Token 1: logit 9.0  (p_rel = exp(-1) = ~0.368 > 0.10 -> kept)
    // Token 2: logit 6.0  (p_rel = exp(-4) = ~0.018 < 0.10 -> pruned)
    // Token 3: logit 1.0  (p_rel = exp(-9) < 0.10 -> pruned)
    var logits: [10]f32 = @splat(-50.0);
    logits[0] = 10.0;
    logits[1] = 9.0;
    logits[2] = 6.0;
    logits[3] = 1.0;

    // Sample 50 times: only token 0 or 1 should EVER be selected.
    for (0..50) |_| {
        var copy = logits;
        const tok = smp.sample(&copy);
        try std.testing.expect(tok == 0 or tok == 1);
    }
}

test "XTC sampler excludes top choice when viable alternatives exist" {
    const gpa = std.testing.allocator;
    var smp = try Sampler.init(gpa, 10, .{
        .temp = 1.0,
        .top_k = 10,
        .top_p = 1.0,
        .min_p = 0.0,
        .xtc_probability = 1.0, // 100% trigger chance
        .xtc_threshold = 0.15,
        .xtc_min_keep = 1,
    });
    defer smp.deinit(gpa);

    // Case 1: Multiple tokens exceed xtc_threshold:
    // Token 0: logit 10.0 (top choice ~60% probability)
    // Token 1: logit 9.3  (second choice ~30% probability >= 0.15)
    // Token 2: logit 7.0  (third choice ~3% probability < 0.15)
    var logits: [10]f32 = @splat(-50.0);
    logits[0] = 10.0;
    logits[1] = 9.3;
    logits[2] = 7.0;

    // With xtc_probability = 1.0, token 0 MUST be excluded!
    for (0..30) |_| {
        var copy = logits;
        const tok = smp.sample(&copy);
        // Token 0 must NOT be sampled; token 1 or 2 should be sampled
        try std.testing.expect(tok != 0);
        try std.testing.expect(tok == 1 or tok == 2);
    }

    // Case 2: No viable alternative >= xtc_threshold (coherence safeguard):
    // Token 0: logit 10.0 (~95% probability)
    // Token 1: logit 6.0  (~1.8% probability < 0.15)
    var logits_clear: [10]f32 = @splat(-50.0);
    logits_clear[0] = 10.0;
    logits_clear[1] = 6.0;

    // XTC must NOT trigger because pos_last == 0 (no alternative >= 0.15)
    for (0..30) |_| {
        var copy = logits_clear;
        const tok = smp.sample(&copy);
        try std.testing.expectEqual(@as(u32, 0), tok);
    }
}

test "sampler handles NaN, all -inf, -inf masking with XTC=0, and SIMD same-lane top2 margin" {
    const gpa = std.testing.allocator;
    const neg_inf = -std.math.inf(f32);
    const nan = std.math.nan(f32);

    // 1. argmaxWithMargin: same-lane top-2 (idx 3 and idx 19) + NaN in lane 0
    var vec: [32]f32 = @splat(-50.0);
    vec[0] = nan;
    vec[3] = 10.0;
    vec[19] = 9.75;
    vec[24] = 5.0;
    const res = argmaxWithMargin(&vec);
    try std.testing.expectEqual(@as(u32, 3), res.tok);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), res.margin, 1e-6);

    // 2. all -inf returns finite margin 0.0
    var all_inf: [20]f32 = @splat(neg_inf);
    const res_inf = argmaxWithMargin(&all_inf);
    try std.testing.expectEqual(@as(f32, 0.0), res_inf.margin);

    // 3. sampleWithMargin skips NaN (top_k < len and top_k == 0) and handles all -inf
    var smp = try Sampler.init(gpa, 16, .{
        .temp = 1.0,
        .top_k = 4,
        .top_p = 1.0,
        .min_p = 0.0,
        .xtc_probability = 1.0,
        .xtc_threshold = 0.0, // must NOT allow selecting -inf tokens
        .xtc_min_keep = 1,
    });
    defer smp.deinit(gpa);

    const logits = [_]f32{ nan, 2.0, neg_inf, neg_inf, 1.5, neg_inf, neg_inf, neg_inf };
    for (0..20) |_| {
        var copy = logits;
        const tok = smp.sample(&copy);
        try std.testing.expect(tok == 1 or tok == 4);
    }

    smp.p.top_k = 0; // full sort branch
    for (0..20) |_| {
        var copy = logits;
        const tok = smp.sample(&copy);
        try std.testing.expect(tok == 1 or tok == 4);
    }

    var inf_logits = [_]f32{ neg_inf, neg_inf, neg_inf, neg_inf };
    const sr_inf = smp.sampleWithMargin(&inf_logits);
    try std.testing.expectEqual(@as(f32, 0.0), sr_inf.margin);

    // 4. applyDry with dry_allowed_length=0 and large multiplier stays finite; applyPenalty guards 0 & OOB
    smp.p.dry_multiplier = 3.0;
    smp.p.dry_base = 2.0;
    smp.p.dry_allowed_length = 0;
    smp.p.dry_range = 1024;
    smp.p.repeat_penalty = 0.0;
    for (0..100) |step_i| smp.accept(@intCast(step_i % 2));
    smp.accept(999); // OOB recent token
    var dry_logits = [_]f32{ 1.0, 2.0, 3.0, neg_inf };
    smp.applyPenalty(&dry_logits);
    smp.applyDry(&dry_logits);
    try std.testing.expect(std.math.isFinite(dry_logits[0]));
    try std.testing.expect(std.math.isFinite(dry_logits[1]));
    try std.testing.expectEqual(neg_inf, dry_logits[3]);
}

test "CandidateTree.findAlternative picks highest score and PromptLookup finds periodic repeats" {
    var tree = CandidateTree.init();
    tree.branches[0] = .{ .tokens = .{ 8, 9, 0, 0, 0, 0, 0, 0 }, .len = 2, .freq = 1, .score = 35 };
    tree.branches[1] = .{ .tokens = .{ 8, 10, 11, 0, 0, 0, 0, 0 }, .len = 3, .freq = 3, .score = 120 };
    tree.count = 2;

    const alt = tree.findAlternative(8).?;
    try std.testing.expectEqual(@as(u32, 120), alt.score);
    try std.testing.expectEqual(@as(u32, 10), alt.tokens[1]);

    // Periodic 2-token repeat [1, 2, 1, 2, 1, 2]
    const periodic = [_]u32{ 1, 2, 1, 2, 1, 2 };
    var draft: [2]u32 = undefined;
    const n = PromptLookup.find(&periodic, 2, &draft);
    try std.testing.expectEqual(@as(usize, 2), n);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, &draft);
}

test "Sampler fast min_p pre-filter with top_k == 0 matches full-sort reference" {
    const gpa = std.testing.allocator;
    const vocab = 4096;

    var base_logits = try gpa.alloc(f32, vocab);
    defer gpa.free(base_logits);
    var ref_cand = try gpa.alloc(Cand, vocab);
    defer gpa.free(ref_cand);

    var prng = std.Random.DefaultPrng.init(1337);
    for (0..vocab) |i| base_logits[i] = prng.random().floatNorm(f32) * 1.5;
    base_logits[17] = 7.5;
    base_logits[404] = 6.9;
    base_logits[1234] = 5.2;
    base_logits[2025] = 4.6;
    base_logits[3000] = -std.math.inf(f32);

    for ([_]f32{ 1.0, 0.9 }) |top_p| {
        for ([_]u64{ 11, 29, 77 }) |seed| {
            var smp = try Sampler.init(gpa, vocab, .{
                .temp = 0.8,
                .top_k = 0,
                .top_p = top_p,
                .min_p = 0.05,
                .repeat_penalty = 1.0,
                .seed = seed,
            });
            defer smp.deinit(gpa);

            const logits_fast = try gpa.dupe(f32, base_logits);
            defer gpa.free(logits_fast);
            const got = smp.sampleWithMargin(logits_fast);

            // Reference full-sort implementation over all non-NaN logits
            var n_ref: usize = 0;
            for (base_logits, 0..) |v, i| {
                if (std.math.isNan(v)) continue;
                ref_cand[n_ref] = .{ .id = @intCast(i), .v = v };
                n_ref += 1;
            }
            std.mem.sort(Cand, ref_cand[0..n_ref], {}, Sampler.gt);
            var finite_n: usize = 1;
            while (finite_n < n_ref and ref_cand[finite_n].v > -std.math.inf(f32)) : (finite_n += 1) {}
            const c = ref_cand[0..finite_n];
            const mx = c[0].v;
            const ref_margin = mx - c[1].v;
            var keep = finite_n;
            if (top_p < 1.0) {
                var tot: f32 = 0;
                for (c) |e| tot += @exp(e.v - mx);
                var acc: f32 = 0;
                for (c, 0..) |e, idx| {
                    acc += @exp(e.v - mx);
                    if (acc >= top_p * tot) {
                        keep = idx + 1;
                        break;
                    }
                }
            }
            for (c[0..keep], 0..) |e, idx| {
                if (@exp(e.v - mx) < 0.05) {
                    keep = @max(idx, 1);
                    break;
                }
            }
            var tot_prob: f32 = 0;
            for (c[0..keep]) |*e| {
                e.v = @exp((e.v - mx) / 0.8);
                tot_prob += e.v;
            }
            var ref_rng = std.Random.DefaultPrng.init(seed);
            var r = ref_rng.random().float(f32) * tot_prob;
            var expected_tok: u32 = c[0].id;
            for (c[0..keep]) |e| {
                if (e.v > 0) expected_tok = e.id;
                r -= e.v;
                if (r <= 0 and e.v > 0) break;
            } else expected_tok = c[keep - 1].id;

            try std.testing.expectEqual(expected_tok, got.tok);
            try std.testing.expectEqual(ref_margin, got.margin);
        }
    }

    // Subnormal tiny positive temp falls back cleanly to argmax instead of 0.0 * +inf = NaN
    {
        var smp = try Sampler.init(gpa, 16, .{ .temp = 1e-40, .top_k = 0 });
        defer smp.deinit(gpa);
        var l: [16]f32 = @splat(-5.0);
        l[11] = 2.5;
        const r = smp.sampleWithMargin(&l);
        try std.testing.expectEqual(@as(u32, 11), r.tok);
        try std.testing.expect(std.math.isFinite(r.margin));
    }

    // SIMD argmaxWithMargin breaks exact ties by lowest index and yields zero margin across lanes
    {
        var l: [20]f32 = @splat(-1.0);
        l[1] = 5.0;
        l[8] = 5.0;
        const r = argmaxWithMargin(&l);
        try std.testing.expectEqual(@as(u32, 1), r.tok);
        try std.testing.expectEqual(@as(f32, 0.0), r.margin);

        var l2: [24]f32 = @splat(-2.0);
        l2[7] = 6.0;
        l2[0] = 5.5;
        l2[9] = 6.0;
        const r2 = argmaxWithMargin(&l2);
        try std.testing.expectEqual(@as(u32, 7), r2.tok);
        try std.testing.expectEqual(@as(f32, 0.0), r2.margin);

        var l3: [24]f32 = @splat(-2.0);
        l3[0] = 6.0;
        l3[9] = 6.0;
        const r3 = argmaxWithMargin(&l3);
        try std.testing.expectEqual(@as(u32, 0), r3.tok);
        try std.testing.expectEqual(@as(f32, 0.0), r3.margin);
    }
}
