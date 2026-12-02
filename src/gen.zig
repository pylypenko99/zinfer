//! Generation loop shared by the CLI and the HTTP server: sampling plus
//! n-gram or draft-model speculative decoding, with timing stats.
const std = @import("std");
const model_mod = @import("model.zig");
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const sampler_mod = @import("sampler.zig");
pub const grammar_mod = @import("grammar.zig");

/// Global flag for graceful interrupt (SIGINT/Ctrl+C) during generation.
pub var interrupted: std.atomic.Value(bool) = std.atomic.Value(bool).init(false);

/// Monotonic stopwatch on the Io awake clock.
pub const Timer = struct {
    io: std.Io,
    last: std.Io.Timestamp,

    pub fn start(io: std.Io) Timer {
        return .{ .io = io, .last = std.Io.Clock.awake.now(io) };
    }

    pub fn read(t: *const Timer) u64 {
        return @intCast(t.last.durationTo(std.Io.Clock.awake.now(t.io)).nanoseconds);
    }

    pub fn lap(t: *Timer) u64 {
        const now = std.Io.Clock.awake.now(t.io);
        const ns: u64 = @intCast(t.last.durationTo(now).nanoseconds);
        t.last = now;
        return ns;
    }
};

pub const Stats = struct {
    n_prompt: usize = 0,
    /// Prompt tokens reused from the cache instead of being processed.
    n_cached: usize = 0,
    n_gen: usize = 0,
    n_drafted: usize = 0,
    n_accepted: usize = 0,
    t_prompt_ns: u64 = 0,
    t_gen_ns: u64 = 0,
};

pub const max_stop_seqs: usize = 8;

/// Buffers incomplete trailing UTF-8 bytes across token boundaries so every
/// emitted chunk contains whole UTF-8 codepoints (or single invalid bytes).
pub const Utf8StreamBuf = struct {
    buf: [4]u8 = undefined,
    len: u8 = 0,

    pub fn feed(u: *Utf8StreamBuf, bytes: []const u8, ctx: anytype, comptime emitFn: fn (@TypeOf(ctx), []const u8) anyerror!void) !void {
        var i: usize = 0;
        while (i < bytes.len) {
            if (u.len > 0) {
                u.buf[u.len] = bytes[i];
                u.len += 1;
                i += 1;
                const needed = std.unicode.utf8ByteSequenceLength(u.buf[0]) catch {
                    try emitFn(ctx, u.buf[0..1]);
                    u.len = 0;
                    continue;
                };
                if (u.len >= needed) {
                    try emitFn(ctx, u.buf[0..needed]);
                    u.len = 0;
                }
                continue;
            }
            const needed = std.unicode.utf8ByteSequenceLength(bytes[i]) catch 1;
            if (i + needed <= bytes.len) {
                var end = i + needed;
                while (end < bytes.len) {
                    const next_needed = std.unicode.utf8ByteSequenceLength(bytes[end]) catch 1;
                    if (end + next_needed <= bytes.len) {
                        end += next_needed;
                    } else break;
                }
                try emitFn(ctx, bytes[i..end]);
                i = end;
            } else {
                const avail = bytes.len - i;
                @memcpy(u.buf[0..avail], bytes[i..]);
                u.len = @intCast(avail);
                break;
            }
        }
    }

    pub fn flush(u: *Utf8StreamBuf, ctx: anytype, comptime emitFn: fn (@TypeOf(ctx), []const u8) anyerror!void) !void {
        if (u.len > 0) {
            try emitFn(ctx, u.buf[0..u.len]);
            u.len = 0;
        }
    }
};

/// Buffers only the shortest necessary trailing bytes that could begin a stop
/// sequence, emitting all confirmed text immediately and stopping at the earliest match.
pub const StopMatcher = struct {
    gpa: std.mem.Allocator,
    stops: []const []const u8,
    pending: std.ArrayList(u8) = .empty,
    max_len: usize = 0,

    pub fn init(gpa: std.mem.Allocator, stops: []const []const u8) StopMatcher {
        var mx: usize = 0;
        for (stops) |s| mx = @max(mx, s.len);
        return .{ .gpa = gpa, .stops = stops, .max_len = mx };
    }

    pub fn deinit(m: *StopMatcher) void {
        m.pending.deinit(m.gpa);
    }

    /// Feeds `piece` and emits confirmed bytes to `sink`. Returns `true` if a
    /// stop sequence matched (text before the earliest match is emitted).
    pub fn feed(m: *StopMatcher, piece: []const u8, sink: anytype) !bool {
        if (m.max_len == 0) {
            try sink.emit(piece);
            return false;
        }
        try m.pending.appendSlice(m.gpa, piece);
        const buf = m.pending.items;

        var earliest: ?usize = null;
        for (m.stops) |s| {
            if (s.len == 0) continue;
            if (std.mem.indexOf(u8, buf, s)) |idx| {
                if (earliest == null or idx < earliest.?) earliest = idx;
            }
        }
        if (earliest) |pos| {
            if (pos > 0) try sink.emit(buf[0..pos]);
            m.pending.clearRetainingCapacity();
            return true;
        }

        var keep_tail: usize = 0;
        for (m.stops) |s| {
            if (s.len <= 1) continue;
            var k = @min(buf.len, s.len - 1);
            while (k > keep_tail) : (k -= 1) {
                if (std.mem.eql(u8, buf[buf.len - k ..], s[0..k])) {
                    keep_tail = k;
                    break;
                }
            }
        }
        const emit_len = buf.len - keep_tail;
        if (emit_len > 0) {
            try sink.emit(buf[0..emit_len]);
            if (keep_tail > 0) std.mem.copyForwards(u8, m.pending.items[0..keep_tail], m.pending.items[emit_len..]);
            m.pending.items.len = keep_tail;
        }
        return false;
    }

    pub fn flush(m: *StopMatcher, sink: anytype) !void {
        if (m.pending.items.len > 0) {
            try sink.emit(m.pending.items);
            m.pending.clearRetainingCapacity();
        }
    }
};

pub const Gen = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    st: *model_mod.State,
    tok: *const Tokenizer,
    smp: *sampler_mod.Sampler,
    /// Speculative lookahead: n-gram prompt lookup, or the draft model if set.
    draft_k: usize = 0,
    /// Whether to dynamically tune lookahead based on real-time acceptance rate.
    draft_adaptive: bool = true,
    /// Draft model state and sampler; between rounds its cache mirrors `st`.
    draft_st: ?*model_mod.State = null,
    draft_smp: ?*sampler_mod.Sampler = null,
    /// Grammar / JSON schema constrained decoding validator.
    json_validator: ?grammar_mod.JsonValidator = null,
    /// Optional stop sequences checked across generated token boundaries.
    stop_seqs: []const []const u8 = &.{},
    stopped_by_seq: bool = false,
    stats: Stats = .{},
    /// Tokens in the target cache, in order (`st.pos` of them).
    cached: std.ArrayList(u32) = .empty,
    /// Short-conv states saved by `runPrompt` at the end of the last prompt:
    /// entry i is the state at position `snap_pos + i`. Attention caches can
    /// be cut at any position, short-conv state only where it was saved.
    snaps: []f32 = &.{},
    snap_pos: usize = 0,
    n_snaps: usize = 0,
    prompt_cache_save: ?[]const u8 = null,

    pub fn deinit(g: *Gen) void {
        g.cached.deinit(g.gpa);
        g.gpa.free(g.snaps);
    }

    fn resetGrammar(g: *Gen) void {
        if (g.json_validator) |*jv| {
            jv.* = if (jv.is_object_only) .initObjectOnly() else .initAny();
        }
    }

    /// Forget the context of both models and the repeat-penalty history.
    pub fn reset(g: *Gen) void {
        g.st.reset();
        if (g.draft_st) |d| d.reset();
        g.smp.reset();
        g.cached.clearRetainingCapacity();
        g.n_snaps = 0;
        g.resetGrammar();
    }

    /// Feed `input` after the current context, then sample up to `n` tokens,
    /// passing each token's bytes to `sink.emit`. Returns the end-of-generation
    /// token if one was sampled (it is not yet in the KV cache).
    pub fn run(g: *Gen, input: []const u32, n: usize, sink: anytype) !?u32 {
        return g.generate(input, 0, false, n, sink);
    }

    /// `reset` followed by `run(prompt)` for a request that carries the whole
    /// conversation, except that the prefix shared with the cached context is
    /// kept and only the rest of `prompt` is processed.
    pub fn runPrompt(g: *Gen, prompt: []const u32, n: usize, sink: anytype) !?u32 {
        const keep = g.reusablePrefix(prompt);
        g.truncate(keep);
        g.smp.reset();
        return g.generate(prompt, keep, g.st.conv_state.len > 0, n, sink);
    }

    /// Longest cached prefix of `prompt` both caches can be cut back to. At
    /// least one prompt token stays to be processed: its logits start the
    /// generation.
    fn reusablePrefix(g: *const Gen, prompt: []const u32) usize {
        if (prompt.len == 0) return 0;
        // If sliding-window attention has wrapped around, earlier keys are overwritten in ring buffer
        if (g.st.model.cfg.swa_window > 0 and g.st.pos > g.st.model.cfg.swa_window) return 0;
        if (g.draft_st) |d| {
            if (d.model.cfg.swa_window > 0 and d.pos > d.model.cfg.swa_window) return 0;
        }
        const shared = std.mem.indexOfDiff(u32, g.cached.items, prompt) orelse prompt.len;
        var limit = @min(shared, prompt.len - 1);
        if (g.draft_st) |d| limit = @min(limit, d.pos);
        if (g.st.conv_state.len == 0 or limit == g.st.pos) return limit;
        if (g.n_snaps == 0 or limit < g.snap_pos) return 0;
        return g.snap_pos + @min(limit - g.snap_pos, g.n_snaps - 1);
    }

    /// Cut both caches back to `keep` tokens, a position from `reusablePrefix`.
    fn truncate(g: *Gen, keep: usize) void {
        if (keep == g.st.pos) return;
        if (keep == 0) return g.reset();
        const sz = g.st.conv_state.len;
        if (sz == 0) {
            g.st.truncate(keep, &.{});
        } else {
            g.st.truncate(keep, g.snaps[(keep - g.snap_pos) * sz ..][0..sz]);
            // Later snapshots belong to the discarded continuation.
            g.n_snaps = keep - g.snap_pos + 1;
        }
        // The draft mirrors the target cache and has no short-conv layers.
        if (g.draft_st) |d| {
            if (keep <= d.pos) d.truncate(keep, &.{}) else {
                g.reset();
                return;
            }
        }
        g.cached.shrinkRetainingCapacity(keep);
    }

    pub const CacheHeader = extern struct {
        magic: [8]u8 = "ZINFCACH".*,
        version: u32 = 2,
        arch: u32,
        n_layers: u32,
        dim: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        key_length_swa: u32,
        vocab: u32,
        kv_format: u32,
        swa_window: u32,
        n_rot: u32,
        shared_kv_layers: u32,
        ctx_train: u32,
        bmax: u32,
        _pad: u32 = 0,
        pos: u64,
        n_tokens: u64,
        conv_len: u64,
        snap_pos: u64,
        n_snaps: u64,

        comptime {
            std.debug.assert(@sizeOf(CacheHeader) == 8 + 16 * 4 + 5 * 8);
        }
    };

    fn kvCacheTiles(pos: usize, is_swa: bool, max_tiles: usize) usize {
        if (pos == 0) return 0;
        const tiles = (pos + model_mod.kv_tile - 1) / model_mod.kv_tile;
        return if (is_swa) @min(max_tiles, tiles) else tiles;
    }

    pub fn saveCache(g: *Gen, path: []const u8) !void {
        const file = try std.Io.Dir.cwd().createFile(g.io, path, .{});
        defer file.close(g.io);
        var buf: [64 * 1024]u8 = undefined;
        var writer = file.writer(g.io, &buf);

        const st = g.st;
        const c = &st.model.cfg;
        const hdr: CacheHeader = .{
            .arch = @intFromEnum(c.arch),
            .n_layers = @intCast(c.n_layers),
            .dim = @intCast(c.dim),
            .n_heads = @intCast(c.n_heads),
            .n_kv_heads = @intCast(c.n_kv_heads),
            .head_dim = @intCast(c.head_dim),
            .key_length_swa = @intCast(c.key_length_swa),
            .vocab = @intCast(c.vocab),
            .kv_format = @intFromEnum(st.cache_type),
            .swa_window = @intCast(c.swa_window),
            .n_rot = @intCast(c.n_rot),
            .shared_kv_layers = @intCast(c.shared_kv_layers),
            .ctx_train = @intCast(c.ctx_train),
            .bmax = @intCast(st.bmax),
            .pos = @intCast(st.pos),
            .n_tokens = @intCast(g.cached.items.len),
            .conv_len = @intCast(st.conv_state.len),
            .snap_pos = @intCast(g.snap_pos),
            .n_snaps = @intCast(g.n_snaps),
        };
        var hasher = std.hash.XxHash64.init(0);
        hasher.update(std.mem.asBytes(&hdr));
        try writer.interface.writeAll(std.mem.asBytes(&hdr));

        if (g.cached.items.len > 0) {
            const slice = std.mem.sliceAsBytes(g.cached.items);
            hasher.update(slice);
            try writer.interface.writeAll(slice);
        }
        if (st.conv_state.len > 0) {
            const slice = std.mem.sliceAsBytes(st.conv_state);
            hasher.update(slice);
            try writer.interface.writeAll(slice);
            if (g.n_snaps > 0) {
                const snap_slice = std.mem.sliceAsBytes(g.snaps[0 .. g.n_snaps * st.conv_state.len]);
                hasher.update(snap_slice);
                try writer.interface.writeAll(snap_slice);
            }
        }

        for (st.model.layers) |*L| {
            switch (L.mixer) {
                .attention => |*A| {
                    if (!A.has_kv) continue;
                    const h_dim = if (A.head_dim > 0) A.head_dim else c.head_dim;
                    const tb_k = st.cache_type.kTileBytes(h_dim);
                    const tb_v = st.cache_type.vTileBytes(h_dim);
                    const is_swa = A.swa and c.swa_window > 0;
                    const max_tiles = st.slot_tiles[A.kv_slot];
                    const tiles = kvCacheTiles(st.pos, is_swa, max_tiles);
                    const k_bytes_per_head = tiles * tb_k;
                    const v_bytes_per_head = tiles * tb_v;
                    for (0..A.n_kv_heads) |kh| {
                        const base_k = st.cacheIndex(A.kv_slot, kh);
                        const base_v = st.vCacheIndex(A.kv_slot, kh);
                        const k_slice = st.k_cache[base_k .. base_k + k_bytes_per_head];
                        const v_slice = st.v_cache[base_v .. base_v + v_bytes_per_head];
                        hasher.update(k_slice);
                        try writer.interface.writeAll(k_slice);
                        hasher.update(v_slice);
                        try writer.interface.writeAll(v_slice);
                    }
                },
                .shortconv => {},
            }
        }
        const checksum = hasher.final();
        try writer.interface.writeAll(std.mem.asBytes(&checksum));
        try writer.interface.flush();
    }

    pub fn loadCache(g: *Gen, path: []const u8) !void {
        const file = try std.Io.Dir.cwd().openFile(g.io, path, .{});
        defer file.close(g.io);
        var buf: [64 * 1024]u8 = undefined;
        var reader = file.reader(g.io, &buf);

        var hdr: CacheHeader = undefined;
        reader.interface.readSliceAll(std.mem.asBytes(&hdr)) catch |e| switch (e) {
            error.EndOfStream => return error.InvalidCache,
            else => return e,
        };

        if (!std.mem.eql(u8, &hdr.magic, "ZINFCACH") or hdr.version != 2) return error.InvalidCache;

        var hasher = std.hash.XxHash64.init(0);
        hasher.update(std.mem.asBytes(&hdr));

        const st = g.st;
        const c = &st.model.cfg;
        if (hdr.arch != @intFromEnum(c.arch) or
            hdr.n_layers != c.n_layers or
            hdr.dim != c.dim or
            hdr.n_heads != c.n_heads or
            hdr.n_kv_heads != c.n_kv_heads or
            hdr.head_dim != c.head_dim or
            hdr.key_length_swa != c.key_length_swa or
            hdr.vocab != c.vocab or
            hdr.kv_format != @intFromEnum(st.cache_type) or
            hdr.swa_window != c.swa_window or
            hdr.n_rot != c.n_rot or
            hdr.shared_kv_layers != c.shared_kv_layers or
            hdr.ctx_train != c.ctx_train or
            (c.swa_window > 0 and hdr.bmax != st.bmax))
        {
            return error.IncompatibleCache;
        }

        if (hdr.pos > st.ctx) return error.ContextFull;
        if (hdr.n_tokens != hdr.pos) return error.InvalidCache;
        if (hdr.conv_len != st.conv_state.len) return error.IncompatibleCache;
        if (hdr.n_snaps > model_mod.max_spec + 1) return error.InvalidCache;

        g.reset();
        errdefer g.reset();
        try g.cached.resize(g.gpa, @intCast(hdr.n_tokens));
        if (hdr.n_tokens > 0) {
            const slice = std.mem.sliceAsBytes(g.cached.items);
            reader.interface.readSliceAll(slice) catch |e| switch (e) {
                error.EndOfStream => return error.InvalidCache,
                else => return e,
            };
            hasher.update(slice);
            for (g.cached.items) |t| if (t >= c.vocab) return error.InvalidCache;
        }
        if (st.conv_state.len > 0) {
            const slice = std.mem.sliceAsBytes(st.conv_state);
            reader.interface.readSliceAll(slice) catch |e| switch (e) {
                error.EndOfStream => return error.InvalidCache,
                else => return e,
            };
            hasher.update(slice);
            if (hdr.n_snaps > 0) {
                const n_snaps: usize = @intCast(hdr.n_snaps);
                const snap_elems = n_snaps * st.conv_state.len;
                if (g.snaps.len < snap_elems) {
                    if (g.snaps.len > 0) g.gpa.free(g.snaps);
                    g.snaps = try g.gpa.alloc(f32, (model_mod.max_spec + 1) * st.conv_state.len);
                }
                const snap_slice = std.mem.sliceAsBytes(g.snaps[0..snap_elems]);
                reader.interface.readSliceAll(snap_slice) catch |e| switch (e) {
                    error.EndOfStream => return error.InvalidCache,
                    else => return e,
                };
                hasher.update(snap_slice);
                g.snap_pos = @intCast(hdr.snap_pos);
                g.n_snaps = n_snaps;
            }
        }

        const pos: usize = @intCast(hdr.pos);
        for (st.model.layers) |*L| {
            switch (L.mixer) {
                .attention => |*A| {
                    if (!A.has_kv) continue;
                    const h_dim = if (A.head_dim > 0) A.head_dim else c.head_dim;
                    const tb_k = st.cache_type.kTileBytes(h_dim);
                    const tb_v = st.cache_type.vTileBytes(h_dim);
                    const is_swa = A.swa and c.swa_window > 0;
                    const max_tiles = st.slot_tiles[A.kv_slot];
                    const tiles = kvCacheTiles(pos, is_swa, max_tiles);
                    const k_bytes_per_head = tiles * tb_k;
                    const v_bytes_per_head = tiles * tb_v;
                    for (0..A.n_kv_heads) |kh| {
                        const base_k = st.cacheIndex(A.kv_slot, kh);
                        const base_v = st.vCacheIndex(A.kv_slot, kh);
                        const k_slice = st.k_cache[base_k .. base_k + k_bytes_per_head];
                        const v_slice = st.v_cache[base_v .. base_v + v_bytes_per_head];
                        reader.interface.readSliceAll(k_slice) catch |e| switch (e) {
                            error.EndOfStream => return error.InvalidCache,
                            else => return e,
                        };
                        hasher.update(k_slice);
                        reader.interface.readSliceAll(v_slice) catch |e| switch (e) {
                            error.EndOfStream => return error.InvalidCache,
                            else => return e,
                        };
                        hasher.update(v_slice);
                    }
                },
                .shortconv => {},
            }
        }

        var stored_checksum: u64 = undefined;
        reader.interface.readSliceAll(std.mem.asBytes(&stored_checksum)) catch |e| switch (e) {
            error.EndOfStream => return error.InvalidCache,
            else => return e,
        };
        if (stored_checksum != hasher.final()) return error.InvalidCacheChecksum;
        st.pos = pos;
        for (g.cached.items) |t| g.smp.accept(t);
        if (g.draft_st) |d| {
            d.reset();
            if (g.cached.items.len > 0) _ = try d.forwardN(g.cached.items, 0);
        }
    }

    /// Feed `prompt[keep..]` to a cache that ends with `prompt[0..keep]`, then
    /// sample as `run` does. With `snapshot`, the short-conv states at the end
    /// of the prompt are saved for the next `runPrompt`.
    fn generate(g: *Gen, prompt: []const u32, keep: usize, snapshot: bool, n: usize, sink: anytype) !?u32 {
        if (prompt.len == 0) return null;
        std.debug.assert(g.cached.items.len == g.st.pos and keep < prompt.len);
        g.resetGrammar();
        const base = g.st.pos - keep;
        var history: std.ArrayList(u32) = .empty;
        defer history.deinit(g.gpa);
        const eog = g.decode(prompt, keep, snapshot, n, sink, &history) catch |e| {
            // Preserve valid prefix on context-full or client/sink disconnect when caches are synced.
            const is_sink_abort = e == error.BrokenPipe or e == error.ConnectionResetByPeer or e == error.ConnectionAborted or e == error.WriteFailed;
            const draft_ok = g.draft_st == null or g.draft_st.?.pos == g.st.pos;
            const synced = g.st.pos >= base and g.st.pos - base <= history.items.len and draft_ok;
            if ((e == error.ContextFull or is_sink_abort) and synced) {
                g.cached.shrinkRetainingCapacity(base);
                g.cached.appendSlice(g.gpa, history.items[0 .. g.st.pos - base]) catch g.reset();
            } else {
                g.reset();
            }
            return e;
        };
        // Tokens enter the cache in `history` order, so it holds a prefix of it.
        g.cached.shrinkRetainingCapacity(base);
        g.cached.appendSlice(g.gpa, history.items[0 .. g.st.pos - base]) catch |e| {
            g.reset();
            return e;
        };
        return eog;
    }

    /// Prefill with the last few tokens as one small batch: its short-conv
    /// checkpoints become the snapshots `runPrompt` can cut back to. Clients
    /// diverge from the cached context right there: a prompt ends with the
    /// assistant header (and `<think>`), the next request with the stored reply.
    fn prefillSnapshots(g: *Gen, feed: []const u32) ![]f32 {
        if (g.st.pos + feed.len > g.st.ctx) return error.ContextFull;
        const tail = @min(feed.len, model_mod.max_spec);
        if (feed.len > tail) _ = try g.st.forwardN(feed[0 .. feed.len - tail], 0);
        const logits = try g.st.forward(feed[feed.len - tail ..]);
        const sz = g.st.conv_state.len;
        if (g.snaps.len == 0) g.snaps = try g.gpa.alloc(f32, (model_mod.max_spec + 1) * sz);
        for (0..tail + 1) |t| @memcpy(g.snaps[t * sz ..][0..sz], g.st.convCheckpointState(t));
        g.snap_pos = g.st.pos - tail;
        g.n_snaps = tail + 1;
        return logits;
    }

    pub const AdaptiveDraft = struct {
        cur_k: usize,
        max_k: usize,
        min_k: usize = 1,
        consecutive_rejections: usize = 0,
        cooldown_steps: usize = 0,
        last_margin: f32 = 2.0,

        pub fn init(max_k: usize) AdaptiveDraft {
            return .{
                .cur_k = @min(max_k, 3),
                .max_k = max_k,
                .last_margin = 2.0,
            };
        }

        pub fn recordMargin(self: *AdaptiveDraft, margin: f32) void {
            self.last_margin = margin;
        }

        /// Returns target draft length for this round based on both acceptance history
        /// and real-time entropy margin of the logits.
        pub fn nextDraft(self: *AdaptiveDraft) usize {
            if (self.cooldown_steps > 0) {
                self.cooldown_steps -= 1;
                return 0;
            }
            // Entropy-adaptive scaling:
            // High margin (low entropy): model is very confident, expand lookahead up to max_k.
            // Low margin (high entropy): model is uncertain, contract to avoid wasted speculation.
            var target_k = self.cur_k;
            if (self.last_margin >= 3.0) {
                target_k = @min(self.max_k, @max(self.cur_k, 4));
            } else if (self.last_margin >= 1.8) {
                target_k = @min(self.max_k, @max(self.cur_k, 2));
            } else if (self.last_margin < 0.9) {
                target_k = @min(target_k, 1);
            }
            return target_k;
        }

        /// Feedback update after verification round.
        pub fn update(self: *AdaptiveDraft, accepted: usize, drafted: usize, margin: ?f32) void {
            if (margin) |m| self.last_margin = m;
            if (drafted == 0) return;

            if (accepted == drafted) {
                self.consecutive_rejections = 0;
                if (self.cur_k < self.max_k) self.cur_k += 1;
            } else if (accepted > 0) {
                self.consecutive_rejections = 0;
                if (accepted * 2 < drafted and self.cur_k > self.min_k) {
                    self.cur_k -= 1;
                }
            } else {
                self.consecutive_rejections += 1;
                if (self.cur_k > self.min_k) {
                    self.cur_k -= 1;
                }
                if (self.consecutive_rejections >= 2) {
                    self.cooldown_steps = 2;
                    self.consecutive_rejections = 0;
                    self.cur_k = @min(self.max_k, 2);
                }
            }
        }
    };

    fn decode(g: *Gen, prompt: []const u32, keep: usize, snapshot: bool, n: usize, sink: anytype, history: *std.ArrayList(u32)) !?u32 {
        const prev_disable_prune = g.st.disable_prune;
        if (g.json_validator != null) g.st.disable_prune = true;
        defer g.st.disable_prune = prev_disable_prune;
        g.stopped_by_seq = false;

        var stopper: StopMatcher = .init(g.gpa, g.stop_seqs);
        defer stopper.deinit();

        var timer: Timer = .start(g.io);
        const feed = prompt[keep..];
        const logits = if (snapshot) try g.prefillSnapshots(feed) else try g.st.forward(feed);
        // The draft mirrors the target cache; it needs no logits for the input.
        if (g.draft_st) |dst| _ = try dst.forwardN(feed, 0);
        g.stats.t_prompt_ns += timer.lap();
        g.stats.n_prompt += feed.len;
        g.stats.n_cached += keep;
        for (prompt) |t| g.smp.accept(t);
        try history.appendSlice(g.gpa, prompt);

        if (g.prompt_cache_save) |save_path| {
            // Populate cached prefix with prompt before saving
            g.cached.shrinkRetainingCapacity(g.st.pos - feed.len);
            try g.cached.appendSlice(g.gpa, feed);
            try g.saveCache(save_path);
            g.prompt_cache_save = null;
        }

        // Tokens emitted by this call: `n` limits every call on its own (0 = unlimited).
        const max_new = if (n == 0) std.math.maxInt(usize) else n;
        var n_run: usize = 0;
        if (g.json_validator) |*jv| {
            jv.applyMask(logits, g.tok, g.tok.eos);
        }
        var cur_tok = g.smp.sample(logits);
        if (g.tok.isEog(cur_tok)) {
            g.stats.t_gen_ns += timer.lap();
            return cur_tok;
        }
        if (try g.take(sink, history, cur_tok, &n_run, &stopper)) {
            g.stopped_by_seq = true;
            g.stats.t_gen_ns += timer.lap();
            return null;
        }

        const max_spec_draft = model_mod.max_spec - 1;
        var draft_buf: [max_spec_draft]u32 = undefined;
        var cand_buf: [model_mod.max_spec]u32 = undefined;
        var adaptive: AdaptiveDraft = .init(g.draft_k);
        var cand_tree: sampler_mod.CandidateTree = .init();
        var tree_pending_len: usize = 0;
        var tree_pending_buf: [sampler_mod.max_branch_len]u32 = undefined;

        while (n_run < max_new and g.st.pos < g.st.ctx) {
            if (interrupted.load(.monotonic)) {
                interrupted.store(false, .monotonic);
                break;
            }
            const current_max_k = if (g.draft_adaptive) adaptive.nextDraft() else g.draft_k;
            const max_draft = @min(current_max_k, max_spec_draft);
            const d = g.draft_st;
            // Invariant at round start: the draft cache ends just before
            // cur_tok, mirroring the target cache.
            const k = blk: {
                if (max_draft == 0) break :blk 0;
                if (d) |dst| {
                    if (g.st.pos + max_draft + 1 > g.st.ctx or dst.pos + max_draft + 1 > dst.ctx)
                        break :blk 0;
                    // Autoregressive draft: feed cur_tok, then each sampled
                    // token. Stop early on EOG (the target rejects it anyway).
                    var l = try dst.forward(&.{cur_tok});
                    var produced: usize = 0;
                    while (produced < max_draft) : (produced += 1) {
                        const t = g.draft_smp.?.sample(l);
                        if (g.tok.isEog(t)) break;
                        draft_buf[produced] = t;
                        if (produced + 1 < max_draft) l = try dst.forward(&.{t});
                    }
                    break :blk produced;
                }
                if (g.st.pos + max_draft + 2 <= g.st.ctx) {
                    if (tree_pending_len > 0) {
                        const avail = @min(tree_pending_len, max_draft);
                        @memcpy(draft_buf[0..avail], tree_pending_buf[0..avail]);
                        tree_pending_len = 0;
                        cand_tree.count = 0;
                        break :blk avail;
                    }
                    sampler_mod.PromptLookup.buildTree(history.items, max_draft, &cand_tree);
                    if (cand_tree.best()) |b| {
                        const avail = @min(b.len, max_draft);
                        @memcpy(draft_buf[0..avail], b.tokens[0..avail]);
                        break :blk avail;
                    }
                }
                break :blk 0;
            };

            if (k == 0) {
                tree_pending_len = 0;
                cand_tree.count = 0;
                const l = try g.st.forward(&.{cur_tok});
                // Keep the draft level with the target unless its round above
                // already consumed cur_tok (first draft sample was EOG).
                if (d) |dst| {
                    if (dst.pos < g.st.pos) _ = try dst.forwardN(&.{cur_tok}, 0);
                }
                if (g.json_validator) |*jv| {
                    jv.applyMask(l, g.tok, g.tok.eos);
                }
                const res = g.smp.sampleWithMargin(l);
                const next_tok = res.tok;
                if (g.draft_adaptive) adaptive.recordMargin(res.margin);
                if (g.tok.isEog(next_tok)) {
                    try stopper.flush(sink);
                    g.stats.t_gen_ns += timer.lap();
                    return next_tok;
                }
                if (try g.take(sink, history, next_tok, &n_run, &stopper)) {
                    g.stopped_by_seq = true;
                    g.stats.t_gen_ns += timer.lap();
                    return null;
                }
                cur_tok = next_tok;
            } else {
                g.stats.n_drafted += k;
                cand_buf[0] = cur_tok;
                @memcpy(cand_buf[1 .. 1 + k], draft_buf[0..k]);
                const total_cand = 1 + k;

                const all_logits = try g.st.forwardN(cand_buf[0..total_cand], total_cand);
                const vocab = g.st.model.cfg.vocab;

                var accepted_count: usize = 0;
                var next_cur: ?u32 = null;
                var last_margin: f32 = 2.0;

                while (accepted_count < k) : (accepted_count += 1) {
                    const l = all_logits[accepted_count * vocab ..][0..vocab];
                    if (g.json_validator) |*jv| {
                        jv.applyMask(l, g.tok, g.tok.eos);
                    }
                    const res = g.smp.sampleWithMargin(l);
                    const pred = res.tok;
                    last_margin = res.margin;
                    if (pred == draft_buf[accepted_count] and !g.tok.isEog(pred) and n_run < max_new) {
                        const hit_stop = try g.take(sink, history, pred, &n_run, &stopper);
                        g.stats.n_accepted += 1;
                        if (hit_stop) {
                            g.stopped_by_seq = true;
                            accepted_count += 1;
                            break;
                        }
                    } else {
                        next_cur = pred;
                        // Tree speculation: if target model diverged to an alternative hypothesis,
                        // seed the next round's draft from that hypothesis branch.
                        if (d == null and accepted_count == 0 and cand_tree.count > 0) {
                            if (cand_tree.findAlternative(pred)) |alt| {
                                if (alt.len > 1) {
                                    const tail_len = @min(alt.len - 1, max_spec_draft);
                                    @memcpy(tree_pending_buf[0..tail_len], alt.tokens[1 .. 1 + tail_len]);
                                    tree_pending_len = tail_len;
                                }
                            }
                        }
                        break;
                    }
                }

                if (!g.stopped_by_seq and next_cur == null) {
                    const l = all_logits[k * vocab ..][0..vocab];
                    if (g.json_validator) |*jv| {
                        jv.applyMask(l, g.tok, g.tok.eos);
                    }
                    const res = g.smp.sampleWithMargin(l);
                    next_cur = res.tok;
                    last_margin = res.margin;
                }

                if (g.draft_adaptive) adaptive.update(accepted_count, k, last_margin);

                const kept_in_cache = 1 + accepted_count;
                g.st.rewind(kept_in_cache, total_cand);
                // The draft cache holds cur_tok plus every drafted token it was
                // fed: all but the last one, or all of them when it stopped at
                // EOG. Accepted tokens equal drafted ones, so keep the target's
                // prefix, feeding the single missing token if all were accepted.
                if (d) |dst| {
                    if (dst.pos < g.st.pos) {
                        _ = try dst.forwardN(draft_buf[k - 1 .. k], 0);
                    } else dst.pos = g.st.pos;
                }

                if (g.stopped_by_seq or n_run >= max_new or interrupted.load(.monotonic)) {
                    if (interrupted.load(.monotonic)) interrupted.store(false, .monotonic);
                    break;
                }
                const next_tok = next_cur.?;
                if (g.tok.isEog(next_tok)) {
                    try stopper.flush(sink);
                    g.stats.t_gen_ns += timer.lap();
                    return next_tok;
                }
                if (try g.take(sink, history, next_tok, &n_run, &stopper)) {
                    g.stopped_by_seq = true;
                    break;
                }
                cur_tok = next_tok;
            }
        }
        if (!g.stopped_by_seq) try stopper.flush(sink);
        g.stats.t_gen_ns += timer.lap();
        return null;
    }

    /// Emit a sampled token and add it to the context history.
    fn take(g: *Gen, sink: anytype, history: *std.ArrayList(u32), t: u32, n_run: *usize, stopper: *StopMatcher) !bool {
        const piece = g.tok.piece(t);
        const hit = try stopper.feed(piece, sink);
        g.smp.accept(t);
        if (g.json_validator) |*jv| {
            _ = jv.consume(piece);
        }
        try history.append(g.gpa, t);
        n_run.* += 1;
        g.stats.n_gen += 1;
        return hit;
    }

    /// Print the stats line to stderr.
    pub fn report(g: *const Gen) void {
        const s = g.stats;
        const ms = struct {
            fn f(ns: u64) f64 {
                return @as(f64, @floatFromInt(ns)) / 1e6;
            }
        }.f;
        const rate = struct {
            fn f(n: usize, ns: u64) f64 {
                return if (ns == 0) 0 else @as(f64, @floatFromInt(n)) * 1e9 / @as(f64, @floatFromInt(ns));
            }
        }.f;
        std.debug.print("prompt: {d} tok in {d:.1} ms ({d:.2} tok/s)", .{ s.n_prompt, ms(s.t_prompt_ns), rate(s.n_prompt, s.t_prompt_ns) });
        if (s.n_cached > 0) std.debug.print(" + {d} cached", .{s.n_cached});
        std.debug.print(" | gen: {d} tok in {d:.1} ms ({d:.2} tok/s)", .{ s.n_gen, ms(s.t_gen_ns), rate(s.n_gen, s.t_gen_ns) });
        if (s.n_drafted > 0) {
            std.debug.print(" | spec: {d}/{d} accepted ({d:.1}%)\n", .{
                s.n_accepted,
                s.n_drafted,
                @as(f64, @floatFromInt(s.n_accepted)) * 100.0 / @as(f64, @floatFromInt(s.n_drafted)),
            });
        } else {
            std.debug.print("\n", .{});
        }
    }
};

test "reusablePrefix" {
    var g: Gen = undefined;
    var fake_st: model_mod.State = undefined;
    fake_st.conv_state = &.{};
    var fake_model: model_mod.Model = undefined;
    fake_model.cfg.swa_window = 0;
    fake_st.model = &fake_model;
    g.st = &fake_st;
    g.draft_st = null;
    g.cached = .empty;
    var list: std.ArrayList(u32) = .empty;
    defer list.deinit(std.testing.allocator);
    try list.appendSlice(std.testing.allocator, &.{ 1, 2, 3, 4, 5 });
    g.cached = list;
    g.st.pos = 5;

    // Prompt that matches completely:
    // reusablePrefix returns prompt.len - 1 so at least one token is fed for logits
    try std.testing.expectEqual(@as(usize, 4), g.reusablePrefix(&.{ 1, 2, 3, 4, 5 }));

    // Prompt with extension:
    try std.testing.expectEqual(@as(usize, 5), g.reusablePrefix(&.{ 1, 2, 3, 4, 5, 6, 7 }));

    // Prompt with partial divergence:
    try std.testing.expectEqual(@as(usize, 3), g.reusablePrefix(&.{ 1, 2, 3, 99, 100 }));

    // Prompt with completely different start:
    try std.testing.expectEqual(@as(usize, 0), g.reusablePrefix(&.{ 9, 8, 7 }));

    // Empty prompt:
    try std.testing.expectEqual(@as(usize, 0), g.reusablePrefix(&.{}));
}

test "saveCache and loadCache roundtrip" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var model: model_mod.Model = undefined;
    model.cfg = .{
        .arch = .llama,
        .dim = 64,
        .n_layers = 1,
        .n_heads = 2,
        .n_kv_heads = 1,
        .head_dim = 32,
        .q_dim = 64,
        .kv_dim = 32,
        .ffn_dim = 128,
        .vocab = 1000,
        .eps = 1e-5,
        .rope_base = 10000,
        .rope_scale = 1,
        .n_rot = 32,
        .rope_neox = true,
        .ctx_train = 512,
    };
    var layer: model_mod.Layer = undefined;
    layer.mixer = .{
        .attention = .{
            .wq = undefined,
            .wk = null,
            .wv = null,
            .wo = undefined,
            .gate = null,
            .bq = null,
            .bk = null,
            .bv = null,
            .q_norm = null,
            .k_norm = null,
            .swa = false,
            .n_kv_heads = 1,
            .kv_slot = 0,
            .head_dim = 32,
            .has_kv = true,
        },
    };
    model.layers = (&layer)[0..1];
    model.n_attn_layers = 1;
    model.n_conv_layers = 0;

    var st: model_mod.State = undefined;
    st.model = &model;
    st.ctx = 256;
    st.bmax = 512;
    st.cache_type = .f16;
    st.pos = 32; // 2 tiles of 16 tokens
    st.conv_state = &.{};
    st.conv_checkpoint = &.{};

    var slot_tiles = [_]usize{16};
    var slot_strides = [_]usize{16 * 32 * 32};
    var slot_offsets = [_]usize{0};
    st.slot_tiles = &slot_tiles;
    st.slot_strides = &slot_strides;
    st.slot_offsets = &slot_offsets;
    st.v_slot_strides = &slot_strides;
    st.v_slot_offsets = &slot_offsets;

    const cache_bytes = 16 * 32 * 32;
    var k_cache: [cache_bytes]u8 align(32) = undefined;
    var v_cache: [cache_bytes]u8 align(32) = undefined;
    for (&k_cache, 0..) |*b, i| b.* = @truncate(i * 3 + 1);
    for (&v_cache, 0..) |*b, i| b.* = @truncate(i * 7 + 5);
    st.k_cache = &k_cache;
    st.v_cache = &v_cache;

    var cached_toks: std.ArrayList(u32) = .empty;
    defer cached_toks.deinit(gpa);
    for (0..32) |i| try cached_toks.append(gpa, @intCast(100 + i));

    var smp: sampler_mod.Sampler = undefined;
    smp.reset();

    var g: Gen = undefined;
    g.gpa = gpa;
    g.io = io;
    g.st = &st;
    g.smp = &smp;
    g.cached = cached_toks;
    g.draft_st = null;
    g.json_validator = null;
    g.snaps = &.{};
    g.snap_pos = 0;
    g.n_snaps = 0;

    const test_cache_path = "test_prompt.cache";
    defer std.Io.Dir.cwd().deleteFile(io, test_cache_path) catch {};

    try g.saveCache(test_cache_path);

    // Verify cache file exists
    const file = try std.Io.Dir.cwd().openFile(io, test_cache_path, .{});
    file.close(io);

    // Prepare fresh state to load into
    var st2: model_mod.State = undefined;
    st2.model = &model;
    st2.ctx = 256;
    st2.bmax = 512;
    st2.cache_type = .f16;
    st2.pos = 0;
    st2.conv_state = &.{};
    st2.conv_checkpoint = &.{};
    st2.slot_tiles = &slot_tiles;
    st2.slot_strides = &slot_strides;
    st2.slot_offsets = &slot_offsets;
    st2.v_slot_strides = &slot_strides;
    st2.v_slot_offsets = &slot_offsets;

    var k_cache2: [cache_bytes]u8 align(32) = undefined;
    var v_cache2: [cache_bytes]u8 align(32) = undefined;
    @memset(&k_cache2, 0);
    @memset(&v_cache2, 0);
    st2.k_cache = &k_cache2;
    st2.v_cache = &v_cache2;

    var g2: Gen = undefined;
    g2.gpa = gpa;
    g2.io = io;
    g2.st = &st2;
    g2.smp = &smp;
    g2.cached = .empty;
    defer g2.cached.deinit(gpa);
    g2.draft_st = null;
    g2.json_validator = null;
    g2.snaps = &.{};
    g2.snap_pos = 0;
    g2.n_snaps = 0;

    try g2.loadCache(test_cache_path);

    try std.testing.expectEqual(@as(usize, 32), st2.pos);
    try std.testing.expectEqual(@as(usize, 32), g2.cached.items.len);
    for (0..32) |i| {
        try std.testing.expectEqual(@as(u32, @intCast(100 + i)), g2.cached.items[i]);
    }

    // 2 tiles * 32 head_dim * 32 bytes = 2048 bytes
    const valid_bytes = 2 * 32 * 32;
    try std.testing.expectEqualSlices(u8, k_cache[0..valid_bytes], k_cache2[0..valid_bytes]);
    try std.testing.expectEqualSlices(u8, v_cache[0..valid_bytes], v_cache2[0..valid_bytes]);

    // Incompatible configuration check
    var model_incompat = model;
    model_incompat.cfg.dim = 128;
    st2.model = &model_incompat;
    try std.testing.expectError(error.IncompatibleCache, g2.loadCache(test_cache_path));

    // Exceeding context limit check
    st2.model = &model;
    st2.ctx = 16;
    try std.testing.expectError(error.ContextFull, g2.loadCache(test_cache_path));

    // Restore valid ctx for corruption & truncation checks
    st2.ctx = 256;
    const raw_bytes = try std.Io.Dir.cwd().readFileAlloc(io, test_cache_path, gpa, .unlimited);
    defer gpa.free(raw_bytes);

    // 1. Truncated checksum trailer must fail with InvalidCache and reset state cleanly
    {
        const trunc_path = "test_prompt_trunc.cache";
        defer std.Io.Dir.cwd().deleteFile(io, trunc_path) catch {};
        const tf = try std.Io.Dir.cwd().createFile(io, trunc_path, .{});
        try tf.writeStreamingAll(io, raw_bytes[0 .. raw_bytes.len - 4]);
        tf.close(io);
        try std.testing.expectError(error.InvalidCache, g2.loadCache(trunc_path));
        try std.testing.expectEqual(@as(usize, 0), st2.pos);
        try std.testing.expectEqual(@as(usize, 0), g2.cached.items.len);
    }

    // 2. Corrupted checksum must fail with InvalidCacheChecksum and reset state cleanly
    {
        const bad_crc_path = "test_prompt_badcrc.cache";
        defer std.Io.Dir.cwd().deleteFile(io, bad_crc_path) catch {};
        const copy = try gpa.dupe(u8, raw_bytes);
        defer gpa.free(copy);
        copy[copy.len - 1] ^= 0xFF;
        const cf = try std.Io.Dir.cwd().createFile(io, bad_crc_path, .{});
        try cf.writeStreamingAll(io, copy);
        cf.close(io);
        try std.testing.expectError(error.InvalidCacheChecksum, g2.loadCache(bad_crc_path));
        try std.testing.expectEqual(@as(usize, 0), st2.pos);
        try std.testing.expectEqual(@as(usize, 0), g2.cached.items.len);
    }

    // 3. Mismatched n_tokens != pos must fail with InvalidCache
    {
        const bad_ntok_path = "test_prompt_badntok.cache";
        defer std.Io.Dir.cwd().deleteFile(io, bad_ntok_path) catch {};
        const copy = try gpa.dupe(u8, raw_bytes);
        defer gpa.free(copy);
        const hdr_ptr: *Gen.CacheHeader = @ptrCast(@alignCast(copy.ptr));
        hdr_ptr.n_tokens = 999999;
        const nf = try std.Io.Dir.cwd().createFile(io, bad_ntok_path, .{});
        try nf.writeStreamingAll(io, copy);
        nf.close(io);
        try std.testing.expectError(error.InvalidCache, g2.loadCache(bad_ntok_path));
    }

    // 4. Out-of-range cached token id (>= vocab) must fail with InvalidCache
    {
        const bad_tok_path = "test_prompt_badtok.cache";
        defer std.Io.Dir.cwd().deleteFile(io, bad_tok_path) catch {};
        const copy = try gpa.dupe(u8, raw_bytes);
        defer gpa.free(copy);
        const tok_offset = @sizeOf(Gen.CacheHeader);
        std.mem.writeInt(u32, copy[tok_offset..][0..4], 5000, .little);
        const bf = try std.Io.Dir.cwd().createFile(io, bad_tok_path, .{});
        try bf.writeStreamingAll(io, copy);
        bf.close(io);
        try std.testing.expectError(error.InvalidCache, g2.loadCache(bad_tok_path));
    }
}

test "AdaptiveDraft feedback control" {
    var ad = Gen.AdaptiveDraft.init(5);
    try std.testing.expectEqual(@as(usize, 3), ad.nextDraft());

    // Perfect round: 3/3 accepted -> grows to 4
    ad.update(3, 3, 2.5);
    try std.testing.expectEqual(@as(usize, 4), ad.nextDraft());

    // Perfect round: 4/4 accepted -> grows to 5 (max)
    ad.update(4, 4, 2.5);
    try std.testing.expectEqual(@as(usize, 5), ad.nextDraft());

    // Partial success: 3/5 accepted -> stays 5
    ad.update(3, 5, 2.5);
    try std.testing.expectEqual(@as(usize, 5), ad.nextDraft());

    // Low acceptance: 1/5 accepted (< 5/2) -> drops to 4
    ad.update(1, 5, 2.5);
    try std.testing.expectEqual(@as(usize, 4), ad.nextDraft());

    // 0 accepted -> drops to 3
    ad.update(0, 4, 2.5);
    try std.testing.expectEqual(@as(usize, 3), ad.nextDraft());

    // 0 accepted second time in a row -> triggers cooldown for 2 steps!
    ad.update(0, 3, 2.5);
    try std.testing.expectEqual(@as(usize, 0), ad.nextDraft()); // cooldown step 1
    try std.testing.expectEqual(@as(usize, 0), ad.nextDraft()); // cooldown step 2
    try std.testing.expectEqual(@as(usize, 2), ad.nextDraft()); // resumes with cautious probe k=2
}

test "Utf8StreamBuf handles Cyrillic and 4-byte emoji split across byte boundaries" {
    const gpa = std.testing.allocator;
    const Collect = struct {
        out: std.ArrayList(u8) = .empty,
        chunks: std.ArrayList(usize) = .empty,
        gpa: std.mem.Allocator,
        fn emit(self: *@This(), bytes: []const u8) !void {
            try std.testing.expect(std.unicode.utf8ValidateSlice(bytes));
            try self.out.appendSlice(self.gpa, bytes);
            try self.chunks.append(self.gpa, bytes.len);
        }
    };
    var col: Collect = .{ .gpa = gpa };
    defer col.out.deinit(gpa);
    defer col.chunks.deinit(gpa);

    const sample = "Привіт🚀!";
    var u: Utf8StreamBuf = .{};
    // Feed in 1-byte and 2-byte irregular pieces splitting multi-byte sequences
    const slices = [_][]const u8{ sample[0..1], sample[1..3], sample[3..7], sample[7..13], sample[13..15], sample[15..16], sample[16..] };
    for (slices) |part| try u.feed(part, &col, Collect.emit);
    try u.flush(&col, Collect.emit);

    try std.testing.expectEqualStrings(sample, col.out.items);
    for (col.chunks.items) |sz| try std.testing.expect(sz > 0);
}

test "StopMatcher matches single, split, earliest stop and flushes false prefixes" {
    const gpa = std.testing.allocator;
    const Collect = struct {
        buf: std.ArrayList(u8) = .empty,
        gpa: std.mem.Allocator,
        fn emit(self: *@This(), bytes: []const u8) !void {
            try self.buf.appendSlice(self.gpa, bytes);
        }
    };

    // 1. Single-token stop
    {
        var c: Collect = .{ .gpa = gpa };
        defer c.buf.deinit(gpa);
        var m = StopMatcher.init(gpa, &.{"STOP"});
        defer m.deinit();
        try std.testing.expect(!try m.feed("Hello ", &c));
        try std.testing.expect(try m.feed("worldSTOPignored", &c));
        try std.testing.expectEqualStrings("Hello world", c.buf.items);
    }

    // 2. Multi-token split stop + earliest match among multiple stops
    {
        var c: Collect = .{ .gpa = gpa };
        defer c.buf.deinit(gpa);
        var m = StopMatcher.init(gpa, &.{ "<|end|>", "<|en" });
        defer m.deinit();
        try std.testing.expect(!try m.feed("abc<|", &c));
        try std.testing.expectEqualStrings("abc", c.buf.items);
        try std.testing.expect(try m.feed("end|>tail", &c));
        try std.testing.expectEqualStrings("abc", c.buf.items);
    }

    // 3. False partial prefix flushed cleanly at end
    {
        var c: Collect = .{ .gpa = gpa };
        defer c.buf.deinit(gpa);
        var m = StopMatcher.init(gpa, &.{"</think>"});
        defer m.deinit();
        try std.testing.expect(!try m.feed("ok </thi", &c));
        try std.testing.expectEqualStrings("ok ", c.buf.items);
        try std.testing.expect(!try m.feed("ng", &c));
        try m.flush(&c);
        try std.testing.expectEqualStrings("ok </thing", c.buf.items);
    }
}

test "saveCache and loadCache roundtrip for q4_0 and q2_k formats" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var model: model_mod.Model = undefined;
    model.cfg = .{
        .arch = .llama,
        .dim = 64,
        .n_layers = 1,
        .n_heads = 2,
        .n_kv_heads = 1,
        .head_dim = 32,
        .q_dim = 64,
        .kv_dim = 32,
        .ffn_dim = 128,
        .vocab = 1000,
        .eps = 1e-5,
        .rope_base = 10000,
        .rope_scale = 1,
        .n_rot = 32,
        .rope_neox = true,
        .ctx_train = 512,
    };
    var layer: model_mod.Layer = undefined;
    layer.mixer = .{
        .attention = .{
            .wq = undefined,
            .wk = null,
            .wv = null,
            .wo = undefined,
            .gate = null,
            .bq = null,
            .bk = null,
            .bv = null,
            .q_norm = null,
            .k_norm = null,
            .swa = false,
            .n_kv_heads = 1,
            .kv_slot = 0,
            .head_dim = 32,
            .has_kv = true,
        },
    };
    model.layers = (&layer)[0..1];
    model.n_attn_layers = 1;
    model.n_conv_layers = 0;

    for ([_]model_mod.CacheType{ .q4_0, .q2_k }) |ct| {
        const tiles: usize = 2;
        const k_bytes = tiles * ct.kTileBytes(32);
        const v_bytes = tiles * ct.vTileBytes(32);
        var slot_off = [_]usize{0};
        var slot_str = [_]usize{k_bytes};
        var v_slot_off = [_]usize{0};
        var v_slot_str = [_]usize{v_bytes};
        var slot_tiles = [_]usize{tiles};

        const kc1 = try gpa.alignedAlloc(u8, .@"32", k_bytes);
        defer gpa.free(kc1);
        const vc1 = try gpa.alignedAlloc(u8, .@"32", v_bytes);
        defer gpa.free(vc1);
        for (kc1, 0..) |*b, idx| b.* = @truncate(idx * 7 + 3);
        for (vc1, 0..) |*b, idx| b.* = @truncate(idx * 11 + 5);

        var st1: model_mod.State = undefined;
        st1.model = &model;
        st1.ctx = 256;
        st1.bmax = 512;
        st1.cache_type = ct;
        st1.pos = 32;
        st1.conv_state = &.{};
        st1.conv_checkpoint = &.{};
        st1.slot_offsets = &slot_off;
        st1.slot_strides = &slot_str;
        st1.v_slot_offsets = &v_slot_off;
        st1.v_slot_strides = &v_slot_str;
        st1.slot_tiles = &slot_tiles;
        st1.k_cache = kc1;
        st1.v_cache = vc1;

        var smp1 = try sampler_mod.Sampler.init(gpa, 1000, .{});
        defer smp1.deinit(gpa);
        var g1: Gen = .{ .gpa = gpa, .io = io, .st = &st1, .tok = undefined, .smp = &smp1 };
        defer g1.deinit();
        for (0..32) |i| try g1.cached.append(gpa, @intCast(i + 10));

        const cache_path = "test_quant_kv.cache";
        defer std.Io.Dir.cwd().deleteFile(io, cache_path) catch {};
        try g1.saveCache(cache_path);

        const kc2 = try gpa.alignedAlloc(u8, .@"32", k_bytes);
        defer gpa.free(kc2);
        const vc2 = try gpa.alignedAlloc(u8, .@"32", v_bytes);
        defer gpa.free(vc2);
        @memset(kc2, 0);
        @memset(vc2, 0);

        var st2 = st1;
        st2.pos = 0;
        st2.k_cache = kc2;
        st2.v_cache = vc2;

        var smp2 = try sampler_mod.Sampler.init(gpa, 1000, .{});
        defer smp2.deinit(gpa);
        var g2: Gen = .{ .gpa = gpa, .io = io, .st = &st2, .tok = undefined, .smp = &smp2 };
        defer g2.deinit();

        try g2.loadCache(cache_path);
        try std.testing.expectEqual(@as(usize, 32), st2.pos);
        try std.testing.expectEqualSlices(u32, g1.cached.items, g2.cached.items);
        try std.testing.expectEqualSlices(u8, kc1, kc2);
        try std.testing.expectEqualSlices(u8, vc1, vc2);
    }
}
