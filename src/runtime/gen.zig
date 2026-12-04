//! Generation loop shared by the CLI and the HTTP server: sampling plus
//! n-gram or draft-model speculative decoding, with timing stats.
const std = @import("std");
const model_mod = @import("../arch/model.zig");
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
                const b = bytes[i];
                if ((b & 0xC0) != 0x80) {
                    try emitFn(ctx, u.buf[0..u.len]);
                    u.len = 0;
                    continue;
                }
                u.buf[u.len] = b;
                u.len += 1;
                i += 1;
                const needed = std.unicode.utf8ByteSequenceLength(u.buf[0]) catch 1;
                if (u.len >= needed) {
                    try emitFn(ctx, u.buf[0..needed]);
                    u.len = 0;
                }
                continue;
            }
            var end = i;
            while (end < bytes.len) {
                const needed = std.unicode.utf8ByteSequenceLength(bytes[end]) catch break;
                if (end + needed > bytes.len) break;
                if (needed > 1) {
                    _ = std.unicode.utf8Decode(bytes[end..][0..needed]) catch break;
                }
                end += needed;
            }
            if (end > i) {
                try emitFn(ctx, bytes[i..end]);
                i = end;
                continue;
            }
            const rem = bytes.len - i;
            if (std.unicode.utf8ByteSequenceLength(bytes[i])) |needed| {
                if (needed > rem and needed <= 4) {
                    var all_cont = true;
                    for (bytes[i + 1 ..]) |cb| {
                        if ((cb & 0xC0) != 0x80) {
                            all_cont = false;
                            break;
                        }
                    }
                    if (all_cont) {
                        @memcpy(u.buf[0..rem], bytes[i..]);
                        u.len = @intCast(rem);
                        break;
                    }
                }
            } else |_| {}
            try emitFn(ctx, bytes[i .. i + 1]);
            i += 1;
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
    was_interrupted: bool = false,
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
        if (g.draft_st) |d| {
            d.reset();
            if (g.draft_smp) |ds| ds.reset();
        }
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
        if (g.draft_st != null) if (g.draft_smp) |ds| ds.reset();
        return g.generate(prompt, keep, g.st.ws.conv_state.len > 0, n, sink);
    }

    /// Longest cached prefix of `prompt` both caches can be cut back to. At
    /// least one prompt token stays to be processed: its logits start the
    /// generation.
    fn reusablePrefix(g: *const Gen, prompt: []const u32) usize {
        if (prompt.len == 0) return 0;
        const shared = std.mem.indexOfDiff(u32, g.cached.items, prompt) orelse prompt.len;
        var limit = @min(shared, prompt.len - 1);
        if (g.draft_st) |d| limit = @min(limit, d.pos);
        // Past swa_window, truncation is disallowed (older KV ring tiles were
        // overwritten), but pure append (limit == pos) needs zero truncation.
        if (limit < g.st.pos and g.st.model.cfg.swa_window > 0 and g.st.pos > g.st.model.cfg.swa_window) return 0;
        if (g.draft_st) |d| {
            if (limit < d.pos and d.model.cfg.swa_window > 0 and d.pos > d.model.cfg.swa_window) return 0;
        }
        if (g.st.ws.conv_state.len == 0 or limit == g.st.pos) return limit;
        if (g.n_snaps == 0 or limit < g.snap_pos) return 0;
        return g.snap_pos + @min(limit - g.snap_pos, g.n_snaps - 1);
    }

    /// Cut both caches back to `keep` tokens, a position from `reusablePrefix`.
    fn truncate(g: *Gen, keep: usize) void {
        if (keep == g.st.pos) return;
        if (keep == 0) return g.reset();
        const sz = g.st.ws.conv_state.len;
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
        version: u32 = 3,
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
        ntk_ctx: u32,
        pos: u64,
        n_tokens: u64,
        conv_len: u64,
        snap_pos: u64,
        n_snaps: u64,

        comptime {
            std.debug.assert(@sizeOf(CacheHeader) == 8 + 16 * 4 + 5 * 8);
        }
    };

    fn expectedNtkCtx(st: *const model_mod.State, c: *const model_mod.Config) u32 {
        return if (st.ctx > c.ctx_train and c.ctx_train > 0 and c.n_rot > 2) @intCast(st.ctx) else 0;
    }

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
            .arch = @backingInt(c.arch),
            .n_layers = @intCast(c.n_layers),
            .dim = @intCast(c.dim),
            .n_heads = @intCast(c.n_heads),
            .n_kv_heads = @intCast(c.n_kv_heads),
            .head_dim = @intCast(c.head_dim),
            .key_length_swa = @intCast(c.key_length_swa),
            .vocab = @intCast(c.vocab),
            .kv_format = @backingInt(st.cache_type),
            .swa_window = @intCast(c.swa_window),
            .n_rot = @intCast(c.n_rot),
            .shared_kv_layers = @intCast(c.shared_kv_layers),
            .ctx_train = @intCast(c.ctx_train),
            .bmax = @intCast(st.bmax),
            .ntk_ctx = expectedNtkCtx(st, c),
            .pos = @intCast(st.pos),
            .n_tokens = @intCast(g.cached.items.len),
            .conv_len = @intCast(st.ws.conv_state.len),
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
        if (st.ws.conv_state.len > 0) {
            const slice = std.mem.sliceAsBytes(st.ws.conv_state);
            hasher.update(slice);
            try writer.interface.writeAll(slice);
            if (g.n_snaps > 0) {
                const snap_slice = std.mem.sliceAsBytes(g.snaps[0 .. g.n_snaps * st.ws.conv_state.len]);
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
                    const max_tiles = st.ws.slot_tiles[A.kv_slot];
                    const tiles = kvCacheTiles(st.pos, is_swa, max_tiles);
                    const k_bytes_per_head = tiles * tb_k;
                    const v_bytes_per_head = tiles * tb_v;
                    for (0..A.n_kv_heads) |kh| {
                        const base_k = st.cacheIndex(A.kv_slot, kh);
                        const base_v = st.vCacheIndex(A.kv_slot, kh);
                        const k_slice = st.ws.k_cache[base_k .. base_k + k_bytes_per_head];
                        const v_slice = st.ws.v_cache[base_v .. base_v + v_bytes_per_head];
                        hasher.update(k_slice);
                        try writer.interface.writeAll(k_slice);
                        hasher.update(v_slice);
                        try writer.interface.writeAll(v_slice);
                    }
                },
                .shortconv, .mla => {},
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

        if (!std.mem.eql(u8, &hdr.magic, "ZINFCACH") or hdr.version != 3) return error.InvalidCache;

        var hasher = std.hash.XxHash64.init(0);
        hasher.update(std.mem.asBytes(&hdr));

        const st = g.st;
        const c = &st.model.cfg;
        if (hdr.arch != @backingInt(c.arch) or
            hdr.n_layers != c.n_layers or
            hdr.dim != c.dim or
            hdr.n_heads != c.n_heads or
            hdr.n_kv_heads != c.n_kv_heads or
            hdr.head_dim != c.head_dim or
            hdr.key_length_swa != c.key_length_swa or
            hdr.vocab != c.vocab or
            hdr.kv_format != @backingInt(st.cache_type) or
            hdr.swa_window != c.swa_window or
            hdr.n_rot != c.n_rot or
            hdr.shared_kv_layers != c.shared_kv_layers or
            hdr.ctx_train != c.ctx_train or
            hdr.ntk_ctx != expectedNtkCtx(st, c) or
            (c.swa_window > 0 and hdr.bmax != st.bmax))
        {
            return error.IncompatibleCache;
        }

        if (hdr.pos > st.ctx) return error.ContextFull;
        if (hdr.n_tokens != hdr.pos) return error.InvalidCache;
        if (hdr.conv_len != st.ws.conv_state.len) return error.IncompatibleCache;
        if (hdr.n_snaps > model_mod.max_spec + 1) return error.InvalidCache;
        if (hdr.n_snaps > 0 and (hdr.snap_pos > hdr.pos or hdr.snap_pos + hdr.n_snaps - 1 > hdr.pos)) return error.InvalidCache;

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
        if (st.ws.conv_state.len > 0) {
            const slice = std.mem.sliceAsBytes(st.ws.conv_state);
            reader.interface.readSliceAll(slice) catch |e| switch (e) {
                error.EndOfStream => return error.InvalidCache,
                else => return e,
            };
            hasher.update(slice);
            if (hdr.n_snaps > 0) {
                const n_snaps: usize = @intCast(hdr.n_snaps);
                const snap_elems = n_snaps * st.ws.conv_state.len;
                if (g.snaps.len < snap_elems) {
                    if (g.snaps.len > 0) {
                        g.gpa.free(g.snaps);
                        g.snaps = &.{};
                    }
                    g.snaps = try g.gpa.alloc(f32, (model_mod.max_spec + 1) * st.ws.conv_state.len);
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
                    const max_tiles = st.ws.slot_tiles[A.kv_slot];
                    const tiles = kvCacheTiles(pos, is_swa, max_tiles);
                    const k_bytes_per_head = tiles * tb_k;
                    const v_bytes_per_head = tiles * tb_v;
                    for (0..A.n_kv_heads) |kh| {
                        const base_k = st.cacheIndex(A.kv_slot, kh);
                        const base_v = st.vCacheIndex(A.kv_slot, kh);
                        const k_slice = st.ws.k_cache[base_k .. base_k + k_bytes_per_head];
                        const v_slice = st.ws.v_cache[base_v .. base_v + v_bytes_per_head];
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
                .shortconv, .mla => {},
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
            if (g.draft_smp) |ds| {
                ds.reset();
                for (g.cached.items) |t| ds.accept(t);
            }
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
            // Preserve valid prefix on context-full, interrupt, or client/sink disconnect when caches are synced.
            const is_sink_abort = e == error.BrokenPipe or e == error.ConnectionResetByPeer or e == error.ConnectionAborted or e == error.WriteFailed;
            const draft_ok = g.draft_st == null or g.draft_st.?.pos == g.st.pos;
            const synced = g.st.pos >= base and g.st.pos - base <= history.items.len and draft_ok;
            if ((e == error.ContextFull or e == error.Interrupted or is_sink_abort) and synced) {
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

    /// Prefill `feed` in chunks of `bmax` so Ctrl+C can abort long prefills between
    /// chunks without desyncing KV / draft / conv state. When `snapshot`, the final
    /// `tail` tokens are run as one batch to save short-conv checkpoints.
    fn feedPrompt(g: *Gen, feed: []const u32, snapshot: bool, history: *std.ArrayList(u32)) ![]f32 {
        if (g.st.pos + feed.len > g.st.ctx) return error.ContextFull;
        const tail = if (snapshot)
            @min(feed.len, @min(model_mod.max_spec, g.st.bmax))
        else
            @as(usize, 1);
        const head_len = feed.len - tail;
        var i: usize = 0;
        while (i < head_len) {
            if (interrupted.load(.monotonic)) {
                interrupted.store(false, .monotonic);
                g.was_interrupted = true;
                return error.Interrupted;
            }
            const n = @min(g.st.bmax, head_len - i);
            const chunk = feed[i .. i + n];
            _ = try g.st.forwardN(chunk, 0);
            if (g.draft_st) |dst| _ = try dst.forwardN(chunk, 0);
            try history.appendSlice(g.gpa, chunk);
            i += n;
        }
        if (interrupted.load(.monotonic)) {
            interrupted.store(false, .monotonic);
            g.was_interrupted = true;
            return error.Interrupted;
        }
        const tail_slice = feed[head_len..];
        const logits = try g.st.forward(tail_slice);
        if (g.draft_st) |dst| _ = try dst.forwardN(tail_slice, 0);
        try history.appendSlice(g.gpa, tail_slice);
        if (snapshot) {
            const sz = g.st.ws.conv_state.len;
            if (g.snaps.len == 0) g.snaps = try g.gpa.alloc(f32, (model_mod.max_spec + 1) * sz);
            for (0..tail + 1) |t| @memcpy(g.snaps[t * sz ..][0..sz], g.st.convCheckpointState(t));
            g.snap_pos = g.st.pos - tail;
            g.n_snaps = tail + 1;
        }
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
        g.was_interrupted = false;

        var stopper: StopMatcher = .init(g.gpa, g.stop_seqs);
        defer stopper.deinit();

        var timer: Timer = .start(g.io);
        try history.appendSlice(g.gpa, prompt[0..keep]);
        const feed = prompt[keep..];
        const logits = try g.feedPrompt(feed, snapshot, history);
        g.stats.t_prompt_ns += timer.lap();
        g.stats.n_prompt += feed.len;
        g.stats.n_cached += keep;
        for (prompt) |t| g.smp.accept(t);
        if (g.draft_st != null) if (g.draft_smp) |ds| for (prompt) |t| ds.accept(t);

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
        const first_res = g.maskAndSample(logits) orelse {
            try stopper.flush(sink);
            g.stats.t_gen_ns += timer.lap();
            return null;
        };
        var cur_tok = first_res.tok;
        if (g.tok.isEog(cur_tok)) {
            g.stats.t_gen_ns += timer.lap();
            return cur_tok;
        }
        switch (try g.take(sink, history, cur_tok, &n_run, &stopper)) {
            .cont => {},
            .stop_seq => {
                g.stopped_by_seq = true;
                g.stats.t_gen_ns += timer.lap();
                return null;
            },
            .stop_grammar => {
                try stopper.flush(sink);
                g.stats.t_gen_ns += timer.lap();
                return null;
            },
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
                g.was_interrupted = true;
                break;
            }
            const budget_draft = max_new - n_run - 1;
            const current_max_k = if (g.draft_adaptive) adaptive.nextDraft() else g.draft_k;
            const max_draft = @min(current_max_k, @min(max_spec_draft, budget_draft));
            const d = g.draft_st;
            // Invariant at round start: the draft cache ends just before
            // cur_tok, mirroring the target cache.
            const k = blk: {
                if (max_draft == 0) break :blk 0;
                if (d) |dst| {
                    const ds = g.draft_smp orelse break :blk 0;
                    if (g.st.pos + max_draft + 1 > g.st.ctx or dst.pos + max_draft + 1 > dst.ctx)
                        break :blk 0;
                    // Autoregressive draft: feed cur_tok, then each sampled
                    // token. Stop early on EOG (the target rejects it anyway).
                    var l = try dst.forward(&.{cur_tok});
                    var produced: usize = 0;
                    while (produced < max_draft) : (produced += 1) {
                        const t = ds.sample(l);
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
                const res = g.maskAndSample(l) orelse {
                    try stopper.flush(sink);
                    g.stats.t_gen_ns += timer.lap();
                    return null;
                };
                const next_tok = res.tok;
                if (g.draft_adaptive) adaptive.recordMargin(res.margin);
                if (g.tok.isEog(next_tok)) {
                    try stopper.flush(sink);
                    g.stats.t_gen_ns += timer.lap();
                    return next_tok;
                }
                switch (try g.take(sink, history, next_tok, &n_run, &stopper)) {
                    .cont => {},
                    .stop_seq => {
                        g.stopped_by_seq = true;
                        g.stats.t_gen_ns += timer.lap();
                        return null;
                    },
                    .stop_grammar => {
                        try stopper.flush(sink);
                        g.stats.t_gen_ns += timer.lap();
                        return null;
                    },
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
                var grammar_stopped = false;

                while (accepted_count < k) : (accepted_count += 1) {
                    const l = all_logits[accepted_count * vocab ..][0..vocab];
                    const res = g.maskAndSample(l) orelse {
                        grammar_stopped = true;
                        break;
                    };
                    const pred = res.tok;
                    last_margin = res.margin;
                    if (pred == draft_buf[accepted_count] and !g.tok.isEog(pred) and n_run < max_new) {
                        switch (try g.take(sink, history, pred, &n_run, &stopper)) {
                            .cont => g.stats.n_accepted += 1,
                            .stop_seq => {
                                g.stats.n_accepted += 1;
                                g.stopped_by_seq = true;
                                accepted_count += 1;
                                break;
                            },
                            .stop_grammar => {
                                grammar_stopped = true;
                                break;
                            },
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

                if (!g.stopped_by_seq and !grammar_stopped and next_cur == null) {
                    const l = all_logits[k * vocab ..][0..vocab];
                    if (g.maskAndSample(l)) |res| {
                        next_cur = res.tok;
                        last_margin = res.margin;
                    } else {
                        grammar_stopped = true;
                    }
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

                if (interrupted.load(.monotonic)) {
                    interrupted.store(false, .monotonic);
                    g.was_interrupted = true;
                }
                if (g.stopped_by_seq or grammar_stopped or n_run >= max_new or g.was_interrupted) break;
                const next_tok = next_cur orelse break;
                if (g.tok.isEog(next_tok)) {
                    try stopper.flush(sink);
                    g.stats.t_gen_ns += timer.lap();
                    return next_tok;
                }
                switch (try g.take(sink, history, next_tok, &n_run, &stopper)) {
                    .cont => cur_tok = next_tok,
                    .stop_seq => {
                        g.stopped_by_seq = true;
                        break;
                    },
                    .stop_grammar => break,
                }
            }
        }
        if (!g.stopped_by_seq) try stopper.flush(sink);
        g.stats.t_gen_ns += timer.lap();
        return null;
    }

    const TakeOutcome = enum { cont, stop_seq, stop_grammar };

    fn hasValidLogit(logits: []const f32) bool {
        for (logits) |v| {
            if (!std.math.isNan(v) and v > -std.math.inf(f32)) return true;
        }
        return false;
    }

    fn maskAndSample(g: *Gen, logits: []f32) ?sampler_mod.SampleResult {
        if (g.json_validator) |*jv| {
            jv.applyMask(logits, g.tok, g.tok.eos);
        }
        if (!hasValidLogit(logits)) return null;
        return g.smp.sampleWithMargin(logits);
    }

    /// Emit a sampled token and add it to the context history.
    fn take(g: *Gen, sink: anytype, history: *std.ArrayList(u32), t: u32, n_run: *usize, stopper: *StopMatcher) !TakeOutcome {
        const piece = g.tok.piece(t);
        if (g.json_validator) |*jv| {
            if (!jv.consume(piece)) return .stop_grammar;
        }
        const hit = try stopper.feed(piece, sink);
        g.smp.accept(t);
        if (g.draft_st != null) if (g.draft_smp) |ds| ds.accept(t);
        try history.append(g.gpa, t);
        n_run.* += 1;
        g.stats.n_gen += 1;
        return if (hit) .stop_seq else .cont;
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
    fake_st.ws.conv_state = &.{};
    var fake_model: model_mod.Model = undefined;
    fake_model.cfg.swa_window = 0;
    fake_st.model = &fake_model;
    g.st = &fake_st;
    g.draft_st = null;
    g.draft_smp = null;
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
    st.ws.conv_state = &.{};
    st.ws.conv_checkpoint = &.{};

    var slot_tiles = [_]usize{16};
    var slot_strides = [_]usize{16 * 32 * 32};
    var slot_offsets = [_]usize{0};
    st.ws.slot_tiles = &slot_tiles;
    st.ws.slot_strides = &slot_strides;
    st.ws.slot_offsets = &slot_offsets;
    st.ws.v_slot_strides = &slot_strides;
    st.ws.v_slot_offsets = &slot_offsets;

    const cache_bytes = 16 * 32 * 32;
    var k_cache: [cache_bytes]u8 align(32) = undefined;
    var v_cache: [cache_bytes]u8 align(32) = undefined;
    for (&k_cache, 0..) |*b, i| b.* = @truncate(i * 3 + 1);
    for (&v_cache, 0..) |*b, i| b.* = @truncate(i * 7 + 5);
    st.ws.k_cache = &k_cache;
    st.ws.v_cache = &v_cache;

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
    g.draft_smp = null;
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
    st2.ws.conv_state = &.{};
    st2.ws.conv_checkpoint = &.{};
    st2.ws.slot_tiles = &slot_tiles;
    st2.ws.slot_strides = &slot_strides;
    st2.ws.slot_offsets = &slot_offsets;
    st2.ws.v_slot_strides = &slot_strides;
    st2.ws.v_slot_offsets = &slot_offsets;

    var k_cache2: [cache_bytes]u8 align(32) = undefined;
    var v_cache2: [cache_bytes]u8 align(32) = undefined;
    @memset(&k_cache2, 0);
    @memset(&v_cache2, 0);
    st2.ws.k_cache = &k_cache2;
    st2.ws.v_cache = &v_cache2;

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

    // NTK extended-context mismatch must also fail with IncompatibleCache
    st2.model = &model;
    st2.ctx = 1024;
    try std.testing.expectError(error.IncompatibleCache, g2.loadCache(test_cache_path));

    // Exceeding context limit check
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

    // Invalid lead byte followed by ASCII and multi-byte emoji must NOT steal emoji lead byte
    const RawCollect = struct {
        out: std.ArrayList(u8) = .empty,
        chunks: std.ArrayList([]const u8) = .empty,
        gpa: std.mem.Allocator,
        fn emit(self: *@This(), bytes: []const u8) !void {
            const start = self.out.items.len;
            try self.out.appendSlice(self.gpa, bytes);
            try self.chunks.append(self.gpa, self.out.items[start..]);
        }
    };
    var rc: RawCollect = .{ .gpa = gpa };
    defer rc.out.deinit(gpa);
    defer rc.chunks.deinit(gpa);
    var ub: Utf8StreamBuf = .{};
    try ub.feed("\xE0", &rc, RawCollect.emit);
    try ub.feed("A", &rc, RawCollect.emit);
    try ub.feed("🚀", &rc, RawCollect.emit);
    try ub.flush(&rc, RawCollect.emit);
    try std.testing.expectEqualSlices(u8, "\xE0A🚀", rc.out.items);
    try std.testing.expectEqual(@as(usize, 3), rc.chunks.items.len);
    try std.testing.expectEqualSlices(u8, "\xE0", rc.out.items[0..1]);
    try std.testing.expectEqualSlices(u8, "A", rc.out.items[1..2]);
    try std.testing.expectEqualSlices(u8, "🚀", rc.out.items[2..6]);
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
        st1.ws.conv_state = &.{};
        st1.ws.conv_checkpoint = &.{};
        st1.ws.slot_offsets = &slot_off;
        st1.ws.slot_strides = &slot_str;
        st1.ws.v_slot_offsets = &v_slot_off;
        st1.ws.v_slot_strides = &v_slot_str;
        st1.ws.slot_tiles = &slot_tiles;
        st1.ws.k_cache = kc1;
        st1.ws.v_cache = vc1;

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
        st2.ws.k_cache = kc2;
        st2.ws.v_cache = vc2;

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

test "Gen.maskAndSample guards non-finite logits and Gen.take blocks invalid grammar tokens before emit" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var vocab_arr = [_][]const u8{ "{", "a", "<|eos|>" };
    var piece_off = [_]u32{ 0, 1, 2, 9 };
    var piece_buf: [9]u8 = undefined;
    @memcpy(piece_buf[0..1], "{");
    @memcpy(piece_buf[1..2], "a");
    @memcpy(piece_buf[2..9], "<|eos|>");
    var eog_arr = [_]u32{2};
    const tok: Tokenizer = .{
        .kind = .bpe,
        .vocab = &vocab_arr,
        .types = &.{},
        .piece_off = &piece_off,
        .piece_buf = &piece_buf,
        .specials = &.{},
        .eos = 2,
        .eog = &eog_arr,
    };

    var smp = try sampler_mod.Sampler.init(gpa, vocab_arr.len, .{ .temp = 0 });
    defer smp.deinit(gpa);

    var g: Gen = .{
        .gpa = gpa,
        .io = io,
        .st = undefined,
        .tok = &tok,
        .smp = &smp,
        .json_validator = grammar_mod.JsonValidator.initObjectOnly(),
    };
    defer g.deinit();

    // All -inf / NaN logits -> maskAndSample returns null instead of token 0
    var bad_logits = [_]f32{ -std.math.inf(f32), std.math.nan(f32), -std.math.inf(f32) };
    try std.testing.expect(g.maskAndSample(&bad_logits) == null);

    // Gen.take rejects invalid token 1 ("a") before JSON starts without emitting bytes
    var out_bytes: std.ArrayList(u8) = .empty;
    defer out_bytes.deinit(gpa);
    const TestSink = struct {
        buf: *std.ArrayList(u8),
        alloc: std.mem.Allocator,
        pub fn emit(s: @This(), b: []const u8) !void {
            try s.buf.appendSlice(s.alloc, b);
        }
    };
    var history: std.ArrayList(u32) = .empty;
    defer history.deinit(gpa);
    var n_run: usize = 0;
    var stopper: StopMatcher = .init(gpa, &.{});
    defer stopper.deinit();

    const outcome = try g.take(TestSink{ .buf = &out_bytes, .alloc = gpa }, &history, 1, &n_run, &stopper);
    try std.testing.expectEqual(Gen.TakeOutcome.stop_grammar, outcome);
    try std.testing.expectEqual(@as(usize, 0), out_bytes.items.len);
    try std.testing.expectEqual(@as(usize, 0), n_run);
    try std.testing.expectEqual(@as(usize, 0), history.items.len);
    try std.testing.expect(!g.json_validator.?.isFinished());
}

test "Gen speculative budget cap respects max_new and records was_interrupted" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const pool = try model_mod.Pool.create(gpa, io, 1, false);
    defer pool.destroy(gpa);

    const vocab: usize = 16;
    const dim: usize = 16;
    const hd: usize = 8;
    const ffn_dim: usize = 16;

    var embd_w: [vocab * dim]f32 = undefined;
    var out_w: [vocab * dim]f32 = undefined;
    var wq_w: [dim * dim]f32 = undefined;
    var wk_w: [hd * dim]f32 = undefined;
    var wv_w: [hd * dim]f32 = undefined;
    var wo_w: [dim * dim]f32 = undefined;
    var wg_w: [ffn_dim * dim]f32 = undefined;
    var wu_w: [ffn_dim * dim]f32 = undefined;
    var wd_w: [dim * ffn_dim]f32 = undefined;
    for (&embd_w, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.13) * 0.4;
    for (&out_w, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.17) * 0.4;
    for (&wq_w, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.19) * 0.2;
    for (&wk_w, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.23) * 0.2;
    for (&wv_w, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.29) * 0.2;
    for (&wo_w, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.31) * 0.2;
    for (&wg_w, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.07) * 0.2;
    for (&wu_w, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.11) * 0.2;
    for (&wd_w, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.15) * 0.2;

    var ones16: [dim]f32 = @splat(1.0);
    var inv_freq: [4]f32 = undefined;
    model_mod.ropeFreqs(10000.0, 1.0, null, &inv_freq);

    const mk = struct {
        fn t(buf: []const f32, r: usize, c: usize) model_mod.Tensor {
            return .{ .typ = .f32, .data = @ptrCast(buf.ptr), .rows = r, .cols = c, .row_bytes = c * @sizeOf(f32), .x8 = false };
        }
    }.t;

    var layers = [_]model_mod.Layer{.{
        .attn_norm = &ones16,
        .ffn_norm = &ones16,
        .mixer = .{ .attention = .{
            .wq = mk(&wq_w, dim, dim),
            .wk = mk(&wk_w, hd, dim),
            .wv = mk(&wv_w, hd, dim),
            .wo = mk(&wo_w, dim, dim),
            .n_kv_heads = 1,
            .kv_slot = 0,
            .head_dim = hd,
            .q_dim = dim,
            .kv_dim = hd,
            .attn_scale = 1.0 / @sqrt(@as(f32, hd)),
            .n_rot = hd,
        } },
        .ffn = .{ .dense = .{
            .w_gate = mk(&wg_w, ffn_dim, dim),
            .w_up = mk(&wu_w, ffn_dim, dim),
            .w_down = mk(&wd_w, dim, ffn_dim),
        } },
    }};
    const model: model_mod.Model = .{
        .file = undefined,
        .cfg = .{
            .arch = .llama,
            .dim = dim,
            .n_layers = 1,
            .n_heads = 2,
            .n_kv_heads = 1,
            .head_dim = hd,
            .q_dim = dim,
            .kv_dim = hd,
            .ffn_dim = ffn_dim,
            .vocab = vocab,
            .eps = 1e-5,
            .rope_base = 10000.0,
            .rope_scale = 1.0,
            .n_rot = hd,
            .rope_neox = true,
            .ctx_train = 64,
            .key_length_swa = hd,
        },
        .embd = mk(&embd_w, vocab, dim),
        .output = mk(&out_w, vocab, dim),
        .out_norm = &ones16,
        .layers = &layers,
        .inv_freq = &inv_freq,
        .n_attn_layers = 1,
        .n_conv_layers = 0,
    };

    var st = try model_mod.State.init(gpa, &model, pool, 64, 16, .f16);
    defer st.deinit();

    var vocab_arr: [vocab][]const u8 = undefined;
    var letters: [vocab][1]u8 = undefined;
    var piece_off: [vocab + 1]u32 = undefined;
    var piece_buf: [vocab]u8 = undefined;
    for (0..vocab) |i| {
        letters[i] = .{@as(u8, @intCast('a' + i))};
        vocab_arr[i] = &letters[i];
        piece_buf[i] = @intCast('a' + i);
        piece_off[i] = @intCast(i);
    }
    piece_off[vocab] = vocab;
    const tok: Tokenizer = .{
        .kind = .bpe,
        .vocab = &vocab_arr,
        .types = &.{},
        .piece_off = &piece_off,
        .piece_buf = &piece_buf,
        .specials = &.{},
        .eog = &.{},
    };
    var smp = try sampler_mod.Sampler.init(gpa, vocab, .{ .temp = 0 });
    defer smp.deinit(gpa);

    const Sink = struct {
        buf: *std.ArrayList(u8),
        alloc: std.mem.Allocator,
        pub fn emit(s: @This(), b: []const u8) !void {
            try s.buf.appendSlice(s.alloc, b);
        }
    };

    const prompt = [_]u32{ 1, 2, 3, 1, 2, 3 };
    for ([_]usize{ 1, 2, 3, 5 }) |max_n| {
        var out_base: std.ArrayList(u8) = .empty;
        defer out_base.deinit(gpa);
        var out_spec: std.ArrayList(u8) = .empty;
        defer out_spec.deinit(gpa);

        var g_base: Gen = .{ .gpa = gpa, .io = io, .st = &st, .tok = &tok, .smp = &smp, .draft_k = 0 };
        defer g_base.deinit();
        st.reset();
        _ = try g_base.run(&prompt, max_n, Sink{ .buf = &out_base, .alloc = gpa });

        var g_spec: Gen = .{ .gpa = gpa, .io = io, .st = &st, .tok = &tok, .smp = &smp, .draft_k = 4, .draft_adaptive = false };
        defer g_spec.deinit();
        st.reset();
        _ = try g_spec.run(&prompt, max_n, Sink{ .buf = &out_spec, .alloc = gpa });

        try std.testing.expect(g_spec.stats.n_gen <= max_n);
        try std.testing.expectEqual(g_base.stats.n_gen, g_spec.stats.n_gen);
        try std.testing.expectEqualStrings(out_base.items, out_spec.items);
        try std.testing.expect(!g_spec.was_interrupted);
    }

    // Raising interrupted pre-decode sets was_interrupted cleanly
    var g_int: Gen = .{ .gpa = gpa, .io = io, .st = &st, .tok = &tok, .smp = &smp };
    defer g_int.deinit();
    st.reset();
    var out_int: std.ArrayList(u8) = .empty;
    defer out_int.deinit(gpa);
    defer interrupted.store(false, .monotonic);
    interrupted.store(true, .monotonic);
    try std.testing.expectError(error.Interrupted, g_int.run(&.{ 1, 2 }, 4, Sink{ .buf = &out_int, .alloc = gpa }));
    try std.testing.expect(g_int.was_interrupted);
}
