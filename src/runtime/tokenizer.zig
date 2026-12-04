//! Tokenizers read from GGUF metadata:
//!  - "gpt2": byte-level BPE with merge ranks (Llama 3, Qwen2/3, ...)
//!  - "llama": SentencePiece BPE with scores and byte fallback (Llama 2, Mistral, TinyLlama)
//! Special (control / user-defined) tokens in the input text are matched verbatim.
const std = @import("std");
const gguf = @import("../core/gguf.zig");
const Allocator = std.mem.Allocator;

pub const Kind = enum { bpe, spm };

/// Pre-tokenizer split rules for byte-level BPE.
pub const Pre = enum {
    /// Llama 3 regex: digits grouped by up to 3.
    llama3,
    /// Qwen2 regex: identical to llama3 but single digits.
    qwen2,
    /// Original GPT-2 regex.
    gpt2,
};

pub const TokType = enum(u8) { undefined = 0, normal = 1, unknown = 2, control = 3, user_defined = 4, unused = 5, byte = 6, _ };

const Merge = struct { rank: u32, id: u32 };
const SpecialBucket = struct { start: u32 = 0, len: u32 = 0 };

pub const Tokenizer = struct {
    kind: Kind,
    is_gemma4: bool = false,
    pre: Pre = .llama3,
    ignore_merges: bool = false,
    vocab: []const []const u8,
    types: []TokType,
    scores: []f32 = &.{},
    map: std.StringHashMapUnmanaged(u32) = .empty,
    merges: std.AutoHashMapUnmanaged(u64, Merge) = .empty,
    /// Decoded bytes of every token.
    piece_off: []u32,
    piece_buf: []u8,
    /// Special tokens sorted by starting byte, then descending length.
    specials: []u32,
    special_first: std.StaticBitSet(256) = .empty,
    special_buckets: [256]SpecialBucket = @splat(.{}),
    /// Token for each raw byte (gpt2 mapped char, or spm <0xXX>).
    byte_tok: [256]?u32 = @splat(null),
    bos: ?u32 = null,
    eos: ?u32 = null,
    add_bos: bool = false,
    add_space_prefix: bool = false,
    max_nl_len: usize = 1,
    eog: []u32,

    pub fn init(gpa: Allocator, f: *const gguf.File) !Tokenizer {
        const model = f.getString("tokenizer.ggml.model") orelse return error.MissingTokenizer;
        const is_gemma4 = std.mem.eql(u8, model, "gemma4");
        const kind: Kind = if (std.mem.eql(u8, model, "gpt2") or is_gemma4)
            .bpe
        else if (std.mem.eql(u8, model, "llama"))
            .spm
        else {
            std.log.err("unsupported tokenizer model '{s}'", .{model});
            return error.UnsupportedTokenizer;
        };

        const tok_arr = f.getArray("tokenizer.ggml.tokens") orelse return error.MissingTokenizer;
        const n = tok_arr.len;
        if (n > std.math.maxInt(u32)) return error.VocabTooLarge;
        var self_ready = false;
        const vocab = try gpa.alloc([]const u8, n);
        errdefer if (!self_ready) gpa.free(vocab);
        var it = tok_arr.strings() orelse return error.InvalidTokenizer;
        for (vocab) |*v| v.* = it.next() orelse return error.InvalidTokenizer;

        const types = try gpa.alloc(TokType, n);
        errdefer if (!self_ready) gpa.free(types);
        @memset(types, .normal);
        if (f.getArray("tokenizer.ggml.token_type")) |ta| {
            if (ta.elem != .i32) return error.InvalidTokenizer;
            for (types[0..@min(n, ta.len)], 0..) |*t, i| {
                const raw_t = std.math.cast(u8, ta.item(i32, i)) orelse return error.InvalidTokenizer;
                t.* = @fromBackingInt(raw_t);
            }
        }

        var self: Tokenizer = .{
            .kind = kind,
            .is_gemma4 = is_gemma4,
            .vocab = vocab,
            .types = types,
            .piece_off = &.{},
            .piece_buf = &.{},
            .specials = &.{},
            .eog = &.{},
        };
        self_ready = true;
        errdefer self.deinit(gpa);

        try self.map.ensureTotalCapacity(gpa, @intCast(n));
        // Iterate backwards so the lowest id wins on duplicate strings.
        var max_nl_len: usize = 1;
        var i = n;
        while (i > 0) {
            i -= 1;
            const s = vocab[i];
            self.map.putAssumeCapacity(s, @intCast(i));
            if (types[i] == .normal and s.len > max_nl_len) {
                var all_nl = true;
                for (s) |ch| {
                    if (ch != '\n') {
                        all_nl = false;
                        break;
                    }
                }
                if (all_nl) max_nl_len = s.len;
            }
        }
        self.max_nl_len = max_nl_len;

        if (kind == .spm) {
            const sa = f.getArray("tokenizer.ggml.scores") orelse return error.MissingTokenizer;
            if (sa.elem != .f32 or sa.len < n) return error.InvalidTokenizer;
            self.scores = try gpa.alloc(f32, n);
            for (self.scores, 0..) |*s, k| s.* = sa.f32At(k);
            for (0..256) |b| {
                var buf: [6]u8 = undefined;
                const s = std.fmt.bufPrint(&buf, "<0x{X:0>2}>", .{b}) catch unreachable;
                self.byte_tok[b] = self.map.get(s);
            }
            self.add_space_prefix = f.getBool("tokenizer.ggml.add_space_prefix") orelse true;
        } else if (is_gemma4) {
            for (0..256) |b| {
                var buf: [6]u8 = undefined;
                const s = std.fmt.bufPrint(&buf, "<0x{X:0>2}>", .{b}) catch unreachable;
                self.byte_tok[b] = self.map.get(s);
            }
            const ma = f.getArray("tokenizer.ggml.merges") orelse return error.MissingTokenizer;
            if (ma.len > std.math.maxInt(u32)) return error.InvalidTokenizer;
            try self.merges.ensureTotalCapacity(gpa, @intCast(ma.len));
            var mit = ma.strings() orelse return error.InvalidTokenizer;
            var cat: std.ArrayList(u8) = .empty;
            defer cat.deinit(gpa);
            for (0..ma.len) |rank| {
                const m = mit.next() orelse return error.InvalidTokenizer;
                const sp = std.mem.indexOfScalarPos(u8, m, 1, ' ') orelse continue;
                const a = self.map.get(m[0..sp]) orelse continue;
                const b = self.map.get(m[sp + 1 ..]) orelse continue;
                cat.clearRetainingCapacity();
                try cat.appendSlice(gpa, m[0..sp]);
                try cat.appendSlice(gpa, m[sp + 1 ..]);
                const id = self.map.get(cat.items) orelse continue;
                const gop = self.merges.getOrPutAssumeCapacity(pairKey(a, b));
                if (!gop.found_existing) gop.value_ptr.* = .{ .rank = @intCast(rank), .id = id };
            }
        } else {
            const pre = f.getString("tokenizer.ggml.pre") orelse "default";
            self.pre = if (std.mem.eql(u8, pre, "qwen2")) .qwen2 else if (std.mem.eql(u8, pre, "gpt-2") or std.mem.eql(u8, pre, "gpt2")) .gpt2 else .llama3;
            // These use the Llama 3 split regex and skip merges for whole-word hits.
            const llama3_like = for ([_][]const u8{ "llama-bpe", "llama3", "lfm2" }) |name| {
                if (std.mem.eql(u8, pre, name)) break true;
            } else false;
            if (!llama3_like and self.pre == .llama3)
                std.log.warn("pre-tokenizer '{s}' not implemented exactly, using llama3 rules", .{pre});
            self.ignore_merges = llama3_like;
            for (0..256) |b| {
                var buf: [4]u8 = undefined;
                const len = std.unicode.utf8Encode(byte_to_cp[b], &buf) catch unreachable;
                self.byte_tok[b] = self.map.get(buf[0..len]);
            }
            const ma = f.getArray("tokenizer.ggml.merges") orelse return error.MissingTokenizer;
            if (ma.len > std.math.maxInt(u32)) return error.InvalidTokenizer;
            try self.merges.ensureTotalCapacity(gpa, @intCast(ma.len));
            var mit = ma.strings() orelse return error.InvalidTokenizer;
            var cat: std.ArrayList(u8) = .empty;
            defer cat.deinit(gpa);
            for (0..ma.len) |rank| {
                const m = mit.next() orelse return error.InvalidTokenizer;
                const sp = std.mem.indexOfScalarPos(u8, m, 1, ' ') orelse continue;
                const a = self.map.get(m[0..sp]) orelse continue;
                const b = self.map.get(m[sp + 1 ..]) orelse continue;
                cat.clearRetainingCapacity();
                try cat.appendSlice(gpa, m[0..sp]);
                try cat.appendSlice(gpa, m[sp + 1 ..]);
                const id = self.map.get(cat.items) orelse continue;
                const gop = self.merges.getOrPutAssumeCapacity(pairKey(a, b));
                if (!gop.found_existing) gop.value_ptr.* = .{ .rank = @intCast(rank), .id = id };
            }
        }

        self.bos = if (f.getUint("tokenizer.ggml.bos_token_id")) |v| blk: {
            const id = std.math.cast(u32, v) orelse return error.InvalidTokenizer;
            if (id >= n) return error.InvalidTokenizer;
            break :blk id;
        } else null;
        self.eos = if (f.getUint("tokenizer.ggml.eos_token_id")) |v| blk: {
            const id = std.math.cast(u32, v) orelse return error.InvalidTokenizer;
            if (id >= n) return error.InvalidTokenizer;
            break :blk id;
        } else null;
        self.add_bos = f.getBool("tokenizer.ggml.add_bos_token") orelse (kind == .spm or is_gemma4);

        try self.buildPieces(gpa);
        try self.buildSpecials(gpa);
        try self.buildEog(gpa, f);
        return self;
    }

    pub fn deinit(self: *Tokenizer, gpa: Allocator) void {
        gpa.free(self.vocab);
        gpa.free(self.types);
        gpa.free(self.scores);
        self.map.deinit(gpa);
        self.merges.deinit(gpa);
        gpa.free(self.piece_off);
        gpa.free(self.piece_buf);
        gpa.free(self.specials);
        gpa.free(self.eog);
    }

    fn pairKey(a: u32, b: u32) u64 {
        comptime std.debug.assert(@sizeOf(u32) * 2 == @sizeOf(u64));
        return (@as(u64, a) << 32) | @as(u64, b);
    }

    fn isSpecial(t: TokType) bool {
        return t == .control or t == .user_defined;
    }

    fn buildPieces(self: *Tokenizer, gpa: Allocator) !void {
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(gpa);
        const off = try gpa.alloc(u32, self.vocab.len + 1);
        errdefer gpa.free(off);
        for (self.vocab, 0..) |s, id| {
            off[id] = std.math.cast(u32, buf.items.len) orelse return error.VocabTooLarge;
            switch (self.types[id]) {
                .control, .unused, .unknown => {},
                .user_defined => try buf.appendSlice(gpa, s),
                .byte => if ((self.kind == .spm or self.is_gemma4) and s.len == 6) {
                    try buf.append(gpa, std.fmt.parseInt(u8, s[3..5], 16) catch '?');
                } else try buf.appendSlice(gpa, s),
                else => if (self.kind == .spm or self.is_gemma4) {
                    var k: usize = 0;
                    while (k < s.len) {
                        if (std.mem.startsWith(u8, s[k..], "\u{2581}")) {
                            try buf.append(gpa, ' ');
                            k += 3;
                        } else {
                            try buf.append(gpa, s[k]);
                            k += 1;
                        }
                    }
                } else {
                    if (std.unicode.Utf8View.init(s)) |view| {
                        var cit = view.iterator();
                        while (cit.nextCodepoint()) |cp| {
                            if (cp < cp_to_byte.len and cp_to_byte[cp] >= 0) {
                                try buf.append(gpa, @intCast(cp_to_byte[cp]));
                            } else {
                                var tmp: [4]u8 = undefined;
                                const l = std.unicode.utf8Encode(cp, &tmp) catch 0;
                                try buf.appendSlice(gpa, tmp[0..l]);
                            }
                        }
                    } else |_| {
                        try buf.appendSlice(gpa, s);
                    }
                },
            }
        }
        off[self.vocab.len] = std.math.cast(u32, buf.items.len) orelse return error.VocabTooLarge;
        self.piece_off = off;
        self.piece_buf = try buf.toOwnedSlice(gpa);
    }

    fn buildSpecials(self: *Tokenizer, gpa: Allocator) !void {
        var list: std.ArrayList(u32) = .empty;
        errdefer list.deinit(gpa);
        for (self.types, 0..) |t, id| {
            if (isSpecial(t) and self.vocab[id].len > 0) {
                try list.append(gpa, @intCast(id));
                self.special_first.set(self.vocab[id][0]);
            }
        }
        std.mem.sort(u32, list.items, self, struct {
            fn lt(s: *Tokenizer, a: u32, b: u32) bool {
                const sa = s.vocab[a];
                const sb = s.vocab[b];
                if (sa[0] != sb[0]) return sa[0] < sb[0];
                return sa.len > sb.len;
            }
        }.lt);
        self.specials = try list.toOwnedSlice(gpa);
        self.special_buckets = @splat(.{});
        for (self.specials, 0..) |id, idx| {
            const b = self.vocab[id][0];
            if (self.special_buckets[b].len == 0) {
                self.special_buckets[b].start = @intCast(idx);
            }
            self.special_buckets[b].len += 1;
        }
    }

    fn buildEog(self: *Tokenizer, gpa: Allocator, f: *const gguf.File) !void {
        var list: std.ArrayList(u32) = .empty;
        errdefer list.deinit(gpa);
        if (self.eos) |e| try list.append(gpa, e);
        for ([_][]const u8{ "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id" }) |k| {
            if (f.getUint(k)) |v| {
                const id = std.math.cast(u32, v) orelse return error.InvalidTokenizer;
                if (id >= self.vocab.len) return error.InvalidTokenizer;
                if (std.mem.indexOfScalar(u32, list.items, id) == null) try list.append(gpa, id);
            }
        }
        for ([_][]const u8{ "<|eot_id|>", "<|eom_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>", "</s>", "<end_of_turn>", "<turn|>", "<|tool_response>", "<|end|>", "<｜end▁of▁sentence｜>" }) |s| {
            if (self.map.get(s)) |id| if (isSpecial(self.types[id]) and std.mem.indexOfScalar(u32, list.items, id) == null)
                try list.append(gpa, id);
        }
        self.eog = try list.toOwnedSlice(gpa);
    }

    pub fn isEog(self: *const Tokenizer, id: u32) bool {
        return std.mem.indexOfScalar(u32, self.eog, id) != null;
    }

    pub fn piece(self: *const Tokenizer, id: u32) []const u8 {
        if (id >= self.vocab.len or id + 1 >= self.piece_off.len) return "";
        return self.piece_buf[self.piece_off[id]..self.piece_off[id + 1]];
    }

    pub fn tokenId(self: *const Tokenizer, s: []const u8) ?u32 {
        return self.map.get(s);
    }

    fn normalTokenId(self: *const Tokenizer, s: []const u8) ?u32 {
        const id = self.map.get(s) orelse return null;
        if (self.types.len > 0 and self.types[id] != .normal) return null;
        return id;
    }

    /// Append BOS when `self.add_bos` is set and the first segment doesn't already
    /// begin with the BOS string under special-token parsing.
    pub fn appendBosIfNeeded(self: *const Tokenizer, gpa: Allocator, first_text: []const u8, parse_special: bool, out: *std.ArrayList(u32)) !void {
        if (self.add_bos) if (self.bos) |b| {
            const matched = parse_special and first_text.len > 0 and self.special_first.isSet(first_text[0]) and self.matchSpecial(first_text) == b;
            if (!matched) try out.append(gpa, b);
        };
    }

    /// Encode a text span without emitting BOS, preserving `first_fragment` state
    /// across adjacent template/text segments.
    pub fn encodeSpan(self: *const Tokenizer, gpa: Allocator, text: []const u8, parse_special: bool, first_fragment: *bool, out: *std.ArrayList(u32)) !void {
        var start: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            if (parse_special and self.special_first.isSet(text[i])) {
                if (self.matchSpecial(text[i..])) |id| {
                    if (i > start) {
                        try self.encodeText(gpa, text[start..i], first_fragment.*, out);
                        first_fragment.* = false;
                    }
                    try out.append(gpa, id);
                    first_fragment.* = false;
                    i += self.vocab[id].len;
                    start = i;
                    continue;
                }
            }
            i += 1;
        }
        if (text.len > start) {
            try self.encodeText(gpa, text[start..], first_fragment.*, out);
            first_fragment.* = false;
        }
    }

    /// Encode text. Special-token strings are matched when `parse_special`;
    /// then a text that already starts with the BOS string (chat templates)
    /// gets no second BOS from `add_bos`.
    pub fn encode(self: *const Tokenizer, gpa: Allocator, text: []const u8, add_bos: bool, parse_special: bool, out: *std.ArrayList(u32)) !void {
        if (add_bos) try self.appendBosIfNeeded(gpa, text, parse_special, out);
        var first_fragment = true;
        try self.encodeSpan(gpa, text, parse_special, &first_fragment, out);
    }

    fn matchSpecial(self: *const Tokenizer, s: []const u8) ?u32 {
        const b = self.special_buckets[s[0]];
        for (self.specials[b.start .. b.start + b.len]) |id| if (std.mem.startsWith(u8, s, self.vocab[id])) return id;
        return null;
    }

    fn encodeText(self: *const Tokenizer, gpa: Allocator, text: []const u8, first: bool, out: *std.ArrayList(u32)) !void {
        if (self.is_gemma4) {
            try self.encodeGemma4(gpa, text, out);
        } else switch (self.kind) {
            .bpe => try self.encodeBpe(gpa, text, out),
            .spm => try self.encodeSpm(gpa, text, first, out),
        }
    }

    fn encodeGemma4(self: *const Tokenizer, gpa: Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        var i: usize = 0;
        var syms: std.ArrayList(u32) = .empty;
        defer syms.deinit(gpa);
        var norm: std.ArrayList(u8) = .empty;
        defer norm.deinit(gpa);

        while (i < text.len) {
            if (text[i] == '\n') {
                var j = i + 1;
                while (j < text.len and text[j] == '\n') : (j += 1) {}
                var rem = text[i..j];
                i = j;
                while (rem.len > 0) {
                    if (rem.len <= self.max_nl_len) {
                        if (self.normalTokenId(rem)) |id| {
                            try out.append(gpa, id);
                            break;
                        }
                    }
                    var matched = false;
                    var prefix_len = @min(rem.len - 1, self.max_nl_len);
                    while (prefix_len > 0) : (prefix_len -= 1) {
                        if (self.normalTokenId(rem[0..prefix_len])) |id| {
                            try out.append(gpa, id);
                            rem = rem[prefix_len..];
                            matched = true;
                            break;
                        }
                    }
                    if (!matched) {
                        if (self.byte_tok['\n']) |id| {
                            try out.append(gpa, id);
                        }
                        rem = rem[1..];
                    }
                }
                continue;
            }
            var j = i + 1;
            while (j < text.len and text[j] != '\n') : (j += 1) {}
            const chunk = text[i..j];
            i = j;

            norm.clearRetainingCapacity();
            for (chunk) |c| {
                if (c == ' ') try norm.appendSlice(gpa, "\u{2581}") else try norm.append(gpa, c);
            }

            syms.clearRetainingCapacity();
            var k: usize = 0;
            const s = norm.items;
            while (k < s.len) {
                if (utf8StepLen(s[k..])) |l| {
                    const cp_bytes = s[k .. k + l];
                    k += l;
                    if (self.normalTokenId(cp_bytes)) |id| {
                        try syms.append(gpa, id);
                    } else {
                        for (cp_bytes) |b| {
                            if (self.byte_tok[b]) |t| try syms.append(gpa, t);
                        }
                    }
                } else {
                    if (self.byte_tok[s[k]]) |t| try syms.append(gpa, t);
                    k += 1;
                }
            }

            try self.bpeMerge(gpa, &syms);
            try out.appendSlice(gpa, syms.items);
        }
    }

    // ----------------------------------------------------------------- BPE

    fn encodeBpe(self: *const Tokenizer, gpa: Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        var cps: std.ArrayList(Cp) = .empty;
        defer cps.deinit(gpa);
        try decodeCps(gpa, text, &cps);
        var syms: std.ArrayList(u32) = .empty;
        defer syms.deinit(gpa);
        var mapped: std.ArrayList(u8) = .empty;
        defer mapped.deinit(gpa);

        var i: usize = 0;
        while (i < cps.items.len) {
            const j = splitAt(self.pre, cps.items, i);
            const a = cps.items[i].off;
            const b = if (j < cps.items.len) cps.items[j].off else text.len;
            try self.bpeWord(gpa, text[a..b], &syms, &mapped, out);
            i = j;
        }
    }

    const BpeNode = struct {
        val: u32,
        prev: ?u32,
        next: ?u32,
        deleted: bool,
    };

    const BpeHeapItem = struct {
        rank: u32,
        id: u32,
        left: u32,
        right: u32,
    };

    fn bpeHeapLess(a: BpeHeapItem, b: BpeHeapItem) bool {
        return a.rank < b.rank or (a.rank == b.rank and a.left < b.left);
    }

    fn heapPush(comptime T: type, comptime better: fn (T, T) bool, heap: *std.ArrayList(T), item: T, gpa: Allocator) !void {
        try heap.append(gpa, item);
        var i = heap.items.len - 1;
        while (i > 0) {
            const parent = (i - 1) / 2;
            if (better(heap.items[i], heap.items[parent])) {
                std.mem.swap(T, &heap.items[i], &heap.items[parent]);
                i = parent;
            } else break;
        }
    }

    fn heapPop(comptime T: type, comptime better: fn (T, T) bool, heap: *std.ArrayList(T)) ?T {
        if (heap.items.len == 0) return null;
        const top = heap.items[0];
        const last = heap.pop() orelse unreachable;
        if (heap.items.len > 0) {
            heap.items[0] = last;
            var i: usize = 0;
            while (true) {
                var smallest = i;
                const left = 2 * i + 1;
                const right = 2 * i + 2;
                if (left < heap.items.len and better(heap.items[left], heap.items[smallest])) smallest = left;
                if (right < heap.items.len and better(heap.items[right], heap.items[smallest])) smallest = right;
                if (smallest != i) {
                    std.mem.swap(T, &heap.items[i], &heap.items[smallest]);
                    i = smallest;
                } else break;
            }
        }
        return top;
    }

    /// Performs BPE merge in-place on a list of symbol token IDs.
    /// Uses fast O(N) scan for words <= 16 characters (L1 cache friendly, 0 allocations);
    /// switches to O(N log N) Min-Heap Priority Queue with Doubly Linked List for long sequences.
    pub fn bpeMerge(self: *const Tokenizer, gpa: Allocator, syms: *std.ArrayList(u32)) !void {
        if (syms.items.len <= 1) return;

        if (syms.items.len <= 16) {
            while (syms.items.len > 1) {
                var best: ?Merge = null;
                var at: usize = 0;
                for (0..syms.items.len - 1) |k| {
                    if (self.merges.get(pairKey(syms.items[k], syms.items[k + 1]))) |m| {
                        if (best == null or m.rank < best.?.rank) {
                            best = m;
                            at = k;
                        }
                    }
                }
                const m = best orelse break;
                syms.items[at] = m.id;
                _ = syms.orderedRemove(at + 1);
            }
            return;
        }

        const n = syms.items.len;
        const nodes = try gpa.alloc(BpeNode, n);
        defer gpa.free(nodes);

        for (syms.items, 0..) |val, idx| {
            nodes[idx] = .{
                .val = val,
                .prev = if (idx > 0) @intCast(idx - 1) else null,
                .next = if (idx + 1 < n) @intCast(idx + 1) else null,
                .deleted = false,
            };
        }

        var heap: std.ArrayList(BpeHeapItem) = .empty;
        defer heap.deinit(gpa);
        try heap.ensureTotalCapacity(gpa, n * 2);

        for (0..n - 1) |idx| {
            if (self.merges.get(pairKey(nodes[idx].val, nodes[idx + 1].val))) |m| {
                try heapPush(BpeHeapItem, bpeHeapLess, &heap, .{
                    .rank = m.rank,
                    .id = m.id,
                    .left = @intCast(idx),
                    .right = @intCast(idx + 1),
                }, gpa);
            }
        }

        while (heapPop(BpeHeapItem, bpeHeapLess, &heap)) |item| {
            if (nodes[item.left].deleted or nodes[item.right].deleted) continue;
            if (nodes[item.left].next != item.right) continue;

            const cur_m = self.merges.get(pairKey(nodes[item.left].val, nodes[item.right].val)) orelse continue;
            if (cur_m.rank != item.rank) continue;

            // Merge right into left
            nodes[item.left].val = item.id;
            nodes[item.right].deleted = true;
            const nxt = nodes[item.right].next;
            nodes[item.left].next = nxt;
            if (nxt) |nxt_id| {
                nodes[nxt_id].prev = item.left;
            }

            // Check new adjacent pair on the left
            if (nodes[item.left].prev) |prev_id| {
                if (self.merges.get(pairKey(nodes[prev_id].val, nodes[item.left].val))) |m_prev| {
                    try heapPush(BpeHeapItem, bpeHeapLess, &heap, .{
                        .rank = m_prev.rank,
                        .id = m_prev.id,
                        .left = prev_id,
                        .right = item.left,
                    }, gpa);
                }
            }

            // Check new adjacent pair on the right
            if (nodes[item.left].next) |next_id| {
                if (self.merges.get(pairKey(nodes[item.left].val, nodes[next_id].val))) |m_next| {
                    try heapPush(BpeHeapItem, bpeHeapLess, &heap, .{
                        .rank = m_next.rank,
                        .id = m_next.id,
                        .left = item.left,
                        .right = next_id,
                    }, gpa);
                }
            }
        }

        syms.clearRetainingCapacity();
        var cur: ?u32 = 0;
        while (cur) |c| {
            try syms.append(gpa, nodes[c].val);
            cur = nodes[c].next;
        }
    }

    fn bpeWord(self: *const Tokenizer, gpa: Allocator, word: []const u8, syms: *std.ArrayList(u32), mapped: *std.ArrayList(u8), out: *std.ArrayList(u32)) !void {
        if (self.ignore_merges) {
            mapped.clearRetainingCapacity();
            for (word) |c| {
                var tmp: [4]u8 = undefined;
                const l = std.unicode.utf8Encode(byte_to_cp[c], &tmp) catch unreachable;
                try mapped.appendSlice(gpa, tmp[0..l]);
            }
            if (self.normalTokenId(mapped.items)) |id| return out.append(gpa, id);
        }
        syms.clearRetainingCapacity();
        for (word) |c| if (self.byte_tok[c]) |t| try syms.append(gpa, t);
        try self.bpeMerge(gpa, syms);
        try out.appendSlice(gpa, syms.items);
    }

    // ----------------------------------------------------------------- SPM

    fn encodeSpm(self: *const Tokenizer, gpa: Allocator, text: []const u8, first: bool, out: *std.ArrayList(u32)) !void {
        var norm: std.ArrayList(u8) = .empty;
        defer norm.deinit(gpa);
        if (first and self.add_space_prefix) try norm.appendSlice(gpa, "\u{2581}");
        for (text) |c| {
            if (c == ' ') try norm.appendSlice(gpa, "\u{2581}") else try norm.append(gpa, c);
        }
        const s = norm.items;
        const Sym = struct { a: usize, b: usize };
        var syms: std.ArrayList(Sym) = .empty;
        defer syms.deinit(gpa);
        var k: usize = 0;
        while (k < s.len) {
            const l = utf8StepLen(s[k..]) orelse 1;
            try syms.append(gpa, .{ .a = k, .b = k + l });
            k += l;
        }
        if (syms.items.len <= 16) {
            while (syms.items.len > 1) {
                var best_score: f32 = -std.math.inf(f32);
                var best_at: ?usize = null;
                for (0..syms.items.len - 1) |q| {
                    if (self.normalTokenId(s[syms.items[q].a..syms.items[q + 1].b])) |id| {
                        if (self.scores[id] > best_score) {
                            best_score = self.scores[id];
                            best_at = q;
                        }
                    }
                }
                const q = best_at orelse break;
                syms.items[q].b = syms.items[q + 1].b;
                _ = syms.orderedRemove(q + 1);
            }
        } else {
            const SpmNode = struct {
                a: usize,
                b: usize,
                prev: ?u32,
                next: ?u32,
                deleted: bool,
            };
            const SpmHeapItem = struct {
                score: f32,
                left: u32,
                right: u32,
                len: usize,
            };
            const spmBetter = struct {
                fn less(a: SpmHeapItem, b: SpmHeapItem) bool {
                    if (a.score != b.score) return a.score > b.score;
                    return a.left < b.left;
                }
                fn pushCand(
                    tok: *const Tokenizer,
                    str: []const u8,
                    nodes_arr: []const SpmNode,
                    h: *std.ArrayList(SpmHeapItem),
                    left: u32,
                    right: u32,
                    alloc: Allocator,
                ) !void {
                    if (tok.normalTokenId(str[nodes_arr[left].a..nodes_arr[right].b])) |id| {
                        const sc = tok.scores[id];
                        if (sc > -std.math.inf(f32)) {
                            try heapPush(SpmHeapItem, less, h, .{
                                .score = sc,
                                .left = left,
                                .right = right,
                                .len = nodes_arr[right].b - nodes_arr[left].a,
                            }, alloc);
                        }
                    }
                }
            };

            const n = syms.items.len;
            const nodes = try gpa.alloc(SpmNode, n);
            defer gpa.free(nodes);
            for (syms.items, 0..) |sym, idx| {
                nodes[idx] = .{
                    .a = sym.a,
                    .b = sym.b,
                    .prev = if (idx > 0) @intCast(idx - 1) else null,
                    .next = if (idx + 1 < n) @intCast(idx + 1) else null,
                    .deleted = false,
                };
            }

            var heap: std.ArrayList(SpmHeapItem) = .empty;
            defer heap.deinit(gpa);
            try heap.ensureTotalCapacity(gpa, n * 2);

            for (0..n - 1) |idx| {
                try spmBetter.pushCand(self, s, nodes, &heap, @intCast(idx), @intCast(idx + 1), gpa);
            }

            while (heapPop(SpmHeapItem, spmBetter.less, &heap)) |item| {
                if (nodes[item.left].deleted or nodes[item.right].deleted) continue;
                if (nodes[item.left].next != item.right) continue;
                if ((nodes[item.right].b - nodes[item.left].a) != item.len) continue;

                nodes[item.left].b = nodes[item.right].b;
                nodes[item.right].deleted = true;
                const nxt = nodes[item.right].next;
                nodes[item.left].next = nxt;
                if (nxt) |nxt_id| {
                    nodes[nxt_id].prev = item.left;
                }

                if (nodes[item.left].prev) |prev_id| {
                    try spmBetter.pushCand(self, s, nodes, &heap, prev_id, item.left, gpa);
                }
                if (nodes[item.left].next) |next_id| {
                    try spmBetter.pushCand(self, s, nodes, &heap, item.left, next_id, gpa);
                }
            }

            syms.clearRetainingCapacity();
            var cur: ?u32 = 0;
            while (cur) |idx| : (cur = nodes[idx].next) {
                try syms.append(gpa, .{ .a = nodes[idx].a, .b = nodes[idx].b });
            }
        }
        for (syms.items) |sym| {
            if (self.normalTokenId(s[sym.a..sym.b])) |id| {
                try out.append(gpa, id);
            } else for (s[sym.a..sym.b]) |c| {
                if (self.byte_tok[c]) |t| try out.append(gpa, t);
            }
        }
    }
};

// --------------------------------------------------------------------------
// GPT-2 byte <-> unicode mapping

const byte_to_cp: [256]u21 = blk: {
    var m: [256]u21 = undefined;
    var n: u21 = 0;
    for (0..256) |b| {
        if ((b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255)) {
            m[b] = b;
        } else {
            m[b] = 256 + n;
            n += 1;
        }
    }
    break :blk m;
};

const cp_to_byte: [324]i16 = blk: {
    var m: [324]i16 = @splat(-1);
    for (byte_to_cp, 0..) |cp, b| m[cp] = b;
    break :blk m;
};

// --------------------------------------------------------------------------
// Pre-tokenizer (hand-written equivalent of the split regexes)

const Cp = struct { cp: u21, off: usize };

fn utf8StepLen(s: []const u8) ?usize {
    const l = std.unicode.utf8ByteSequenceLength(s[0]) catch return null;
    if (l > s.len) return null;
    _ = std.unicode.utf8Decode(s[0..l]) catch return null;
    return l;
}

fn decodeCps(gpa: Allocator, text: []const u8, out: *std.ArrayList(Cp)) !void {
    var i: usize = 0;
    while (i < text.len) {
        if (utf8StepLen(text[i..])) |l| {
            const cp = std.unicode.utf8Decode(text[i..][0..l]) catch unreachable;
            try out.append(gpa, .{ .cp = cp, .off = i });
            i += l;
        } else {
            try out.append(gpa, .{ .cp = 0xFFFD, .off = i });
            i += 1;
        }
    }
}

const Class = enum { letter, number, space, other };

fn inRanges(cp: u21, comptime ranges: []const [2]u21) bool {
    comptime {
        for (ranges, 0..) |r, idx| {
            std.debug.assert(r[0] <= r[1]);
            if (idx > 0) std.debug.assert(ranges[idx - 1][1] < r[0]);
        }
    }
    var l: usize = 0;
    var r: usize = ranges.len;
    while (l < r) {
        const m = l + (r - l) / 2;
        if (cp < ranges[m][0]) {
            r = m;
        } else if (cp > ranges[m][1]) {
            l = m + 1;
        } else {
            return true;
        }
    }
    return false;
}

/// Approximate Unicode general-category classes (\p{L}, \p{N}, \s, rest).
/// ASCII is exact; non-ASCII covers common punctuation, symbols, digits,
/// combining marks and spaces; everything else counts as a letter.
pub fn classify(cp: u21) Class {
    if (cp < 128) {
        const c: u8 = @intCast(cp);
        if (std.ascii.isAlphabetic(c)) return .letter;
        if (std.ascii.isDigit(c)) return .number;
        if (c == ' ' or (c >= 9 and c <= 13)) return .space;
        return .other;
    }
    if (inRanges(cp, &.{
        .{ 0x85, 0x85 },
        .{ 0xA0, 0xA0 },
        .{ 0x1680, 0x1680 },
        .{ 0x2000, 0x200A },
        .{ 0x2028, 0x2029 },
        .{ 0x202F, 0x202F },
        .{ 0x205F, 0x205F },
        .{ 0x3000, 0x3000 },
    })) return .space;
    if (inRanges(cp, &.{
        .{ 0xB2, 0xB3 },       .{ 0xB9, 0xB9 },       .{ 0xBC, 0xBE },       .{ 0x660, 0x669 },
        .{ 0x6F0, 0x6F9 },     .{ 0x7C0, 0x7C9 },     .{ 0x966, 0x96F },     .{ 0x9E6, 0x9EF },
        .{ 0xA66, 0xA6F },     .{ 0xAE6, 0xAEF },     .{ 0xB66, 0xB6F },     .{ 0xBE6, 0xBF2 },
        .{ 0xC66, 0xC6F },     .{ 0xCE6, 0xCEF },     .{ 0xD66, 0xD78 },     .{ 0xE50, 0xE59 },
        .{ 0xED0, 0xED9 },     .{ 0xF20, 0xF33 },     .{ 0x1040, 0x1049 },   .{ 0x17E0, 0x17E9 },
        .{ 0x1810, 0x1819 },   .{ 0x2070, 0x2070 },   .{ 0x2074, 0x2079 },   .{ 0x2080, 0x2089 },
        .{ 0x2150, 0x2189 },   .{ 0x2460, 0x249B },   .{ 0x24EA, 0x24FF },   .{ 0x2776, 0x2793 },
        .{ 0x3007, 0x3007 },   .{ 0x3021, 0x3029 },   .{ 0x3038, 0x303A },   .{ 0x3192, 0x3195 },
        .{ 0x3220, 0x3229 },   .{ 0x3248, 0x324F },   .{ 0x3251, 0x325F },   .{ 0x3280, 0x3289 },
        .{ 0x32B1, 0x32BF },   .{ 0xFF10, 0xFF19 },   .{ 0x10107, 0x10133 }, .{ 0x102E0, 0x102FB },
        .{ 0x104A0, 0x104A9 }, .{ 0x11066, 0x1106F }, .{ 0x16B5B, 0x16B61 }, .{ 0x1D2E0, 0x1D2F3 },
        .{ 0x1D7CE, 0x1D7FF }, .{ 0x1E950, 0x1E959 }, .{ 0x1F100, 0x1F10C },
    })) return .number;
    if (inRanges(cp, &.{
        // Latin-1 punctuation & symbols (letters ª µ º excluded)
        .{ 0xA1, 0xA9 },       .{ 0xAB, 0xB1 },       .{ 0xB4, 0xB4 },        .{ 0xB6, 0xB8 },
        .{ 0xBB, 0xBB },       .{ 0xBF, 0xBF },       .{ 0xD7, 0xD7 },        .{ 0xF7, 0xF7 },
        // Modifier symbols, combining marks
        .{ 0x2C2, 0x2C5 },     .{ 0x2D2, 0x2DF },     .{ 0x2E5, 0x2EB },      .{ 0x2ED, 0x2ED },
        .{ 0x2EF, 0x36F },     .{ 0x375, 0x375 },     .{ 0x37E, 0x37E },      .{ 0x384, 0x385 },
        .{ 0x387, 0x387 },     .{ 0x3F6, 0x3F6 },     .{ 0x482, 0x489 },      .{ 0x55A, 0x55F },
        .{ 0x589, 0x58A },     .{ 0x58D, 0x58F },     .{ 0x591, 0x5C7 },      .{ 0x5F3, 0x5F4 },
        .{ 0x600, 0x61F },     .{ 0x64B, 0x65F },     .{ 0x66A, 0x66D },      .{ 0x670, 0x670 },
        .{ 0x6D4, 0x6D4 },     .{ 0x6D6, 0x6ED },     .{ 0x6FD, 0x6FE },      .{ 0x700, 0x70F },
        .{ 0x711, 0x711 },     .{ 0x730, 0x74A },     .{ 0x7A6, 0x7B0 },      .{ 0x900, 0x903 },
        .{ 0x93A, 0x93C },     .{ 0x93E, 0x94F },     .{ 0x951, 0x957 },      .{ 0x962, 0x965 },
        .{ 0x970, 0x970 },     .{ 0x981, 0x983 },     .{ 0x9BC, 0x9BC },      .{ 0x9BE, 0x9CD },
        .{ 0x9D7, 0x9D7 },     .{ 0x9E2, 0x9E3 },     .{ 0xA01, 0xA03 },      .{ 0xA3C, 0xA51 },
        .{ 0xA70, 0xA71 },     .{ 0xA81, 0xA83 },     .{ 0xABC, 0xABC },      .{ 0xABE, 0xACD },
        .{ 0xB01, 0xB03 },     .{ 0xB3C, 0xB3C },     .{ 0xB3E, 0xB57 },      .{ 0xBBE, 0xBCD },
        .{ 0xC00, 0xC04 },     .{ 0xC3E, 0xC56 },     .{ 0xC81, 0xC83 },      .{ 0xCBC, 0xCBC },
        .{ 0xCBE, 0xCD6 },     .{ 0xD00, 0xD03 },     .{ 0xD3E, 0xD57 },      .{ 0xE31, 0xE31 },
        .{ 0xE34, 0xE3A },     .{ 0xE3F, 0xE3F },     .{ 0xE47, 0xE4F },      .{ 0xEB1, 0xEB1 },
        .{ 0xEB4, 0xEBC },     .{ 0xEC8, 0xECE },     .{ 0xF01, 0xF17 },      .{ 0xF3A, 0xF3F },
        .{ 0xF71, 0xF87 },     .{ 0x102B, 0x103E },   .{ 0x104A, 0x104F },    .{ 0x10FB, 0x10FB },
        .{ 0x1360, 0x1368 },   .{ 0x16EB, 0x16ED },   .{ 0x17B4, 0x17D6 },    .{ 0x1800, 0x180F },
        .{ 0x1AB0, 0x1AFF },   .{ 0x1DC0, 0x1DFF },   .{ 0x1FBD, 0x1FBD },    .{ 0x1FBF, 0x1FC1 },
        .{ 0x1FCD, 0x1FCF },   .{ 0x1FDD, 0x1FDF },   .{ 0x1FED, 0x1FEF },    .{ 0x1FFD, 0x1FFE },
        // General punctuation, super/subscript signs, currency, combining for symbols
        .{ 0x200B, 0x2027 },   .{ 0x2030, 0x205E },   .{ 0x2060, 0x206F },    .{ 0x207A, 0x207E },
        .{ 0x208A, 0x208E },   .{ 0x20A0, 0x20FF },
        // Letterlike symbols, arrows, misc technical, geometric shapes, dingbats
          .{ 0x2100, 0x2101 },    .{ 0x2103, 0x2106 },
        .{ 0x2108, 0x2109 },   .{ 0x2114, 0x2114 },   .{ 0x2116, 0x2118 },    .{ 0x211E, 0x2123 },
        .{ 0x2125, 0x2125 },   .{ 0x2127, 0x2127 },   .{ 0x2129, 0x2129 },    .{ 0x212E, 0x212E },
        .{ 0x213A, 0x213B },   .{ 0x2140, 0x2144 },   .{ 0x214A, 0x214D },    .{ 0x214F, 0x214F },
        .{ 0x218A, 0x245F },   .{ 0x249C, 0x24E9 },   .{ 0x2500, 0x2775 },    .{ 0x2794, 0x2BFF },
        .{ 0x2CE5, 0x2CEA },   .{ 0x2CF9, 0x2CFF },   .{ 0x2DE0, 0x2E7F },    .{ 0x2E80, 0x2FFF },
        .{ 0x3001, 0x3004 },   .{ 0x3008, 0x3020 },   .{ 0x302A, 0x3030 },    .{ 0x3036, 0x3037 },
        .{ 0x303D, 0x303F },   .{ 0x3099, 0x309C },   .{ 0x30A0, 0x30A0 },    .{ 0x30FB, 0x30FB },
        .{ 0x3190, 0x3191 },   .{ 0x3196, 0x319F },   .{ 0x31C0, 0x31E3 },    .{ 0x3200, 0x321E },
        .{ 0x322A, 0x3247 },   .{ 0x3250, 0x3250 },   .{ 0x3260, 0x327F },    .{ 0x328A, 0x32B0 },
        .{ 0x32C0, 0x33FF },   .{ 0x4DC0, 0x4DFF },   .{ 0xA490, 0xA4C6 },    .{ 0xA4FE, 0xA4FF },
        .{ 0xA60D, 0xA60F },   .{ 0xA66F, 0xA67E },   .{ 0xA69E, 0xA69F },    .{ 0xA6F0, 0xA6F7 },
        .{ 0xA700, 0xA716 },   .{ 0xA720, 0xA721 },   .{ 0xA789, 0xA78A },    .{ 0xA802, 0xA802 },
        .{ 0xA806, 0xA806 },   .{ 0xA80B, 0xA80B },   .{ 0xA823, 0xA82B },    .{ 0xA874, 0xA877 },
        .{ 0xA880, 0xA881 },   .{ 0xA8B4, 0xA8C5 },   .{ 0xA8CE, 0xA8CF },    .{ 0xA8E0, 0xA8F1 },
        .{ 0xA8F8, 0xA8FA },   .{ 0xA8FC, 0xA8FC },   .{ 0xE000, 0xF8FF },    .{ 0xFB1E, 0xFB1E },
        .{ 0xFB29, 0xFB29 },   .{ 0xFD3E, 0xFD3F },   .{ 0xFDFC, 0xFDFF },    .{ 0xFE00, 0xFE6F },
        .{ 0xFEFF, 0xFEFF },   .{ 0xFF01, 0xFF0F },   .{ 0xFF1A, 0xFF20 },    .{ 0xFF3B, 0xFF40 },
        .{ 0xFF5B, 0xFF65 },   .{ 0xFFE0, 0xFFFD },   .{ 0x16FE0, 0x16FE4 },  .{ 0x1BC9D, 0x1BC9F },
        .{ 0x1D000, 0x1D245 }, .{ 0x1D360, 0x1D378 }, .{ 0x1DA9F, 0x1DAAF },  .{ 0x1F000, 0x1F0FF },
        .{ 0x1F10D, 0x1FBFF }, .{ 0xE0000, 0xE01EF }, .{ 0xF0000, 0x10FFFF },
    })) return .other;
    return .letter;
}

fn isNl(cp: u21) bool {
    return cp == '\r' or cp == '\n';
}

fn lower(cp: u21) u21 {
    return if (cp >= 'A' and cp <= 'Z') cp + 32 else cp;
}

/// End (exclusive) of the pre-token starting at `i`.
fn splitAt(pre: Pre, cps: []const Cp, i: usize) usize {
    const n = cps.len;
    const cls = struct {
        fn f(s: []const Cp, k: usize) Class {
            return classify(s[k].cp);
        }
    }.f;
    const c = cps[i].cp;
    const ci = cls(cps, i);

    // 'contractions (case-insensitive except for gpt2)
    if (c == '\'' and i + 1 < n) {
        const fold = pre != .gpt2;
        const c1 = if (fold) lower(cps[i + 1].cp) else cps[i + 1].cp;
        if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') return i + 2;
        if (i + 2 < n) {
            const c2 = if (fold) lower(cps[i + 2].cp) else cps[i + 2].cp;
            if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) return i + 3;
        }
    }

    if (pre == .gpt2) {
        // ' ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+'
        var j = i;
        if (c == ' ' and i + 1 < n and cls(cps, i + 1) != .space) j += 1;
        const k = cls(cps, j);
        if (k != .space) {
            j += 1;
            while (j < n and cls(cps, j) == k) j += 1;
            return j;
        }
    } else {
        // [^\r\n\p{L}\p{N}]?\p{L}+
        if (ci == .letter or (!isNl(c) and ci != .number and i + 1 < n and cls(cps, i + 1) == .letter)) {
            var j = i + 1;
            while (j < n and cls(cps, j) == .letter) j += 1;
            return j;
        }
        // \p{N}{1,3} (llama3) or \p{N} (qwen2)
        if (ci == .number) {
            const max: usize = if (pre == .qwen2) 1 else 3;
            var j = i + 1;
            while (j < n and j - i < max and cls(cps, j) == .number) j += 1;
            return j;
        }
        // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
        var j = i;
        if (c == ' ') j += 1;
        if (j < n and cls(cps, j) == .other) {
            j += 1;
            while (j < n and cls(cps, j) == .other) j += 1;
            while (j < n and isNl(cps[j].cp)) j += 1;
            return j;
        }
    }

    if (ci == .space) {
        var j = i;
        var last_nl: ?usize = null;
        while (j < n and cls(cps, j) == .space) : (j += 1) {
            if (isNl(cps[j].cp)) last_nl = j;
        }
        // \s*[\r\n]+
        if (pre != .gpt2) if (last_nl) |l| return l + 1;
        // \s+(?!\S) then \s+
        if (j == n or j - i == 1) return j;
        return j - 1;
    }
    return i + 1;
}

test "llama3 pre-tokenizer splits like the reference regex" {
    const gpa = std.testing.allocator;
    const cases = [_]struct { in: []const u8, out: []const []const u8 }{
        .{ .in = "Hello world", .out = &.{ "Hello", " world" } },
        .{ .in = "I'm  12345 ok!!\n\n x", .out = &.{ "I", "'m", " ", " ", "123", "45", " ok", "!!\n\n", " x" } },
        .{ .in = "a  \n  b", .out = &.{ "a", "  \n", " ", " b" } },
        .{ .in = "(hello) Привіт, світе", .out = &.{ "(hello", ")", " Привіт", ",", " світе" } },
        .{ .in = "x   ", .out = &.{ "x", "   " } },
    };
    for (cases) |cs| {
        var cps: std.ArrayList(Cp) = .empty;
        defer cps.deinit(gpa);
        try decodeCps(gpa, cs.in, &cps);
        var got: std.ArrayList([]const u8) = .empty;
        defer got.deinit(gpa);
        var i: usize = 0;
        while (i < cps.items.len) {
            const j = splitAt(.llama3, cps.items, i);
            const a = cps.items[i].off;
            const b = if (j < cps.items.len) cps.items[j].off else cs.in.len;
            try got.append(gpa, cs.in[a..b]);
            i = j;
        }
        try std.testing.expectEqual(cs.out.len, got.items.len);
        for (cs.out, got.items) |e, g| try std.testing.expectEqualStrings(e, g);
    }
}

test "Unicode classification covers expanded categories with fast binary search" {
    // Letters (ASCII, Cyrillic, Latin-1 supplement)
    try std.testing.expectEqual(Class.letter, classify('A'));
    try std.testing.expectEqual(Class.letter, classify('z'));
    try std.testing.expectEqual(Class.letter, classify(0x041F)); // 'П'
    try std.testing.expectEqual(Class.letter, classify(0x0456)); // 'і'

    // Spaces
    try std.testing.expectEqual(Class.space, classify(' '));
    try std.testing.expectEqual(Class.space, classify('\t'));
    try std.testing.expectEqual(Class.space, classify(0x00A0)); // NBSP
    try std.testing.expectEqual(Class.space, classify(0x2003)); // EM SPACE
    try std.testing.expectEqual(Class.space, classify(0x3000)); // IDEOGRAPHIC SPACE

    // Numbers (ASCII, full-width, Indic, Adlam, Mayan)
    try std.testing.expectEqual(Class.number, classify('0'));
    try std.testing.expectEqual(Class.number, classify('9'));
    try std.testing.expectEqual(Class.number, classify(0xFF15)); // Fullwidth '５'
    try std.testing.expectEqual(Class.number, classify(0x0661)); // Arabic-Indic digit 1
    try std.testing.expectEqual(Class.number, classify(0x1E950)); // Adlam digit 0
    try std.testing.expectEqual(Class.number, classify(0x1D2E0)); // Mayan numeral 0

    // Punctuation and symbols
    try std.testing.expectEqual(Class.other, classify('!'));
    try std.testing.expectEqual(Class.other, classify(0x1F600)); // 😀
    try std.testing.expectEqual(Class.other, classify(0x1F3FB)); // Emoji modifier (skin tone)
    try std.testing.expectEqual(Class.other, classify(0x1F1FA)); // Regional indicator 'U'
    try std.testing.expectEqual(Class.other, classify(0x1FB00)); // Symbols for Legacy Computing
}

test "BPE priority queue matches linear merge on long token sequences" {
    const gpa = std.testing.allocator;

    var tok: Tokenizer = undefined;
    tok.merges = .empty;
    defer tok.merges.deinit(gpa);

    // Populate a test merge vocabulary
    // Tokens:
    // 1 + 2 -> 10 (rank 0)
    // 10 + 3 -> 11 (rank 1)
    // 4 + 5 -> 12 (rank 2)
    // 12 + 6 -> 13 (rank 3)
    // 11 + 13 -> 14 (rank 4)
    try tok.merges.put(gpa, Tokenizer.pairKey(1, 2), .{ .rank = 0, .id = 10 });
    try tok.merges.put(gpa, Tokenizer.pairKey(10, 3), .{ .rank = 1, .id = 11 });
    try tok.merges.put(gpa, Tokenizer.pairKey(4, 5), .{ .rank = 2, .id = 12 });
    try tok.merges.put(gpa, Tokenizer.pairKey(12, 6), .{ .rank = 3, .id = 13 });
    try tok.merges.put(gpa, Tokenizer.pairKey(11, 13), .{ .rank = 4, .id = 14 });

    // Build a sequence with > 16 tokens to trigger the priority queue branch:
    // [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6] (length = 18)
    const base_pat = [_]u32{ 1, 2, 3, 4, 5, 6 };
    var syms_pq: std.ArrayList(u32) = .empty;
    defer syms_pq.deinit(gpa);
    for (0..3) |_| try syms_pq.appendSlice(gpa, &base_pat);

    try tok.bpeMerge(gpa, &syms_pq);

    // Each block [1, 2, 3, 4, 5, 6] should merge to 14:
    // 1+2->10, 10+3->11, 4+5->12, 12+6->13, 11+13->14
    // So 3 blocks of 14:
    try std.testing.expectEqual(@as(usize, 3), syms_pq.items.len);
    try std.testing.expectEqual(@as(u32, 14), syms_pq.items[0]);
    try std.testing.expectEqual(@as(u32, 14), syms_pq.items[1]);
    try std.testing.expectEqual(@as(u32, 14), syms_pq.items[2]);
}

test "BPE priority queue breaks equal-rank ties strictly left-to-right" {
    const gpa = std.testing.allocator;

    var tok: Tokenizer = undefined;
    tok.merges = .empty;
    defer tok.merges.deinit(gpa);

    // B=2, A=1, C=3: (A,A)->AA(10) rank 0, (B,AA)->BAA(11) rank 1, (AA,C)->AAC(12) rank 2.
    // Canonical left-to-right on [B, A, A, A, C] merges leftmost (A,A) first -> [BAA, A, C].
    try tok.merges.put(gpa, Tokenizer.pairKey(1, 1), .{ .rank = 0, .id = 10 });
    try tok.merges.put(gpa, Tokenizer.pairKey(2, 10), .{ .rank = 1, .id = 11 });
    try tok.merges.put(gpa, Tokenizer.pairKey(10, 3), .{ .rank = 2, .id = 12 });

    var syms: std.ArrayList(u32) = .empty;
    defer syms.deinit(gpa);
    try syms.appendSlice(gpa, &.{ 2, 1, 1, 1, 3 });
    for (0..15) |_| try syms.append(gpa, 99); // > 16 tokens triggers min-heap

    try tok.bpeMerge(gpa, &syms);

    try std.testing.expectEqual(@as(usize, 18), syms.items.len);
    try std.testing.expectEqual(@as(u32, 11), syms.items[0]); // BAA
    try std.testing.expectEqual(@as(u32, 1), syms.items[1]); // A
    try std.testing.expectEqual(@as(u32, 3), syms.items[2]); // C
}

test "encodeSpm O(N log N) priority queue matches O(N^2) reference and tie-breaking" {
    const gpa = std.testing.allocator;

    const pieces = [_][]const u8{ "a", "b", "c", "x", "aa", "ba", "ac", "ab", "aaa", "baa", "aaab", "aba", "xx" };
    var scores = [_]f32{ 0.0, 0.0, 0.0, 0.0, 10.0, 8.0, 7.0, 5.0, 10.0, 9.0, 12.0, 6.0, -std.math.inf(f32) };

    var map: std.StringHashMapUnmanaged(u32) = .empty;
    defer map.deinit(gpa);
    for (pieces, 0..) |p, idx| try map.put(gpa, p, @intCast(idx));

    var tok: Tokenizer = .{
        .kind = .spm,
        .vocab = &pieces,
        .types = &.{},
        .scores = &scores,
        .map = map,
        .piece_off = &.{},
        .piece_buf = &.{},
        .specials = &.{},
        .eog = &.{},
        .add_space_prefix = false,
    };
    tok.byte_tok['a'] = 0;
    tok.byte_tok['b'] = 1;
    tok.byte_tok['c'] = 2;
    tok.byte_tok['x'] = 3;

    const input = "baaabaaaabaaaacbaaaabaaxxx"; // > 16 UTF-8 symbols, overlapping equal-score merges + -inf pair
    var got: std.ArrayList(u32) = .empty;
    defer got.deinit(gpa);
    try tok.encodeSpm(gpa, input, true, &got);

    // Inline O(N^2) reference implementation
    const RefSym = struct { a: usize, b: usize };
    var ref_syms: std.ArrayList(RefSym) = .empty;
    defer ref_syms.deinit(gpa);
    for (0..input.len) |i| try ref_syms.append(gpa, .{ .a = i, .b = i + 1 });
    while (ref_syms.items.len > 1) {
        var best_score: f32 = -std.math.inf(f32);
        var best_at: ?usize = null;
        for (0..ref_syms.items.len - 1) |q| {
            if (tok.map.get(input[ref_syms.items[q].a..ref_syms.items[q + 1].b])) |id| {
                if (tok.scores[id] > best_score) {
                    best_score = tok.scores[id];
                    best_at = q;
                }
            }
        }
        const q = best_at orelse break;
        ref_syms.items[q].b = ref_syms.items[q + 1].b;
        _ = ref_syms.orderedRemove(q + 1);
    }
    var expected: std.ArrayList(u32) = .empty;
    defer expected.deinit(gpa);
    for (ref_syms.items) |sym| {
        if (tok.map.get(input[sym.a..sym.b])) |id| {
            try expected.append(gpa, id);
        } else for (input[sym.a..sym.b]) |c| {
            if (tok.byte_tok[c]) |t| try expected.append(gpa, t);
        }
    }

    try std.testing.expectEqualSlices(u32, expected.items, got.items);
}

test "Tokenizer guards out-of-range piece, invalid UTF-8 step, and SPM leading special token" {
    const gpa = std.testing.allocator;

    const pieces = [_][]const u8{ "<s>", "\u{2581}Hello", "\u{2581}", "Hello", "x" };
    const types = [_]TokType{ .control, .normal, .normal, .normal, .byte };
    var scores = [_]f32{ 0.0, 2.0, 0.0, 0.5, 0.0 };
    var map: std.StringHashMapUnmanaged(u32) = .empty;
    defer map.deinit(gpa);
    for (pieces, 0..) |p, idx| try map.put(gpa, p, @intCast(idx));

    var tok: Tokenizer = .{
        .kind = .spm,
        .vocab = &pieces,
        .types = @constCast(&types),
        .scores = &scores,
        .map = map,
        .piece_off = &.{},
        .piece_buf = &.{},
        .specials = &.{},
        .eog = &.{},
        .add_space_prefix = true,
    };
    tok.byte_tok['H'] = 3;
    tok.byte_tok['e'] = 3;
    tok.byte_tok['l'] = 3;
    tok.byte_tok['o'] = 3;
    // Wait: test single-char merge "\u{2581}" (id 2) + "a" -> "\u{2581}a" (id 1) directly
    try tok.buildPieces(gpa);
    defer gpa.free(tok.piece_off);
    defer gpa.free(tok.piece_buf);
    try tok.buildSpecials(gpa);
    defer gpa.free(tok.specials);

    // Padded vocab ID beyond vocab.len returns "" cleanly
    try std.testing.expectEqualStrings("", tok.piece(999999));

    // Leading special token suppresses add_space_prefix for following text
    var map2: std.StringHashMapUnmanaged(u32) = .empty;
    defer map2.deinit(gpa);
    const spm_p = [_][]const u8{ "<s>", "\u{2581}a", "\u{2581}", "a", "<|special|>", "<|s" };
    const spm_t = [_]TokType{ .control, .normal, .normal, .normal, .control, .normal };
    var spm_s = [_]f32{ 0.0, 5.0, 0.0, 0.0, 0.0, 0.0 };
    for (spm_p, 0..) |p, idx| try map2.put(gpa, p, @intCast(idx));
    var spm_tok: Tokenizer = .{
        .kind = .spm,
        .vocab = &spm_p,
        .types = @constCast(&spm_t),
        .scores = &spm_s,
        .map = map2,
        .piece_off = &.{},
        .piece_buf = &.{},
        .specials = &.{},
        .eog = &.{},
        .bos = 5,
        .add_bos = true,
        .add_space_prefix = true,
    };
    try spm_tok.buildSpecials(gpa);
    defer gpa.free(spm_tok.specials);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    try spm_tok.encode(gpa, "<s>a", false, true, &ids);
    try std.testing.expectEqualSlices(u32, &.{ 0, 3 }, ids.items);

    // Non-normal tokens are excluded from normalTokenId
    try std.testing.expectEqual(@as(?u32, null), spm_tok.normalTokenId("<s>"));
    try std.testing.expectEqual(@as(?u32, 3), spm_tok.normalTokenId("a"));

    // appendBosIfNeeded emits BOS when text starts with BOS literal that does not match special BOS
    ids.clearRetainingCapacity();
    try spm_tok.appendBosIfNeeded(gpa, "<|special|>", true, &ids);
    try std.testing.expectEqualSlices(u32, &.{5}, ids.items);

    // appendBosIfNeeded skips BOS only when matchSpecial matches the exact BOS token under parse_special
    spm_tok.bos = 0;
    ids.clearRetainingCapacity();
    try spm_tok.appendBosIfNeeded(gpa, "<s>hi", false, &ids);
    try std.testing.expectEqualSlices(u32, &.{0}, ids.items);
    ids.clearRetainingCapacity();
    try spm_tok.appendBosIfNeeded(gpa, "<s>hi", true, &ids);
    try std.testing.expectEqual(@as(usize, 0), ids.items.len);

    // Invalid UTF-8 byte followed by valid ASCII does not swallow the ASCII byte
    var cps: std.ArrayList(Cp) = .empty;
    defer cps.deinit(gpa);
    try decodeCps(gpa, "\xC3a", &cps);
    try std.testing.expectEqual(@as(usize, 2), cps.items.len);
    try std.testing.expectEqual(@as(u21, 0xFFFD), cps.items[0].cp);
    try std.testing.expectEqual(@as(u21, 'a'), cps.items[1].cp);
}
