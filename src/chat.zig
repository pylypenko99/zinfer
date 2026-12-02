//! Chat prompt templates shared by the CLI and the server, picked from the
//! special tokens of the vocabulary.
const std = @import("std");
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const Allocator = std.mem.Allocator;

pub const Template = enum {
    llama3,
    chatml,
    /// ChatML preceded by <|startoftext|> (Liquid LFM).
    lfm,
    /// <start_of_turn>role ... <end_of_turn>: assistant turns are "model" and
    /// a system message becomes a prefix of the next turn.
    gemma,
    /// <|turn>role ... <turn|>: Gemma 4 format.
    gemma4,
    /// [INST] ... [/INST] ... </s> (Mistral Instruct).
    mistral,
    /// <|role|>\n...<|end|>\n (Phi-3 / Phi-4).
    phi3,
    /// <｜User｜>...<｜Assistant｜>...<｜end▁of▁sentence｜> (DeepSeek V2/R1).
    deepseek,
    plain,

    pub fn detect(tok: *const Tokenizer) Template {
        if (tok.tokenId("<|turn>") != null and tok.tokenId("<turn|>") != null) return .gemma4;
        if (tok.tokenId("<|start_header_id|>") != null and tok.tokenId("<|eot_id|>") != null) return .llama3;
        if (tok.tokenId("<|im_start|>") != null and tok.tokenId("<|im_end|>") != null)
            return if (tok.tokenId("<|startoftext|>") != null) .lfm else .chatml;
        if (tok.tokenId("<start_of_turn>") != null and tok.tokenId("<end_of_turn>") != null) return .gemma;
        if (tok.tokenId("<|user|>") != null and tok.tokenId("<|assistant|>") != null and tok.tokenId("<|end|>") != null) return .phi3;
        if (tok.tokenId("<｜User｜>") != null and tok.tokenId("<｜Assistant｜>") != null) return .deepseek;
        if (tok.tokenId("[INST]") != null and tok.tokenId("[/INST]") != null) return .mistral;
        return .plain;
    }

    /// Text the template puts after a turn's end-of-turn token, which the
    /// generated end-of-turn token is fed back without.
    pub fn turnSeparator(tpl: Template) []const u8 {
        return switch (tpl) {
            .chatml, .lfm, .gemma, .gemma4, .phi3 => "\n",
            .llama3, .mistral, .deepseek, .plain => "",
        };
    }
};

/// Whether the generation prompt opens a think block: the vocabulary has a
/// thinking token (`<think>` or Gemma 4 `<|channel>`) and the chat template
/// has an `enable_thinking` switch (or no template is present).
pub fn hasThinkSwitch(tok: *const Tokenizer, template: ?[]const u8) bool {
    if (tok.tokenId("<think>") == null and tok.tokenId("<|channel>") == null) return false;
    const t = template orelse return true;
    return std.mem.indexOf(u8, t, "enable_thinking") != null;
}

/// Renders a conversation into `buf` turn by turn.
pub const Writer = struct {
    gpa: Allocator,
    buf: *std.ArrayList(u8),
    tpl: Template,
    /// System message held until the next turn opens (Gemma, Mistral, DeepSeek).
    system: std.ArrayList(u8) = .empty,

    pub fn deinit(w: *Writer) void {
        w.system.deinit(w.gpa);
    }

    /// Text that opens a conversation, before its first turn.
    pub fn begin(w: *Writer) !void {
        if (w.tpl == .lfm) try w.buf.appendSlice(w.gpa, "<|startoftext|>");
    }

    pub fn turn(w: *Writer, role: []const u8, msg: []const u8) !void {
        switch (w.tpl) {
            .llama3 => try w.buf.print(w.gpa, "<|start_header_id|>{s}<|end_header_id|>\n\n{s}<|eot_id|>", .{ role, msg }),
            .chatml, .lfm => try w.buf.print(w.gpa, "<|im_start|>{s}\n{s}<|im_end|>\n", .{ role, msg }),
            .phi3 => try w.buf.print(w.gpa, "<|{s}|>\n{s}<|end|>\n", .{ role, msg }),
            .gemma, .gemma4 => {
                if (std.mem.eql(u8, role, "system")) {
                    try w.system.print(w.gpa, "{s}\n\n", .{msg});
                    return;
                }
                const r = if (std.mem.eql(u8, role, "assistant")) "model" else role;
                const open_tag = if (w.tpl == .gemma4) "<|turn>" else "<start_of_turn>";
                const close_tag = if (w.tpl == .gemma4) "<turn|>" else "<end_of_turn>";
                try w.buf.print(w.gpa, "{s}{s}\n{s}{s}{s}\n", .{ open_tag, r, w.system.items, std.mem.trim(u8, msg, &std.ascii.whitespace), close_tag });
                w.system.clearRetainingCapacity();
            },
            .mistral => {
                if (std.mem.eql(u8, role, "system")) {
                    try w.system.print(w.gpa, "{s}\n\n", .{msg});
                    return;
                }
                if (std.mem.eql(u8, role, "assistant")) {
                    try w.buf.print(w.gpa, "{s}</s>", .{msg});
                } else {
                    try w.buf.print(w.gpa, "[INST] {s}{s} [/INST]", .{ w.system.items, msg });
                    w.system.clearRetainingCapacity();
                }
            },
            .deepseek => {
                if (std.mem.eql(u8, role, "system")) {
                    try w.system.print(w.gpa, "{s}\n\n", .{msg});
                    return;
                }
                if (std.mem.eql(u8, role, "assistant")) {
                    try w.buf.print(w.gpa, "<｜Assistant｜>{s}<｜end▁of▁sentence｜>", .{msg});
                } else {
                    try w.buf.print(w.gpa, "<｜User｜>{s}{s}", .{ w.system.items, msg });
                    w.system.clearRetainingCapacity();
                }
            },
            .plain => try w.buf.print(w.gpa, "{s}: {s}\n", .{ role, msg }),
        }
    }

    /// Opens the assistant turn to generate. With a think token, `no_think`
    /// starts it with an empty think block (each template's enable_thinking).
    pub fn assistantHeader(w: *Writer, has_think: bool, no_think: bool) !void {
        if (w.system.items.len > 0) {
            const trimmed_sys = std.mem.trim(u8, w.system.items, &std.ascii.whitespace);
            switch (w.tpl) {
                .gemma, .gemma4 => {
                    const open_tag = if (w.tpl == .gemma4) "<|turn>" else "<start_of_turn>";
                    const close_tag = if (w.tpl == .gemma4) "<turn|>" else "<end_of_turn>";
                    try w.buf.print(w.gpa, "{s}user\n{s}{s}\n", .{ open_tag, trimmed_sys, close_tag });
                },
                .mistral => try w.buf.print(w.gpa, "[INST] {s} [/INST]", .{trimmed_sys}),
                .deepseek => try w.buf.print(w.gpa, "<｜User｜>{s}", .{trimmed_sys}),
                else => {},
            }
            w.system.clearRetainingCapacity();
        }
        try w.buf.appendSlice(w.gpa, switch (w.tpl) {
            .llama3 => "<|start_header_id|>assistant<|end_header_id|>\n\n",
            .chatml, .lfm => "<|im_start|>assistant\n",
            .gemma => "<start_of_turn>model\n",
            .gemma4 => "<|turn>model\n",
            .phi3 => "<|assistant|>\n",
            .deepseek => "<｜Assistant｜>",
            .mistral => "",
            .plain => "assistant:",
        });
        if (!has_think) return;
        switch (w.tpl) {
            .chatml => if (no_think) try w.buf.appendSlice(w.gpa, "<think>\n\n</think>\n\n"),
            .lfm => try w.buf.appendSlice(w.gpa, if (no_think) "<think></think>" else "<think>"),
            .deepseek => if (no_think) try w.buf.appendSlice(w.gpa, "<think>\n</think>\n"),
            .gemma4 => if (no_think) try w.buf.appendSlice(w.gpa, "<|channel>thought\n<channel|>"),
            else => {},
        }
    }
};

test "chat.Writer preserves consecutive and trailing system messages on Gemma/Gemma4" {
    const gpa = std.testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);

    var w: Writer = .{ .gpa = gpa, .buf = &buf, .tpl = .gemma4 };
    defer w.deinit();
    try w.turn("system", "Rule 1.");
    try w.turn("system", "Rule 2.");
    try w.turn("user", "Hi");
    try std.testing.expectEqualStrings("<|turn>user\nRule 1.\n\nRule 2.\n\nHi<turn|>\n", buf.items);

    buf.clearRetainingCapacity();
    try w.turn("system", "Trailing system");
    try w.assistantHeader(true, true);
    try std.testing.expectEqualStrings("<|turn>user\nTrailing system<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", buf.items);
}

test "chat.Writer renders phi3, mistral, and deepseek formats and detect works" {
    const gpa = std.testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);

    // Phi-3
    {
        var w: Writer = .{ .gpa = gpa, .buf = &buf, .tpl = .phi3 };
        defer w.deinit();
        try w.turn("system", "Sys");
        try w.turn("user", "Hi");
        try w.assistantHeader(false, false);
        try std.testing.expectEqualStrings("<|system|>\nSys<|end|>\n<|user|>\nHi<|end|>\n<|assistant|>\n", buf.items);
    }

    // Mistral
    {
        buf.clearRetainingCapacity();
        var w: Writer = .{ .gpa = gpa, .buf = &buf, .tpl = .mistral };
        defer w.deinit();
        try w.turn("system", "Sys");
        try w.turn("user", "Hi");
        try w.turn("assistant", "Yo");
        try w.turn("user", "Next");
        try w.assistantHeader(false, false);
        try std.testing.expectEqualStrings("[INST] Sys\n\nHi [/INST]Yo</s>[INST] Next [/INST]", buf.items);
    }

    // DeepSeek + no_think
    {
        buf.clearRetainingCapacity();
        var w: Writer = .{ .gpa = gpa, .buf = &buf, .tpl = .deepseek };
        defer w.deinit();
        try w.turn("system", "Sys");
        try w.turn("user", "Hi");
        try w.assistantHeader(true, true);
        try std.testing.expectEqualStrings("<｜User｜>Sys\n\nHi<｜Assistant｜><think>\n</think>\n", buf.items);
    }

    // Detect phi3, deepseek, mistral, and Gemma 4 hasThinkSwitch
    const makeTok = struct {
        fn build(alloc: Allocator, voc: []const []const u8) !Tokenizer {
            var mp: std.StringHashMapUnmanaged(u32) = .empty;
            errdefer mp.deinit(alloc);
            for (voc, 0..) |s, idx| try mp.put(alloc, s, @intCast(idx));
            return .{ .kind = .bpe, .vocab = voc, .types = &.{}, .map = mp, .piece_off = &.{}, .piece_buf = &.{}, .specials = &.{}, .eog = &.{} };
        }
    }.build;

    var phi_vocab = [_][]const u8{ "<|user|>", "<|assistant|>", "<|end|>" };
    var phi_tok = try makeTok(gpa, &phi_vocab);
    defer phi_tok.map.deinit(gpa);
    try std.testing.expectEqual(Template.phi3, Template.detect(&phi_tok));

    var ds_vocab = [_][]const u8{ "<｜User｜>", "<｜Assistant｜>" };
    var ds_tok = try makeTok(gpa, &ds_vocab);
    defer ds_tok.map.deinit(gpa);
    try std.testing.expectEqual(Template.deepseek, Template.detect(&ds_tok));

    var mis_vocab = [_][]const u8{ "[INST]", "[/INST]" };
    var mis_tok = try makeTok(gpa, &mis_vocab);
    defer mis_tok.map.deinit(gpa);
    try std.testing.expectEqual(Template.mistral, Template.detect(&mis_tok));

    var g4_vocab = [_][]const u8{ "<|turn>", "<turn|>", "<|channel>" };
    var g4_tok = try makeTok(gpa, &g4_vocab);
    defer g4_tok.map.deinit(gpa);
    try std.testing.expect(hasThinkSwitch(&g4_tok, "{%- set enable_thinking = true -%}"));
    try std.testing.expect(!hasThinkSwitch(&g4_tok, "no switch here"));
}
