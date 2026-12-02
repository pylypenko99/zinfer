//! Zero-allocation JSON Schema and Grammar-Constrained Logit Masking for zinfer.
//! Enforces RFC 8259-compliant JSON syntax (objects, arrays, strings, numbers, booleans, null)
//! directly during token sampling by setting logits of invalid tokens to -infinity.

const std = @import("std");
const Tokenizer = @import("tokenizer.zig").Tokenizer;

pub const ContainerType = enum {
    object,
    array,
};

pub const State = enum {
    start, // Waiting for '{' (or '[' if root is array)
    obj_expect_key_or_close, // Expecting '"' key or '}' (only right after '{')
    obj_expect_key_only, // Expecting '"' key (after comma; trailing comma '}' is forbidden)
    inside_key, // Inside key string until unescaped '"'
    obj_expect_colon, // Expecting ':'
    expect_value, // Expecting any value: '"', '{', '[', number, true, false, null
    arr_expect_val_or_close, // Expecting value or ']' (only right after '[')
    inside_str_value, // Inside string value until unescaped '"'
    inside_num, // Inside number
    inside_literal, // Inside true, false, null
    expect_comma_or_close, // Expecting ',' or '}' / ']'
    finished, // Root container closed, only whitespace / EOS allowed
};

pub const EscapeState = enum {
    none,
    escaped, // Just read '\'
    hex1, // After '\u'
    hex2, // After '\uX'
    hex3, // After '\uXX'
    hex4, // After '\uXXX'
};

pub const NumState = enum {
    minus, // Just read '-'
    zero, // Read '0' (can be followed by '.' or 'e'/'E', or end)
    int_digits, // Read '1'..'9' (can be followed by more digits, '.', 'e'/'E', or end)
    dot, // Just read '.' (MUST be followed by at least one digit)
    frac_digits, // Read digit after '.' (can be followed by more digits, 'e'/'E', or end)
    exp, // Just read 'e' or 'E' (can be followed by '+', '-', or digit)
    exp_sign, // Just read '+' or '-' after 'e'/'E' (MUST be followed by at least one digit)
    exp_digits, // Read digit in exponent (can be followed by more digits, or end)

    pub fn canTerminate(self: NumState) bool {
        return switch (self) {
            .zero, .int_digits, .frac_digits, .exp_digits => true,
            .minus, .dot, .exp, .exp_sign => false,
        };
    }
};

inline fn isHex(b: u8) bool {
    return (b >= '0' and b <= '9') or (b >= 'a' and b <= 'f') or (b >= 'A' and b <= 'F');
}

inline fn hexVal(b: u8) u16 {
    if (b >= '0' and b <= '9') return b - '0';
    if (b >= 'a' and b <= 'f') return b - 'a' + 10;
    return b - 'A' + 10;
}

pub const JsonValidator = struct {
    state: State = .start,
    depth: usize = 0,
    stack: [64]ContainerType = undefined,
    escape_state: EscapeState = .none,
    num_state: NumState = .zero,
    lit_expected: [8]u8 = undefined,
    lit_len: u8 = 0,
    lit_idx: u8 = 0,
    utf8_rem: u8 = 0,
    utf8_min: u8 = 0x80,
    utf8_max: u8 = 0xBF,
    pending_high_surrogate: bool = false,
    hex_acc: u16 = 0,
    is_object_only: bool = true, // If true, root must be an object '{'

    pub fn initObjectOnly() JsonValidator {
        return .{ .is_object_only = true };
    }

    pub fn initAny() JsonValidator {
        return .{ .is_object_only = false };
    }

    pub fn isFinished(self: *const JsonValidator) bool {
        if (self.depth != 0) return false;
        return self.state == .finished or (self.state == .inside_num and self.num_state.canTerminate());
    }

    fn resetStringState(self: *JsonValidator) void {
        self.escape_state = .none;
        self.utf8_rem = 0;
        self.utf8_min = 0x80;
        self.utf8_max = 0xBF;
        self.hex_acc = 0;
        self.pending_high_surrogate = false;
    }

    fn stepString(self: *JsonValidator, b: u8, next_state: State) bool {
        if (self.utf8_rem > 0) {
            if (b < self.utf8_min or b > self.utf8_max) return false;
            self.utf8_rem -= 1;
            self.utf8_min = 0x80;
            self.utf8_max = 0xBF;
            return true;
        }
        switch (self.escape_state) {
            .none => {
                if (self.pending_high_surrogate) {
                    if (b == '\\') {
                        self.escape_state = .escaped;
                        return true;
                    }
                    return false;
                }
                if (b == '\\') {
                    self.escape_state = .escaped;
                    return true;
                }
                if (b == '"') {
                    self.state = next_state;
                    return true;
                }
                // Control characters (< 0x20) in JSON strings are forbidden unless escaped
                if (b < 0x20) return false;
                if (b < 0x80) return true;
                switch (b) {
                    0xC2...0xDF => {
                        self.utf8_rem = 1;
                        self.utf8_min = 0x80;
                        self.utf8_max = 0xBF;
                        return true;
                    },
                    0xE0 => {
                        self.utf8_rem = 2;
                        self.utf8_min = 0xA0;
                        self.utf8_max = 0xBF;
                        return true;
                    },
                    0xE1...0xEC, 0xEE...0xEF => {
                        self.utf8_rem = 2;
                        self.utf8_min = 0x80;
                        self.utf8_max = 0xBF;
                        return true;
                    },
                    0xED => {
                        self.utf8_rem = 2;
                        self.utf8_min = 0x80;
                        self.utf8_max = 0x9F;
                        return true;
                    },
                    0xF0 => {
                        self.utf8_rem = 3;
                        self.utf8_min = 0x90;
                        self.utf8_max = 0xBF;
                        return true;
                    },
                    0xF1...0xF3 => {
                        self.utf8_rem = 3;
                        self.utf8_min = 0x80;
                        self.utf8_max = 0xBF;
                        return true;
                    },
                    0xF4 => {
                        self.utf8_rem = 3;
                        self.utf8_min = 0x80;
                        self.utf8_max = 0x8F;
                        return true;
                    },
                    else => return false,
                }
            },
            .escaped => {
                if (self.pending_high_surrogate) {
                    if (b == 'u') {
                        self.hex_acc = 0;
                        self.escape_state = .hex1;
                        return true;
                    }
                    return false;
                }
                // RFC 8259: valid escapes are ", \, /, b, f, n, r, t, u
                if (b == '"' or b == '\\' or b == '/' or b == 'b' or b == 'f' or b == 'n' or b == 'r' or b == 't') {
                    self.escape_state = .none;
                    return true;
                }
                if (b == 'u') {
                    self.hex_acc = 0;
                    self.escape_state = .hex1;
                    return true;
                }
                return false;
            },
            .hex1 => {
                if (!isHex(b)) return false;
                self.hex_acc = hexVal(b);
                self.escape_state = .hex2;
                return true;
            },
            .hex2 => {
                if (!isHex(b)) return false;
                self.hex_acc = (self.hex_acc << 4) | hexVal(b);
                self.escape_state = .hex3;
                return true;
            },
            .hex3 => {
                if (!isHex(b)) return false;
                self.hex_acc = (self.hex_acc << 4) | hexVal(b);
                self.escape_state = .hex4;
                return true;
            },
            .hex4 => {
                if (!isHex(b)) return false;
                const cp: u16 = (self.hex_acc << 4) | hexVal(b);
                if (self.pending_high_surrogate) {
                    if (cp < 0xDC00 or cp > 0xDFFF) return false;
                    self.pending_high_surrogate = false;
                } else {
                    if (cp >= 0xDC00 and cp <= 0xDFFF) return false;
                    if (cp >= 0xD800 and cp <= 0xDBFF) self.pending_high_surrogate = true;
                }
                self.escape_state = .none;
                return true;
            },
        }
    }

    fn stepValueStart(self: *JsonValidator, b: u8) bool {
        if (b == '"') {
            self.resetStringState();
            self.state = .inside_str_value;
            return true;
        }
        if (b == '{') {
            if (self.depth >= self.stack.len) return false;
            self.stack[self.depth] = .object;
            self.depth += 1;
            self.state = .obj_expect_key_or_close;
            return true;
        }
        if (b == '[') {
            if (self.depth >= self.stack.len) return false;
            self.stack[self.depth] = .array;
            self.depth += 1;
            self.state = .arr_expect_val_or_close;
            return true;
        }
        if (b == '-') {
            self.state = .inside_num;
            self.num_state = .minus;
            return true;
        }
        if (b == '0') {
            self.state = .inside_num;
            self.num_state = .zero;
            return true;
        }
        if (b >= '1' and b <= '9') {
            self.state = .inside_num;
            self.num_state = .int_digits;
            return true;
        }
        if (b == 't') {
            @memcpy(self.lit_expected[0..4], "true");
            self.lit_len = 4;
            self.lit_idx = 1;
            self.state = .inside_literal;
            return true;
        }
        if (b == 'f') {
            @memcpy(self.lit_expected[0..5], "false");
            self.lit_len = 5;
            self.lit_idx = 1;
            self.state = .inside_literal;
            return true;
        }
        if (b == 'n') {
            @memcpy(self.lit_expected[0..4], "null");
            self.lit_len = 4;
            self.lit_idx = 1;
            self.state = .inside_literal;
            return true;
        }
        return false;
    }

    /// Feeds a single byte into the state machine.
    /// Returns false if the byte violates the grammar.
    pub fn stepByte(self: *JsonValidator, b: u8) bool {
        switch (self.state) {
            .start => {
                if (b == ' ' or b == '\t' or b == '\n' or b == '\r') return true;
                if (self.is_object_only) {
                    if (b == '{') {
                        if (self.depth >= self.stack.len) return false;
                        self.stack[self.depth] = .object;
                        self.depth += 1;
                        self.state = .obj_expect_key_or_close;
                        return true;
                    }
                    return false;
                }
                return self.stepValueStart(b);
            },

            .obj_expect_key_or_close => {
                if (b == ' ' or b == '\t' or b == '\n' or b == '\r') return true;
                if (b == '}') {
                    if (self.depth == 0) return false;
                    self.depth -= 1;
                    self.state = if (self.depth == 0) .finished else .expect_comma_or_close;
                    return true;
                }
                if (b == '"') {
                    self.resetStringState();
                    self.state = .inside_key;
                    return true;
                }
                return false;
            },

            .obj_expect_key_only => {
                if (b == ' ' or b == '\t' or b == '\n' or b == '\r') return true;
                // Trailing comma before '}' is forbidden by RFC 8259
                if (b == '"') {
                    self.resetStringState();
                    self.state = .inside_key;
                    return true;
                }
                return false;
            },

            .inside_key => {
                return self.stepString(b, .obj_expect_colon);
            },

            .obj_expect_colon => {
                if (b == ' ' or b == '\t' or b == '\n' or b == '\r') return true;
                if (b == ':') {
                    self.state = .expect_value;
                    return true;
                }
                return false;
            },

            .arr_expect_val_or_close => {
                if (b == ' ' or b == '\t' or b == '\n' or b == '\r') return true;
                if (b == ']') {
                    // Empty array []
                    if (self.depth == 0) return false;
                    self.depth -= 1;
                    self.state = if (self.depth == 0) .finished else .expect_comma_or_close;
                    return true;
                }
                return self.stepValueStart(b);
            },

            .expect_value => {
                if (b == ' ' or b == '\t' or b == '\n' or b == '\r') return true;
                return self.stepValueStart(b);
            },

            .inside_str_value => {
                return self.stepString(b, if (self.depth == 0) .finished else .expect_comma_or_close);
            },

            .inside_num => {
                switch (self.num_state) {
                    .minus => {
                        if (b == '0') {
                            self.num_state = .zero;
                            return true;
                        }
                        if (b >= '1' and b <= '9') {
                            self.num_state = .int_digits;
                            return true;
                        }
                        return false;
                    },
                    .zero => {
                        if (b == '.') {
                            self.num_state = .dot;
                            return true;
                        }
                        if (b == 'e' or b == 'E') {
                            self.num_state = .exp;
                            return true;
                        }
                        // Zero terminated by whitespace or delimiter
                        return self.stepNumDelimiter(b);
                    },
                    .int_digits => {
                        if (b >= '0' and b <= '9') return true;
                        if (b == '.') {
                            self.num_state = .dot;
                            return true;
                        }
                        if (b == 'e' or b == 'E') {
                            self.num_state = .exp;
                            return true;
                        }
                        return self.stepNumDelimiter(b);
                    },
                    .dot => {
                        if (b >= '0' and b <= '9') {
                            self.num_state = .frac_digits;
                            return true;
                        }
                        return false;
                    },
                    .frac_digits => {
                        if (b >= '0' and b <= '9') return true;
                        if (b == 'e' or b == 'E') {
                            self.num_state = .exp;
                            return true;
                        }
                        return self.stepNumDelimiter(b);
                    },
                    .exp => {
                        if (b == '+' or b == '-') {
                            self.num_state = .exp_sign;
                            return true;
                        }
                        if (b >= '0' and b <= '9') {
                            self.num_state = .exp_digits;
                            return true;
                        }
                        return false;
                    },
                    .exp_sign => {
                        if (b >= '0' and b <= '9') {
                            self.num_state = .exp_digits;
                            return true;
                        }
                        return false;
                    },
                    .exp_digits => {
                        if (b >= '0' and b <= '9') return true;
                        return self.stepNumDelimiter(b);
                    },
                }
            },

            .inside_literal => {
                if (self.lit_idx < self.lit_len and b == self.lit_expected[self.lit_idx]) {
                    self.lit_idx += 1;
                    if (self.lit_idx == self.lit_len) {
                        self.state = if (self.depth == 0) .finished else .expect_comma_or_close;
                    }
                    return true;
                }
                return false;
            },

            .expect_comma_or_close => {
                if (b == ' ' or b == '\t' or b == '\n' or b == '\r') return true;
                if (b == ',') {
                    return self.transitionComma();
                }
                if (b == '}' or b == ']') {
                    return self.transitionClose(b);
                }
                return false;
            },

            .finished => {
                // Only trailing whitespace allowed after finished JSON
                return (b == ' ' or b == '\t' or b == '\n' or b == '\r');
            },
        }
    }

    fn stepNumDelimiter(self: *JsonValidator, b: u8) bool {
        if (!self.num_state.canTerminate()) return false;
        if (b == ' ' or b == '\t' or b == '\n' or b == '\r') {
            self.state = if (self.depth == 0) .finished else .expect_comma_or_close;
            return true;
        }
        if (b == ',') {
            return self.transitionComma();
        }
        if (b == '}' or b == ']') {
            return self.transitionClose(b);
        }
        return false;
    }

    fn transitionComma(self: *JsonValidator) bool {
        if (self.depth == 0) return false;
        const cur = self.stack[self.depth - 1];
        if (cur == .object) {
            self.state = .obj_expect_key_only; // Trailing comma forbidden
            return true;
        } else {
            self.state = .expect_value;
            return true;
        }
    }

    fn transitionClose(self: *JsonValidator, b: u8) bool {
        if (self.depth == 0) return false;
        const cur = self.stack[self.depth - 1];
        if (b == '}' and cur == .object) {
            self.depth -= 1;
            self.state = if (self.depth == 0) .finished else .expect_comma_or_close;
            return true;
        }
        if (b == ']' and cur == .array) {
            self.depth -= 1;
            self.state = if (self.depth == 0) .finished else .expect_comma_or_close;
            return true;
        }
        return false;
    }

    /// Tests if candidate token piece can be consumed by the validator.
    /// Returns the updated validator if valid, or null if invalid.
    pub fn tryConsume(self: *const JsonValidator, piece: []const u8) ?JsonValidator {
        var copy: JsonValidator = .{
            .state = self.state,
            .depth = self.depth,
            .escape_state = self.escape_state,
            .num_state = self.num_state,
            .lit_len = self.lit_len,
            .lit_idx = self.lit_idx,
            .utf8_rem = self.utf8_rem,
            .utf8_min = self.utf8_min,
            .utf8_max = self.utf8_max,
            .pending_high_surrogate = self.pending_high_surrogate,
            .hex_acc = self.hex_acc,
            .is_object_only = self.is_object_only,
        };
        if (self.depth > 0) @memcpy(copy.stack[0..self.depth], self.stack[0..self.depth]);
        if (self.state == .inside_literal and self.lit_len > 0) {
            @memcpy(copy.lit_expected[0..self.lit_len], self.lit_expected[0..self.lit_len]);
        }
        for (piece) |b| {
            if (!copy.stepByte(b)) return null;
        }
        return copy;
    }

    /// Consumes piece in place. Returns true if valid.
    pub fn consume(self: *JsonValidator, piece: []const u8) bool {
        if (self.tryConsume(piece)) |next| {
            self.* = next;
            return true;
        }
        return false;
    }

    /// Returns a 256-byte lookup table where entry `b` is true iff `stepByte(b)`
    /// succeeds from the current validator state.
    pub fn allowedFirstBytes(self: *const JsonValidator) [256]bool {
        var m: [256]bool = @splat(false);
        const ws = " \t\n\r";
        const can_push = self.depth < self.stack.len;
        switch (self.state) {
            .start => {
                for (ws) |b| m[b] = true;
                if (self.is_object_only) {
                    if (can_push) m['{'] = true;
                } else {
                    m['"'] = true;
                    m['-'] = true;
                    for ('0'..'9' + 1) |b| m[b] = true;
                    m['t'] = true;
                    m['f'] = true;
                    m['n'] = true;
                    if (can_push) {
                        m['{'] = true;
                        m['['] = true;
                    }
                }
            },
            .obj_expect_key_or_close => {
                for (ws) |b| m[b] = true;
                if (self.depth > 0) m['}'] = true;
                m['"'] = true;
            },
            .obj_expect_key_only => {
                for (ws) |b| m[b] = true;
                m['"'] = true;
            },
            .inside_key, .inside_str_value => {
                if (self.utf8_rem > 0) {
                    for (self.utf8_min..@as(usize, self.utf8_max) + 1) |b| m[b] = true;
                } else switch (self.escape_state) {
                    .none => {
                        if (self.pending_high_surrogate) {
                            m['\\'] = true;
                        } else {
                            for (0x20..0x80) |b| m[b] = true;
                            for (0xC2..0xF5) |b| m[b] = true;
                        }
                    },
                    .escaped => {
                        if (self.pending_high_surrogate) {
                            m['u'] = true;
                        } else {
                            for ("\"\\/bfnrtu") |b| m[b] = true;
                        }
                    },
                    .hex1, .hex2, .hex3 => {
                        for ('0'..'9' + 1) |b| m[b] = true;
                        for ('a'..'f' + 1) |b| m[b] = true;
                        for ('A'..'F' + 1) |b| m[b] = true;
                    },
                    .hex4 => {
                        for ([_][2]u8{ .{ '0', '9' }, .{ 'a', 'f' }, .{ 'A', 'F' } }) |rng| {
                            for (rng[0]..rng[1] + 1) |bi| {
                                const b: u8 = @intCast(bi);
                                const cp: u16 = (self.hex_acc << 4) | hexVal(b);
                                m[b] = if (self.pending_high_surrogate)
                                    (cp >= 0xDC00 and cp <= 0xDFFF)
                                else
                                    (cp < 0xDC00 or cp > 0xDFFF);
                            }
                        }
                    },
                }
            },
            .obj_expect_colon => {
                for (ws) |b| m[b] = true;
                m[':'] = true;
            },
            .arr_expect_val_or_close, .expect_value => {
                for (ws) |b| m[b] = true;
                if (self.state == .arr_expect_val_or_close and self.depth > 0) m[']'] = true;
                m['"'] = true;
                m['-'] = true;
                for ('0'..'9' + 1) |b| m[b] = true;
                m['t'] = true;
                m['f'] = true;
                m['n'] = true;
                if (can_push) {
                    m['{'] = true;
                    m['['] = true;
                }
            },
            .inside_num => {
                switch (self.num_state) {
                    .minus => for ('0'..'9' + 1) |b| {
                        m[b] = true;
                    },
                    .zero => {
                        m['.'] = true;
                        m['e'] = true;
                        m['E'] = true;
                    },
                    .int_digits => {
                        for ('0'..'9' + 1) |b| m[b] = true;
                        m['.'] = true;
                        m['e'] = true;
                        m['E'] = true;
                    },
                    .dot => for ('0'..'9' + 1) |b| {
                        m[b] = true;
                    },
                    .frac_digits => {
                        for ('0'..'9' + 1) |b| m[b] = true;
                        m['e'] = true;
                        m['E'] = true;
                    },
                    .exp => {
                        m['+'] = true;
                        m['-'] = true;
                        for ('0'..'9' + 1) |b| m[b] = true;
                    },
                    .exp_sign => for ('0'..'9' + 1) |b| {
                        m[b] = true;
                    },
                    .exp_digits => for ('0'..'9' + 1) |b| {
                        m[b] = true;
                    },
                }
                if (self.num_state.canTerminate()) {
                    for (ws) |b| m[b] = true;
                    self.markCommaOrClose(&m);
                }
            },
            .inside_literal => {
                if (self.lit_idx < self.lit_len) m[self.lit_expected[self.lit_idx]] = true;
            },
            .expect_comma_or_close => {
                for (ws) |b| m[b] = true;
                self.markCommaOrClose(&m);
            },
            .finished => {
                for (ws) |b| m[b] = true;
            },
        }
        return m;
    }

    fn markCommaOrClose(self: *const JsonValidator, m: *[256]bool) void {
        if (self.depth == 0) return;
        m[','] = true;
        if (self.stack[self.depth - 1] == .object) {
            m['}'] = true;
        } else {
            m[']'] = true;
        }
    }

    /// Masks invalid token logits with -infinity.
    /// Fast path: when in finished state, only EOS/EOT and whitespace tokens are allowed;
    /// otherwise uses a 256-byte first-byte filter and plain-string fast path.
    pub fn applyMask(self: *const JsonValidator, logits: []f32, tok: *const Tokenizer, eos_id: ?u32) void {
        const neg_inf = -std.math.inf(f32);
        const allow_eos = self.isFinished();
        const is_fin = self.state == .finished and self.depth == 0;
        const first_ok = if (!is_fin) self.allowedFirstBytes() else undefined;
        const in_plain_str = !is_fin and
            (self.state == .inside_key or self.state == .inside_str_value) and
            self.escape_state == .none and
            self.utf8_rem == 0 and
            !self.pending_high_surrogate;

        // Pre-mask EOS/EOG once outside the vocab loop when JSON cannot finish yet.
        if (!allow_eos) {
            if (eos_id) |eid| if (eid < logits.len) {
                logits[eid] = neg_inf;
            };
            for (tok.eog) |eid| {
                if (eid < logits.len) logits[eid] = neg_inf;
            }
        }

        for (logits, 0..) |*l, id_usize| {
            if (l.* == neg_inf) continue;
            if (id_usize >= tok.vocab.len) {
                l.* = neg_inf;
                continue;
            }
            const id: u32 = @intCast(id_usize);
            if (allow_eos and ((eos_id != null and id == eos_id.?) or tok.isEog(id))) continue;
            if (is_fin) {
                const piece = tok.piece(id);
                var all_ws = piece.len > 0;
                for (piece) |b| {
                    if (b != ' ' and b != '\t' and b != '\n' and b != '\r') {
                        all_ws = false;
                        break;
                    }
                }
                if (!all_ws) l.* = neg_inf;
                continue;
            }

            const piece = tok.piece(id);
            if (piece.len == 0 or !first_ok[piece[0]]) {
                l.* = neg_inf;
                continue;
            }
            if (piece.len == 1) {
                if (piece[0] < 0x80 and self.escape_state != .hex4) continue;
            } else if (in_plain_str) {
                var simple = true;
                for (piece) |b| {
                    if (b < 0x20 or b >= 0x80 or b == '"' or b == '\\') {
                        simple = false;
                        break;
                    }
                }
                if (simple) continue;
            }
            if (self.tryConsume(piece) == null) {
                l.* = neg_inf;
            }
        }
    }
};

test "JsonValidator valid and invalid sequences" {
    var jv = JsonValidator.initObjectOnly();
    try std.testing.expect(jv.consume("{\n  \"name\": \"zinfer\",\n  \"fast\": true,\n  \"version\": 2\n}"));
    try std.testing.expect(jv.isFinished());

    // Invalid starting with number for object only
    var jv_bad = JsonValidator.initObjectOnly();
    try std.testing.expect(!jv_bad.consume("123"));

    // Nested object and arrays
    var jv_nested = JsonValidator.initObjectOnly();
    try std.testing.expect(jv_nested.consume("{\"items\": [1, 2, {\"sub\": null}]}"));
    try std.testing.expect(jv_nested.isFinished());

    // Finding 8 checks:
    // 1. Incomplete number {"x":-}
    var jv_minus = JsonValidator.initObjectOnly();
    try std.testing.expect(!jv_minus.consume("{\"x\":-}"));

    // 2. Trailing comma {"x":1,}
    var jv_trail = JsonValidator.initObjectOnly();
    try std.testing.expect(!jv_trail.consume("{\"x\":1,}"));

    // 3. Illegal escape {"x":"\q"}
    var jv_esc = JsonValidator.initObjectOnly();
    try std.testing.expect(!jv_esc.consume("{\"x\":\"\\q\"}"));

    // 4. Valid escapes and unicode
    var jv_valid_esc = JsonValidator.initObjectOnly();
    try std.testing.expect(jv_valid_esc.consume("{\"text\": \"hello\\nworld\\u12af\\\"\"}"));
    try std.testing.expect(jv_valid_esc.isFinished());

    // 5. Reject 3-digit / malformed \uXXXX escapes
    var jv_short_u = JsonValidator.initObjectOnly();
    try std.testing.expect(!jv_short_u.consume("{\"a\":\"\\u123\"}"));
    var jv_bad_u = JsonValidator.initObjectOnly();
    try std.testing.expect(!jv_bad_u.consume("{\"a\":\"\\u123z\"}"));

    // 6. Failed consume() must not mutate validator state
    var jv_atomic = JsonValidator.initObjectOnly();
    try std.testing.expect(jv_atomic.consume("{\"n\":"));
    try std.testing.expect(!jv_atomic.consume("123x"));
    try std.testing.expect(jv_atomic.consume("123}"));
    try std.testing.expect(jv_atomic.isFinished());
}

test "JsonValidator.applyMask masks empty tokens and padded vocab ids safely" {
    var vocab_arr = [_][]const u8{ "", "{", "<|eos|>" };
    var piece_off = [_]u32{ 0, 0, 1, 1 };
    var piece_buf = [_]u8{'{'};
    var eog_arr = [_]u32{2};
    const tok: Tokenizer = .{
        .kind = .bpe,
        .vocab = &vocab_arr,
        .types = &.{},
        .piece_off = &piece_off,
        .piece_buf = &piece_buf,
        .specials = &.{},
        .eog = &eog_arr,
    };

    const jv = JsonValidator.initObjectOnly();
    const neg_inf = -std.math.inf(f32);
    // logits.len (5) > tok.vocab.len (3) simulates padded embedding/lm_head vocab
    var logits = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0 };
    jv.applyMask(&logits, &tok, 2);

    try std.testing.expectEqual(neg_inf, logits[0]); // empty/control token must be masked
    try std.testing.expectEqual(@as(f32, 2.0), logits[1]); // '{' is valid
    try std.testing.expectEqual(neg_inf, logits[2]); // EOG masked before finish
    try std.testing.expectEqual(neg_inf, logits[3]); // padded vocab OOB id masked
    try std.testing.expectEqual(neg_inf, logits[4]); // padded vocab OOB id masked
}

test "JsonValidator.allowedFirstBytes and applyMask match stepByte across all states" {
    const states = std.meta.tags(State);
    const esc_states = std.meta.tags(EscapeState);
    const num_states = std.meta.tags(NumState);

    for ([_]bool{ true, false }) |obj_only| {
        for ([_]ContainerType{ .object, .array }) |top_kind| {
            for ([_]usize{ 0, 1, 64 }) |depth| {
                for (states) |st| {
                    var jv = JsonValidator{
                        .state = st,
                        .depth = depth,
                        .is_object_only = obj_only,
                    };
                    if (depth > 0) {
                        for (0..depth) |d| jv.stack[d] = top_kind;
                    }
                    if (st == .inside_literal) {
                        @memcpy(jv.lit_expected[0..4], "true");
                        jv.lit_len = 4;
                        for (0..5) |idx| {
                            jv.lit_idx = @intCast(idx);
                            const mask = jv.allowedFirstBytes();
                            for (0..256) |bi| {
                                const b: u8 = @intCast(bi);
                                var probe = jv;
                                try std.testing.expectEqual(probe.stepByte(b), mask[bi]);
                            }
                        }
                    } else if (st == .inside_key or st == .inside_str_value) {
                        for (esc_states) |es| {
                            jv.escape_state = es;
                            const mask = jv.allowedFirstBytes();
                            for (0..256) |bi| {
                                const b: u8 = @intCast(bi);
                                var probe = jv;
                                try std.testing.expectEqual(probe.stepByte(b), mask[bi]);
                            }
                        }
                    } else if (st == .inside_num) {
                        for (num_states) |ns| {
                            jv.num_state = ns;
                            const mask = jv.allowedFirstBytes();
                            for (0..256) |bi| {
                                const b: u8 = @intCast(bi);
                                var probe = jv;
                                try std.testing.expectEqual(probe.stepByte(b), mask[bi]);
                            }
                        }
                    } else {
                        const mask = jv.allowedFirstBytes();
                        for (0..256) |bi| {
                            const b: u8 = @intCast(bi);
                            var probe = jv;
                            try std.testing.expectEqual(probe.stepByte(b), mask[bi]);
                        }
                    }
                }
            }
        }
    }

    // Also verify applyMask matches brute-force tryConsume on diverse multi-byte tokens.
    var pieces = [_][]const u8{
        "",         "a",   "hello world", "abc\"def", "abc\\n",
        "\x01bad",  "{",   "{\n  \"k\":", "}",        "]",
        ", \"x\":", "123", ".5",          "rue",      "   \t\n",
        "<|eos|>",
    };
    var piece_buf: [128]u8 = undefined;
    var piece_off: [pieces.len + 1]u32 = undefined;
    var off: u32 = 0;
    for (pieces, 0..) |p, idx| {
        piece_off[idx] = off;
        @memcpy(piece_buf[off .. off + p.len], p);
        off += @intCast(p.len);
    }
    piece_off[pieces.len] = off;
    var eog_arr = [_]u32{pieces.len - 1};
    const tok: Tokenizer = .{
        .kind = .bpe,
        .vocab = &pieces,
        .types = &.{},
        .piece_off = &piece_off,
        .piece_buf = piece_buf[0..off],
        .specials = &.{},
        .eog = &eog_arr,
    };

    const probes = [_][]const u8{ "", "{", "{\"a", "{\"a\":\"abc", "{\"a\":\"\\", "{\"a\":1", "{\"a\":t", "{\"a\":true", "{\"a\":true}" };
    const neg_inf = -std.math.inf(f32);
    for (probes) |prefix| {
        var jv = JsonValidator.initObjectOnly();
        try std.testing.expect(jv.consume(prefix));

        var got: [pieces.len]f32 = @splat(1.0);
        jv.applyMask(&got, &tok, pieces.len - 1);

        for (0..pieces.len) |i| {
            const id: u32 = @intCast(i);
            const expected_valid = if (jv.isFinished()) blk: {
                if (tok.isEog(id)) break :blk true;
                const p = tok.piece(id);
                var ok = p.len > 0;
                for (p) |b| {
                    if (b != ' ' and b != '\t' and b != '\n' and b != '\r') {
                        ok = false;
                        break;
                    }
                }
                break :blk ok;
            } else blk: {
                if (tok.isEog(id)) break :blk false;
                const p = tok.piece(id);
                if (p.len == 0) break :blk false;
                break :blk jv.tryConsume(p) != null;
            };
            try std.testing.expectEqual(expected_valid, got[i] != neg_inf);
        }
    }
}

test "JsonValidator.initAny supports root primitives, root numbers with EOS, and rejects invalid UTF-8 / surrogates" {
    // 1. All root JSON values under initAny()
    for ([_][]const u8{ "42", "-3.14e+2", "0", "\"hi\"", "true", "false", "null", "[1, 2]", "{\"a\": 1}", "  123  " }) |doc| {
        var jv = JsonValidator.initAny();
        try std.testing.expect(jv.consume(doc));
        try std.testing.expect(jv.isFinished());
    }
    for ([_][]const u8{ "42x", "42,", "42}", "- ", "01", "\"hi\" \"x\"", "true false" }) |bad| {
        var jv = JsonValidator.initAny();
        try std.testing.expect(!jv.consume(bad));
    }
    {
        var incomplete = JsonValidator.initAny();
        try std.testing.expect(incomplete.consume("-"));
        try std.testing.expect(!incomplete.isFinished());
    }

    // Root number "42" allows both EOS and continuation like ".5" in applyMask
    {
        var vocab_arr = [_][]const u8{ ".", "0", "a", "<|eos|>" };
        var piece_off = [_]u32{ 0, 1, 2, 3, 10 };
        var piece_buf: [10]u8 = undefined;
        @memcpy(piece_buf[0..1], ".");
        @memcpy(piece_buf[1..2], "0");
        @memcpy(piece_buf[2..3], "a");
        @memcpy(piece_buf[3..10], "<|eos|>");
        var eog_arr = [_]u32{3};
        const tok: Tokenizer = .{
            .kind = .bpe,
            .vocab = &vocab_arr,
            .types = &.{},
            .piece_off = &piece_off,
            .piece_buf = &piece_buf,
            .specials = &.{},
            .eog = &eog_arr,
        };
        var jv = JsonValidator.initAny();
        try std.testing.expect(jv.consume("42"));
        var logits = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
        const neg_inf = -std.math.inf(f32);
        jv.applyMask(&logits, &tok, 3);
        try std.testing.expect(logits[0] != neg_inf); // '.' allowed
        try std.testing.expect(logits[1] != neg_inf); // '0' allowed
        try std.testing.expectEqual(neg_inf, logits[2]); // 'a' masked
        try std.testing.expect(logits[3] != neg_inf); // EOS allowed
    }

    // 2. UTF-8 byte validation inside strings
    {
        var ok = JsonValidator.initAny();
        try std.testing.expect(ok.consume("\"Привіт \xF0\x9F\x9A\x80\""));
        try std.testing.expect(ok.isFinished());

        for ([_][]const u8{
            "\"\xC0\xAF\"", // overlong 2-byte
            "\"\xE0\x80\xAF\"", // overlong 3-byte
            "\"\xED\xA0\x80\"", // UTF-8 encoded surrogate
            "\"\xF4\x90\x80\x80\"", // > U+10FFFF
            "\"\xE2\x82\"", // truncated 3-byte
            "\"\x80\"", // lone continuation byte
            "\"\xFF\"", // invalid 0xFF lead byte
        }) |bad_utf8| {
            var jv = JsonValidator.initAny();
            try std.testing.expect(!jv.consume(bad_utf8));
        }
    }

    // 3. UTF-16 surrogate pair validation inside \uXXXX escapes
    {
        var pair = JsonValidator.initAny();
        try std.testing.expect(pair.consume("\"\\uD83D\\uDE80\""));
        try std.testing.expect(pair.isFinished());

        for ([_][]const u8{
            "\"\\uD83D\"", // lone high surrogate before closing quote
            "\"\\uD83Da\"", // lone high surrogate before ASCII
            "\"\\uD83D\\n\"", // lone high surrogate before non-\u escape
            "\"\\uD83D\\u0041\"", // high surrogate followed by non-low surrogate
            "\"\\uDE80\"", // lone low surrogate
        }) |bad_sur| {
            var jv = JsonValidator.initAny();
            try std.testing.expect(!jv.consume(bad_sur));
        }
    }
}
