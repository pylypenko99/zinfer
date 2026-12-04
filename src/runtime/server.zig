//! Minimal HTTP server compatible with OpenAI and llama.cpp HTTP clients.
//! Zero external dependencies, pure Zig standard library HTTP parsing.
//!
//! Features:
//! - Sequential HTTP/1.1 request handling with `Connection: close`.
//! - Context prefix reuse across requests via `Gen.runPrompt`.
//! - Supports SSE streaming (`/v1/chat/completions`), discovery endpoints (`/v1/models`, `/props`),
//!   and OpenAI Responses API (`/v1/responses`).
//! - UTF-8 safe stream decoding across chunk boundaries.

const std = @import("std");
const posix = std.posix;
const Io = std.Io;
const platform = @import("../core/platform.zig");
const gen_mod = @import("gen.zig");
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const chat_mod = @import("chat.zig");

pub const ServerConfig = struct {
    host: []const u8 = "0.0.0.0",
    port: u16 = 8080,
    model_id: []const u8 = "zinfer",
    no_think: bool = false,
    timeout_sec: u32 = 30,
};

const max_header_bytes: usize = 64 * 1024;
const max_body_bytes: usize = 16 * 1024 * 1024;

const ParsedHeaders = struct {
    content_length: usize,
    expect_continue: bool,
    cors_start: usize = 0,
    cors_end: usize = 0,
};

var next_req_id: std.atomic.Value(u64) = .init(0);

fn nextReqId() u64 {
    return next_req_id.fetchAdd(1, .monotonic) + 1;
}

fn readStreamTimeout(io: Io, stream: Io.net.Stream, buf: []u8, timeout: Io.Timeout) !usize {
    var bufs = [_][]u8{buf};
    const op: Io.Operation = .{ .net_read = .{
        .socket_handle = stream.socket.handle,
        .data = &bufs,
    } };
    if (timeout == .none) {
        return (try (try io.operate(op)).net_read).data_len;
    }
    var storage: [1]Io.Operation.Storage = undefined;
    var batch: Io.Batch = .init(&storage);
    defer batch.cancel(io);
    batch.addAt(0, op);
    try batch.awaitConcurrent(io, timeout);
    const completion = batch.next() orelse return error.Timeout;
    return (try completion.result.net_read).data_len;
}

fn parseHttpHeaders(headers: []const u8) error{ BadRequest, PayloadTooLarge, NotImplemented }!ParsedHeaders {
    var line_it = std.mem.splitScalar(u8, headers, '\n');
    _ = line_it.next(); // request line
    var seen_cl: ?usize = null;
    var expect_continue = false;
    var cors_start: usize = 0;
    var cors_end: usize = 0;
    while (line_it.next()) |raw_line| {
        const line = if (raw_line.len > 0 and raw_line[raw_line.len - 1] == '\r')
            raw_line[0 .. raw_line.len - 1]
        else
            raw_line;
        if (line.len == 0) continue;
        if (line.len >= 18 and std.ascii.eqlIgnoreCase(line[0..18], "transfer-encoding:")) {
            return error.NotImplemented;
        }
        if (line.len >= 7 and std.ascii.eqlIgnoreCase(line[0..7], "expect:")) {
            const val_str = std.mem.trim(u8, line[7..], " \t");
            if (std.ascii.eqlIgnoreCase(val_str, "100-continue")) {
                expect_continue = true;
            }
        }
        if (line.len >= 31 and std.ascii.eqlIgnoreCase(line[0..31], "access-control-request-headers:")) {
            const trimmed = std.mem.trim(u8, line[31..], " \t");
            if (trimmed.len > 0 and trimmed.len <= 1024) {
                var ok = true;
                for (trimmed) |ch| {
                    if (ch < 0x20 or ch == 0x7F) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    const start = @intFromPtr(trimmed.ptr) - @intFromPtr(headers.ptr);
                    cors_start = start;
                    cors_end = start + trimmed.len;
                }
            }
        }
        if (line.len >= 15 and std.ascii.eqlIgnoreCase(line[0..15], "content-length:")) {
            const val_str = std.mem.trim(u8, line[15..], " \t");
            if (val_str.len == 0) return error.BadRequest;
            for (val_str) |ch| {
                if (ch < '0' or ch > '9') return error.BadRequest;
            }
            const val = std.fmt.parseInt(usize, val_str, 10) catch |e| switch (e) {
                error.Overflow => return error.PayloadTooLarge,
                else => return error.BadRequest,
            };
            if (val > max_body_bytes) return error.PayloadTooLarge;
            if (seen_cl) |prev| {
                if (prev != val) return error.BadRequest;
            } else {
                seen_cl = val;
            }
        }
    }
    return .{
        .content_length = seen_cl orelse 0,
        .expect_continue = expect_continue,
        .cors_start = cors_start,
        .cors_end = cors_end,
    };
}

fn unixNow(io: Io) i64 {
    const ns = std.Io.Clock.real.now(io).nanoseconds;
    return @intCast(@divFloor(ns, std.time.ns_per_s));
}

pub fn run(
    gpa: std.mem.Allocator,
    io: Io,
    g: *gen_mod.Gen,
    cfg: ServerConfig,
) !void {
    const addr = Io.net.IpAddress.parseIp4(cfg.host, cfg.port) catch
        try Io.net.IpAddress.parseIp6(cfg.host, cfg.port);
    var listener = try addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);

    const is_ipv6 = std.mem.indexOfScalar(u8, cfg.host, ':') != null and !std.mem.startsWith(u8, cfg.host, "[");
    const open_b = if (is_ipv6) "[" else "";
    const close_b = if (is_ipv6) "]" else "";
    std.debug.print(
        \\  zinfer HTTP server listening on http://{s}{s}{s}:{d}
        \\  endpoints:
        \\    POST /v1/chat/completions  (OpenAI-compatible)
        \\    POST /v1/completions       (OpenAI Completions API)
        \\    POST /v1/responses         (OpenAI Responses API)
        \\    GET  /v1/models            (Models list)
        \\    GET  /props                (llama.cpp server properties)
        \\    GET  /health               (Health check)
        \\
    , .{ open_b, cfg.host, close_b, cfg.port });

    while (true) {
        var stream = listener.accept(io) catch |err| {
            std.debug.print("accept error: {s}\n", .{@errorName(err)});
            continue;
        };
        defer stream.close(io);

        handleConnection(gpa, io, &stream, g, cfg) catch |err| {
            if (err != error.BrokenPipe and err != error.ConnectionResetByPeer and err != error.EndOfStream and err != error.ConnectionAborted and err != error.WriteFailed) {
                std.debug.print("connection error: {s}\n", .{@errorName(err)});
            }
        };
    }
}

fn sendJsonOk(w: *Io.Writer, body: []const u8) !void {
    try w.print(
        "HTTP/1.1 200 OK\r\n" ++
            "Content-Type: application/json\r\n" ++
            "Content-Length: {d}\r\n" ++
            "Access-Control-Allow-Origin: *\r\n" ++
            "Connection: close\r\n\r\n{s}",
        .{ body.len, body },
    );
    try w.flush();
}

fn handleConnection(
    gpa: std.mem.Allocator,
    io: Io,
    stream: *Io.net.Stream,
    g: *gen_mod.Gen,
    cfg: ServerConfig,
) !void {
    var req_list: std.ArrayList(u8) = .empty;
    defer req_list.deinit(gpa);

    var out_buf: [4096]u8 = undefined;
    var writer = stream.writer(io, &out_buf);

    var temp_buf: [4096]u8 = undefined;
    var content_len: ?usize = null;
    var body_start: ?usize = null;
    var expect_continue_sent = false;
    var cors_start: usize = 0;
    var cors_end: usize = 0;
    const deadline: Io.Timeout = if (cfg.timeout_sec > 0)
        .{ .deadline = .fromNow(io, .{ .raw = .fromSeconds(@intCast(cfg.timeout_sec)), .clock = .awake }) }
    else
        .none;

    while (true) {
        const n = readStreamTimeout(io, stream.*, &temp_buf, deadline) catch |e| switch (e) {
            error.Timeout => {
                try sendHttpError(&writer.interface, 408, "request timeout");
                return;
            },
            else => return e,
        };
        if (n == 0) break;
        try req_list.appendSlice(gpa, temp_buf[0..n]);

        if (body_start == null) {
            const crlf_idx = std.mem.indexOf(u8, req_list.items, "\r\n\r\n");
            const lf_idx = std.mem.indexOf(u8, req_list.items, "\n\n");
            if (crlf_idx != null or lf_idx != null) {
                const use_crlf = crlf_idx != null and (lf_idx == null or crlf_idx.? < lf_idx.?);
                const bs = if (use_crlf) crlf_idx.? + 4 else lf_idx.? + 2;
                if (bs > max_header_bytes) {
                    try sendHttpError(&writer.interface, 431, "request headers too large");
                    return;
                }
                body_start = bs;
                const hdrs = parseHttpHeaders(req_list.items[0..bs]) catch |e| switch (e) {
                    error.BadRequest => {
                        try sendHttpError(&writer.interface, 400, "invalid Content-Length");
                        return;
                    },
                    error.PayloadTooLarge => {
                        try sendHttpError(&writer.interface, 413, "request body too large");
                        return;
                    },
                    error.NotImplemented => {
                        try sendHttpError(&writer.interface, 501, "Transfer-Encoding not supported");
                        return;
                    },
                };
                content_len = hdrs.content_length;
                cors_start = hdrs.cors_start;
                cors_end = hdrs.cors_end;
                if (hdrs.expect_continue and hdrs.content_length > 0 and !expect_continue_sent) {
                    expect_continue_sent = true;
                    if (req_list.items.len - bs < hdrs.content_length) {
                        try writer.interface.writeAll("HTTP/1.1 100 Continue\r\n\r\n");
                        try writer.interface.flush();
                    }
                }
            } else if (req_list.items.len > max_header_bytes) {
                try sendHttpError(&writer.interface, 431, "request headers too large");
                return;
            }
        }

        if (body_start) |bs| {
            const cl = content_len orelse 0;
            if (cl > max_body_bytes) {
                try sendHttpError(&writer.interface, 413, "request body too large");
                return;
            }
            const body_received = req_list.items.len - bs;
            if (body_received >= cl) break;
        }
    }

    if (req_list.items.len == 0) return;
    const bs = body_start orelse {
        try sendHttpError(&writer.interface, 400, "incomplete HTTP headers");
        return;
    };
    const cl = content_len orelse 0;
    if (req_list.items.len - bs < cl) {
        try sendHttpError(&writer.interface, 400, "truncated request body");
        return;
    }
    const req = req_list.items;

    // Extract HTTP method and path strictly from the request line
    const line_end = std.mem.indexOfAny(u8, req[0..bs], "\r\n") orelse bs;
    const req_line = req[0..line_end];
    const space1 = std.mem.indexOfScalar(u8, req_line, ' ') orelse {
        try sendHttpError(&writer.interface, 400, "malformed request line");
        return;
    };
    const method = req_line[0..space1];
    const rest = req_line[space1 + 1 ..];
    const space2 = std.mem.indexOfScalar(u8, rest, ' ') orelse {
        try sendHttpError(&writer.interface, 400, "malformed request line");
        return;
    };
    const raw_path = rest[0..space2];
    const path = if (std.mem.indexOfScalar(u8, raw_path, '?')) |q| raw_path[0..q] else raw_path;

    // Handle OPTIONS (CORS preflight)
    if (std.mem.eql(u8, method, "OPTIONS")) {
        const allow_headers = if (cors_end > cors_start) req[cors_start..cors_end] else "Content-Type, Authorization";
        try writer.interface.print(
            "HTTP/1.1 204 No Content\r\n" ++
                "Access-Control-Allow-Origin: *\r\n" ++
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
                "Access-Control-Allow-Headers: {s}\r\n" ++
                "Connection: close\r\n\r\n",
            .{allow_headers},
        );
        try writer.interface.flush();
        return;
    }

    const created = unixNow(io);

    // 1. GET /v1/models or /models
    if (std.mem.eql(u8, method, "GET") and (std.mem.eql(u8, path, "/v1/models") or std.mem.eql(u8, path, "/models"))) {
        const json_prefix = "{\"object\":\"list\",\"data\":[{\"id\":\"";
        var body_alloc: Io.Writer.Allocating = .init(gpa);
        defer body_alloc.deinit();
        try body_alloc.writer.writeAll(json_prefix);
        try writeJsonEscaped(&body_alloc.writer, cfg.model_id);
        try body_alloc.writer.print("\",\"object\":\"model\",\"created\":{d},\"owned_by\":\"zinfer\",\"meta\":{{\"n_ctx\":{d},\"n_ctx_train\":{d}}}}}]}}", .{ created, g.st.ctx, g.st.model.cfg.ctx_train });
        try sendJsonOk(&writer.interface, body_alloc.writer.buffered());
        return;
    }

    // 2. GET /props (llama.cpp discovery metadata)
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/props")) {
        const json_fmt =
            \\{{"default_generation_settings":{{"n_ctx":{d},"params":{{"n_predict":-1}}}},"total_slots":1}}
        ;
        var body_buf: [512]u8 = undefined;
        const body = try std.fmt.bufPrint(&body_buf, json_fmt, .{g.st.ctx});
        try sendJsonOk(&writer.interface, body);
        return;
    }

    // 3. GET /health
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
        try sendJsonOk(&writer.interface, "{\"status\":\"ok\"}");
        return;
    }

    // 4. POST /v1/completions, /completions, or /completion
    if (std.mem.eql(u8, method, "POST") and (std.mem.eql(u8, path, "/v1/completions") or std.mem.eql(u8, path, "/completions") or std.mem.eql(u8, path, "/completion"))) {
        const body = req[bs .. bs + cl];
        try handleTextCompletion(gpa, &writer.interface, body, g, cfg, created);
        return;
    }

    // 5. POST /v1/chat/completions, /chat/completions, or /v1/responses
    if (std.mem.eql(u8, method, "POST") and (std.mem.eql(u8, path, "/v1/chat/completions") or
        std.mem.eql(u8, path, "/chat/completions") or
        std.mem.eql(u8, path, "/v1/responses") or
        std.mem.eql(u8, path, "/responses")))
    {
        const body = req[bs .. bs + cl];
        const is_responses_api = std.mem.indexOf(u8, path, "responses") != null;

        try handleChatCompletion(gpa, &writer.interface, body, g, cfg, created, is_responses_api);
        return;
    }

    // Unknown endpoint
    try sendHttpError(&writer.interface, 404, "endpoint not found");
}

fn sendHttpError(w: *Io.Writer, status_code: u16, message: []const u8) !void {
    const status_text = switch (status_code) {
        400 => "Bad Request",
        404 => "Not Found",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        422 => "Unprocessable Entity",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        else => "Error",
    };
    const err_type = if (status_code >= 500) "server_error" else "invalid_request_error";
    var body_buf: [1024]u8 = undefined;
    var body_w: Io.Writer = .fixed(&body_buf);
    try body_w.writeAll("{\"error\":{\"message\":\"");
    try writeJsonEscaped(&body_w, message);
    try body_w.print("\",\"type\":\"{s}\",\"code\":{d}}}}}\n", .{ err_type, status_code });
    const body = body_w.buffered();

    try w.print(
        "HTTP/1.1 {d} {s}\r\n" ++
            "Content-Type: application/json\r\n" ++
            "Content-Length: {d}\r\n" ++
            "Access-Control-Allow-Origin: *\r\n" ++
            "Connection: close\r\n\r\n{s}",
        .{ status_code, status_text, body.len, body },
    );
    try w.flush();
}

fn writeJsonEscaped(w: *Io.Writer, str: []const u8) !void {
    var i: usize = 0;
    while (i < str.len) {
        const c = str[i];
        if (c < 0x80) {
            switch (c) {
                '\\' => try w.writeAll("\\\\"),
                '"' => try w.writeAll("\\\""),
                '\n' => try w.writeAll("\\n"),
                '\r' => try w.writeAll("\\r"),
                '\t' => try w.writeAll("\\t"),
                0x08 => try w.writeAll("\\b"),
                0x0C => try w.writeAll("\\f"),
                0x00...0x07, 0x0B, 0x0E...0x1F => {
                    var hex_buf: [6]u8 = undefined;
                    _ = std.fmt.bufPrint(&hex_buf, "\\u{x:0>4}", .{c}) catch unreachable;
                    try w.writeAll(&hex_buf);
                },
                else => try w.writeByte(c),
            }
            i += 1;
            continue;
        }
        const seq_len = std.unicode.utf8ByteSequenceLength(c) catch 0;
        if (seq_len >= 2 and i + seq_len <= str.len) {
            if (std.unicode.utf8Decode(str[i .. i + seq_len])) |_| {
                try w.writeAll(str[i .. i + seq_len]);
                i += seq_len;
                continue;
            } else |_| {}
        }
        try w.writeAll("\xEF\xBF\xBD");
        i += 1;
    }
}

const SseKind = enum { chat, responses, completions };

/// Gen.run sink streaming each token as one SSE delta event.
/// Delegates incomplete UTF-8 buffering to `gen_mod.Utf8StreamBuf`.
const SseSink = struct {
    w: *Io.Writer,
    kind: SseKind,
    req_id: u64 = 1,
    model_id: []const u8 = "zinfer",
    created: i64 = 1700000000,
    utf8: gen_mod.Utf8StreamBuf = .{},

    pub fn emit(s: *SseSink, bytes: []const u8) !void {
        try s.utf8.feed(bytes, s, emitChunk);
    }

    pub fn flushPending(s: *SseSink) !void {
        try s.utf8.flush(s, emitChunk);
    }

    fn emitChunk(s: *SseSink, bytes: []const u8) !void {
        if (bytes.len == 0) return;
        switch (s.kind) {
            .responses => {
                try s.w.writeAll("event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"");
                try writeJsonEscaped(s.w, bytes);
                try s.w.writeAll("\"}\n\n");
            },
            .chat => {
                try s.w.print("data: {{\"id\":\"chatcmpl-zinfer-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"", .{ s.req_id, s.created });
                try writeJsonEscaped(s.w, s.model_id);
                try s.w.writeAll("\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"");
                try writeJsonEscaped(s.w, bytes);
                try s.w.writeAll("\"},\"finish_reason\":null}]}\n\n");
            },
            .completions => {
                try s.w.print("data: {{\"id\":\"cmpl-zinfer-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"", .{ s.req_id, s.created });
                try writeJsonEscaped(s.w, s.model_id);
                try s.w.writeAll("\",\"choices\":[{\"index\":0,\"text\":\"");
                try writeJsonEscaped(s.w, bytes);
                try s.w.writeAll("\",\"finish_reason\":null}]}\n\n");
            },
        }
        try s.w.flush();
    }
};

/// Gen.run sink collecting the whole completion for a non-streaming reply.
const BufSink = struct {
    gpa: std.mem.Allocator,
    buf: *std.ArrayList(u8),

    pub fn emit(s: BufSink, bytes: []const u8) !void {
        try s.buf.appendSlice(s.gpa, bytes);
    }
};

fn extractTextContent(gpa: std.mem.Allocator, content_val: std.json.Value, out: *std.ArrayList(u8)) !void {
    switch (content_val) {
        .string => |s| try out.appendSlice(gpa, s),
        .array => |arr| {
            for (arr.items) |item| {
                if (item == .object) {
                    if (item.object.get("text")) |tv| {
                        if (tv == .string) try out.appendSlice(gpa, tv.string);
                    }
                }
            }
        },
        else => {},
    }
}

fn jsonFloat(v: std.json.Value) ?f32 {
    const f: f32 = switch (v) {
        .float => |x| @floatCast(x),
        .integer => |x| @floatFromInt(x),
        else => return null,
    };
    return if (std.math.isFinite(f)) f else null;
}

pub fn parseStopSeqs(obj: std.json.ObjectMap, buf: *[gen_mod.max_stop_seqs][]const u8) []const []const u8 {
    const sv = obj.get("stop") orelse return &.{};
    switch (sv) {
        .string => |s| {
            if (s.len == 0) return &.{};
            buf[0] = s;
            return buf[0..1];
        },
        .array => |arr| {
            var count: usize = 0;
            for (arr.items) |item| {
                if (count >= gen_mod.max_stop_seqs) break;
                if (item == .string and item.string.len > 0) {
                    buf[count] = item.string;
                    count += 1;
                }
            }
            return buf[0..count];
        },
        else => return &.{},
    }
}

const RequestOpts = struct {
    stream: bool,
    max_tokens: usize,
    seeded: bool,
};

fn applyRequestOptions(
    w: *Io.Writer,
    obj: std.json.ObjectMap,
    g: *gen_mod.Gen,
    stop_buf: *[gen_mod.max_stop_seqs][]const u8,
) !?RequestOpts {
    var stream_mode = false;
    if (obj.get("stream")) |sv| {
        if (sv == .bool) stream_mode = sv.bool;
    }

    var maybe_max_tokens: ?usize = null;
    for ([_][]const u8{ "max_tokens", "max_completion_tokens", "max_output_tokens", "n_predict" }) |k| {
        if (obj.get(k)) |mt| {
            if (mt == .null) continue;
            if (mt != .integer) {
                try sendHttpError(w, 400, "token limit must be an integer");
                return null;
            }
            const is_n_predict = std.mem.eql(u8, k, "n_predict");
            if (is_n_predict and (mt.integer == -1 or mt.integer == 0)) {
                if (maybe_max_tokens == null) maybe_max_tokens = 0;
            } else if (mt.integer > 0) {
                const cast_v = std.math.cast(usize, mt.integer) orelse {
                    try sendHttpError(w, 400, "token limit out of range");
                    return null;
                };
                if (maybe_max_tokens == null) maybe_max_tokens = cast_v;
            } else {
                try sendHttpError(w, 400, if (is_n_predict) "n_predict must be >= -1" else "max_tokens must be > 0");
                return null;
            }
        }
    }
    const max_tokens = maybe_max_tokens orelse 1024;

    if (obj.get("draft") orelse obj.get("lookup")) |dv| {
        if (dv == .integer and dv.integer >= 0) {
            if (std.math.cast(usize, dv.integer)) |v| g.draft_k = v;
        }
    }
    if (obj.get("temperature")) |tv| {
        if (jsonFloat(tv)) |v| if (v >= 0.0) {
            g.smp.p.temp = v;
        };
    }
    if (obj.get("top_p")) |pv| {
        if (jsonFloat(pv)) |v| if (v > 0.0 and v <= 1.0) {
            g.smp.p.top_p = v;
        };
    }
    if (obj.get("top_k")) |kv| {
        if (kv == .integer and kv.integer >= 0) {
            if (std.math.cast(usize, kv.integer)) |v| g.smp.p.top_k = v;
        }
    }
    if (obj.get("min_p")) |mp| {
        if (jsonFloat(mp)) |v| if (v >= 0.0 and v <= 1.0) {
            g.smp.p.min_p = v;
        };
    }
    if (obj.get("repeat_penalty")) |rp| {
        const v = jsonFloat(rp) orelse {
            try sendHttpError(w, 400, "invalid repeat_penalty");
            return null;
        };
        if (!(v > 0.0)) {
            try sendHttpError(w, 400, "repeat_penalty must be > 0");
            return null;
        }
        g.smp.p.repeat_penalty = v;
    }
    if (obj.get("dry_multiplier")) |dm| {
        if (jsonFloat(dm)) |v| if (v >= 0.0) {
            g.smp.p.dry_multiplier = v;
        };
    }
    if (obj.get("dry_base")) |db| {
        if (jsonFloat(db)) |v| if (v >= 1.0) {
            g.smp.p.dry_base = v;
        };
    }
    if (obj.get("dry_allowed_length")) |dl| {
        if (dl == .integer and dl.integer >= 0) {
            if (std.math.cast(usize, dl.integer)) |v| g.smp.p.dry_allowed_length = v;
        }
    }
    if (obj.get("dry_range")) |dr| {
        if (dr == .integer and dr.integer >= 0) {
            if (std.math.cast(usize, dr.integer)) |v| g.smp.p.dry_range = v;
        }
    }
    if (obj.get("xtc_probability") orelse obj.get("xtc_p")) |xp| {
        if (jsonFloat(xp)) |v| if (v >= 0.0 and v <= 1.0) {
            g.smp.p.xtc_probability = v;
        };
    }
    if (obj.get("xtc_threshold") orelse obj.get("xtc_t")) |xt| {
        if (jsonFloat(xt)) |v| if (v > 0.0 and v <= 0.5) {
            g.smp.p.xtc_threshold = v;
        };
    }
    if (obj.get("xtc_min_keep")) |mk| {
        if (mk == .integer and mk.integer >= 1) {
            if (std.math.cast(usize, mk.integer)) |v| g.smp.p.xtc_min_keep = v;
        }
    }
    var seeded = false;
    if (obj.get("seed")) |sd| {
        if (sd == .integer and sd.integer >= 0) {
            g.smp.rng = .init(@intCast(sd.integer));
            seeded = true;
        }
    }
    if (g.draft_st != null) if (g.draft_smp) |ds| {
        ds.p = g.smp.p;
        if (seeded) ds.rng = g.smp.rng;
    };

    if (obj.get("stop")) |sv| {
        if (sv != .null) g.stop_seqs = parseStopSeqs(obj, stop_buf);
    }

    if (obj.get("response_format")) |rf| {
        if (rf == .null) {
            // Leave server-level default untouched when null
        } else if (rf == .object) {
            if (rf.object.get("type")) |t_val| {
                if (t_val == .string) {
                    if (std.mem.eql(u8, t_val.string, "json_object")) {
                        g.json_validator = gen_mod.grammar_mod.JsonValidator.initObjectOnly();
                    } else if (std.mem.eql(u8, t_val.string, "json_any")) {
                        g.json_validator = gen_mod.grammar_mod.JsonValidator.initAny();
                    } else if (std.mem.eql(u8, t_val.string, "text")) {
                        g.json_validator = null;
                    } else if (std.mem.eql(u8, t_val.string, "json_schema")) {
                        try sendHttpError(w, 400, "custom json_schema is not supported; use response_format: {\"type\": \"json_object\"} or \"json_any\"");
                        return null;
                    }
                }
            }
        }
    }

    return .{ .stream = stream_mode, .max_tokens = max_tokens, .seeded = seeded };
}

const PromptInput = union(enum) {
    text: []const u8,
    chat: *const chat_mod.Writer,
};

fn writeResponsesStartEvents(w: *Io.Writer, req_id: u64) !void {
    try w.print(
        "event: response.created\ndata: {{\"type\":\"response.created\",\"response\":{{\"id\":\"resp-zinfer-{d}\",\"object\":\"response\",\"status\":\"in_progress\"}}}}\n\n",
        .{req_id},
    );
    try w.writeAll("event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"type\":\"message\",\"role\":\"assistant\",\"content\":[]}}\n\n");
    try w.writeAll("event: response.content_part.added\ndata: {\"type\":\"response.content_part.added\",\"output_index\":0,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\"}}\n\n");
}

fn writeResponsesEndEvent(w: *Io.Writer, req_id: u64, resp_status: []const u8) !void {
    const ev_name = if (std.mem.eql(u8, resp_status, "incomplete")) "response.incomplete" else "response.completed";
    try w.print("event: {s}\ndata: {{\"type\":\"{s}\",\"response\":{{\"id\":\"resp-zinfer-{d}\",\"status\":\"{s}\"}}}}\n\n", .{ ev_name, ev_name, req_id, resp_status });
}

fn writeResponsesBody(
    w: *Io.Writer,
    req_id: u64,
    created: i64,
    model_id: []const u8,
    resp_status: []const u8,
    text: []const u8,
    input_tokens: usize,
    output_tokens: usize,
) !void {
    try w.print(
        "{{\"id\":\"resp-zinfer-{d}\",\"object\":\"response\",\"created_at\":{d},\"model\":\"",
        .{ req_id, created },
    );
    try writeJsonEscaped(w, model_id);
    try w.print("\",\"status\":\"{s}\",\"output_text\":\"", .{resp_status});
    try writeJsonEscaped(w, text);
    try w.writeAll("\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"");
    try writeJsonEscaped(w, text);
    try w.writeAll("\"}]}],\"usage\":{\"input_tokens\":");
    try w.print("{d},\"output_tokens\":{d},\"total_tokens\":{d}}}}}", .{
        input_tokens, output_tokens, input_tokens + output_tokens,
    });
}

fn runEndpoint(
    gpa: std.mem.Allocator,
    w: *Io.Writer,
    g: *gen_mod.Gen,
    prompt: PromptInput,
    opts: RequestOpts,
    cfg: ServerConfig,
    created: i64,
    kind: SseKind,
) !void {
    const tok = g.tok;
    var tokens: std.ArrayList(u32) = .empty;
    defer tokens.deinit(gpa);
    switch (prompt) {
        .text => |t| try tok.encode(gpa, t, true, true, &tokens),
        .chat => |cw| try cw.encodeTokens(tok, gpa, true, &tokens),
    }

    if (tokens.items.len == 0) {
        try sendHttpError(w, 400, "prompt produced no tokens");
        return;
    }

    if (tokens.items.len >= g.st.ctx) {
        try sendHttpError(w, 400, "prompt exceeds model context length");
        return;
    }

    const req_id = nextReqId();
    // The prefix shared with the previous request stays in the cache.
    g.stats = .{};

    if (opts.stream) {
        try w.writeAll(
            "HTTP/1.1 200 OK\r\n" ++
                "Content-Type: text/event-stream; charset=utf-8\r\n" ++
                "Cache-Control: no-cache\r\n" ++
                "Connection: close\r\n" ++
                "Access-Control-Allow-Origin: *\r\n\r\n",
        );
        switch (kind) {
            .responses => try writeResponsesStartEvents(w, req_id),
            .chat => {
                try w.print("data: {{\"id\":\"chatcmpl-zinfer-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"", .{ req_id, created });
                try writeJsonEscaped(w, cfg.model_id);
                try w.writeAll("\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n");
            },
            .completions => {},
        }
        try w.flush();

        var sink: SseSink = .{ .w = w, .kind = kind, .req_id = req_id, .model_id = cfg.model_id, .created = created };
        var finish_reason: []const u8 = "stop";
        const eog = g.runPrompt(tokens.items, opts.max_tokens, &sink) catch |e| switch (e) {
            error.ContextFull => blk: {
                finish_reason = "length";
                break :blk null;
            },
            else => return e,
        };
        if (eog == null and !g.stopped_by_seq) finish_reason = "length";
        try sink.flushPending();

        const resp_status = if (std.mem.eql(u8, finish_reason, "length")) "incomplete" else "completed";
        switch (kind) {
            .responses => try writeResponsesEndEvent(w, req_id, resp_status),
            .chat => {
                try w.print("data: {{\"id\":\"chatcmpl-zinfer-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"", .{ req_id, created });
                try writeJsonEscaped(w, cfg.model_id);
                try w.print("\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}]}}\n\n", .{finish_reason});
                try w.writeAll("data: [DONE]\n\n");
            },
            .completions => {
                try w.print("data: {{\"id\":\"cmpl-zinfer-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"", .{ req_id, created });
                try writeJsonEscaped(w, cfg.model_id);
                try w.print("\",\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"{s}\"}}]}}\n\n", .{finish_reason});
                try w.writeAll("data: [DONE]\n\n");
            },
        }
        try w.flush();
    } else {
        var resp_text: std.ArrayList(u8) = .empty;
        defer resp_text.deinit(gpa);
        var finish_reason: []const u8 = "stop";
        const eog = g.runPrompt(tokens.items, opts.max_tokens, BufSink{ .gpa = gpa, .buf = &resp_text }) catch |e| switch (e) {
            error.ContextFull => blk: {
                finish_reason = "length";
                break :blk null;
            },
            else => {
                try sendHttpError(w, 500, "generation failed");
                return;
            },
        };
        if (eog == null and !g.stopped_by_seq) finish_reason = "length";

        var resp_alloc: Io.Writer.Allocating = .init(gpa);
        defer resp_alloc.deinit();
        const resp_status = if (std.mem.eql(u8, finish_reason, "length")) "incomplete" else "completed";
        switch (kind) {
            .responses => try writeResponsesBody(
                &resp_alloc.writer,
                req_id,
                created,
                cfg.model_id,
                resp_status,
                resp_text.items,
                tokens.items.len,
                g.stats.n_gen,
            ),
            .chat => {
                try resp_alloc.writer.print(
                    "{{\"id\":\"chatcmpl-zinfer-{d}\",\"object\":\"chat.completion\",\"created\":{d},\"model\":\"",
                    .{ req_id, created },
                );
                try writeJsonEscaped(&resp_alloc.writer, cfg.model_id);
                try resp_alloc.writer.writeAll("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"");
                try writeJsonEscaped(&resp_alloc.writer, resp_text.items);
                try resp_alloc.writer.writeAll("\"},\"finish_reason\":\"");
                try resp_alloc.writer.writeAll(finish_reason);
                try resp_alloc.writer.writeAll("\"}],\"usage\":{\"prompt_tokens\":");
                try resp_alloc.writer.print(
                    "{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}",
                    .{ tokens.items.len, g.stats.n_gen, tokens.items.len + g.stats.n_gen },
                );
            },
            .completions => {
                try resp_alloc.writer.print(
                    "{{\"id\":\"cmpl-zinfer-{d}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"",
                    .{ req_id, created },
                );
                try writeJsonEscaped(&resp_alloc.writer, cfg.model_id);
                try resp_alloc.writer.writeAll("\",\"choices\":[{\"index\":0,\"text\":\"");
                try writeJsonEscaped(&resp_alloc.writer, resp_text.items);
                try resp_alloc.writer.writeAll("\",\"finish_reason\":\"");
                try resp_alloc.writer.writeAll(finish_reason);
                try resp_alloc.writer.writeAll("\"}],\"usage\":{\"prompt_tokens\":");
                try resp_alloc.writer.print(
                    "{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}",
                    .{ tokens.items.len, g.stats.n_gen, tokens.items.len + g.stats.n_gen },
                );
            },
        }
        try sendJsonOk(w, resp_alloc.writer.buffered());
    }
    g.report();
}

fn handleTextCompletion(
    gpa: std.mem.Allocator,
    w: *Io.Writer,
    body: []const u8,
    g: *gen_mod.Gen,
    cfg: ServerConfig,
    created: i64,
) !void {
    var parsed = std.json.parseFromSlice(std.json.Value, gpa, body, .{}) catch |err| {
        std.debug.print("JSON parse error: {s}\n", .{@errorName(err)});
        try sendHttpError(w, 400, "invalid JSON payload");
        return;
    };
    defer parsed.deinit();

    const root = parsed.value;
    if (root != .object) {
        try sendHttpError(w, 400, "expected JSON object in request body");
        return;
    }

    const orig_params = g.smp.p;
    defer g.smp.p = orig_params;
    const orig_draft_params: ?@TypeOf(g.smp.p) = if (g.draft_st != null) (if (g.draft_smp) |ds| ds.p else null) else null;
    defer if (orig_draft_params) |dp| {
        if (g.draft_st != null) if (g.draft_smp) |ds| {
            ds.p = dp;
        };
    };
    const orig_draft_k = g.draft_k;
    defer g.draft_k = orig_draft_k;
    const orig_rng = g.smp.rng;
    const orig_draft_rng: ?@TypeOf(g.smp.rng) = if (g.draft_st != null) (if (g.draft_smp) |ds| ds.rng else null) else null;
    const orig_validator = g.json_validator;
    defer g.json_validator = orig_validator;
    const orig_stops = g.stop_seqs;
    defer g.stop_seqs = orig_stops;

    var stop_buf: [gen_mod.max_stop_seqs][]const u8 = undefined;
    const opts = (try applyRequestOptions(w, root.object, g, &stop_buf)) orelse return;
    defer if (opts.seeded) {
        g.smp.rng = orig_rng;
        if (orig_draft_rng) |dr| {
            if (g.draft_st != null) if (g.draft_smp) |ds| {
                ds.rng = dr;
            };
        }
    };

    const prompt_val = root.object.get("prompt") orelse {
        try sendHttpError(w, 400, "missing required field 'prompt'");
        return;
    };
    if (prompt_val != .string) {
        try sendHttpError(w, 400, "field 'prompt' must be a string");
        return;
    }
    try runEndpoint(gpa, w, g, .{ .text = prompt_val.string }, opts, cfg, created, .completions);
}

fn appendChatMessages(
    gpa: std.mem.Allocator,
    w: *Io.Writer,
    chat: *chat_mod.Writer,
    items: []const std.json.Value,
    field_name: []const u8,
) !bool {
    var text_buf: std.ArrayList(u8) = .empty;
    defer text_buf.deinit(gpa);
    for (items) |item| {
        if (item != .object) {
            try sendHttpError(w, 400, if (std.mem.eql(u8, field_name, "messages")) "each item in 'messages' must be an object" else "each item in 'input' must be an object");
            return false;
        }
        const role_val = item.object.get("role") orelse {
            try sendHttpError(w, 400, "message object missing required field 'role'");
            return false;
        };
        if (role_val != .string or role_val.string.len == 0) {
            try sendHttpError(w, 400, "message 'role' must be a non-empty string");
            return false;
        }
        const content_val = item.object.get("content") orelse {
            try sendHttpError(w, 400, "message object missing required field 'content'");
            return false;
        };
        text_buf.clearRetainingCapacity();
        switch (content_val) {
            .string, .array => try extractTextContent(gpa, content_val, &text_buf),
            .null => {},
            else => {
                try sendHttpError(w, 400, "message 'content' must be a string, array, or null");
                return false;
            },
        }
        try chat.turn(role_val.string, text_buf.items);
    }
    return true;
}

fn handleChatCompletion(
    gpa: std.mem.Allocator,
    w: *Io.Writer,
    body: []const u8,
    g: *gen_mod.Gen,
    cfg: ServerConfig,
    created: i64,
    is_responses_api: bool,
) !void {
    const tok = g.tok;
    var parsed = std.json.parseFromSlice(std.json.Value, gpa, body, .{}) catch |err| {
        std.debug.print("JSON parse error: {s}\n", .{@errorName(err)});
        try sendHttpError(w, 400, "invalid JSON payload");
        return;
    };
    defer parsed.deinit();

    const root = parsed.value;
    if (root != .object) {
        try sendHttpError(w, 400, "expected JSON object in request body");
        return;
    }

    const orig_params = g.smp.p;
    defer g.smp.p = orig_params;
    const orig_draft_params: ?@TypeOf(g.smp.p) = if (g.draft_st != null) (if (g.draft_smp) |ds| ds.p else null) else null;
    defer if (orig_draft_params) |dp| {
        if (g.draft_st != null) if (g.draft_smp) |ds| {
            ds.p = dp;
        };
    };
    const orig_draft_k = g.draft_k;
    defer g.draft_k = orig_draft_k;
    const orig_rng = g.smp.rng;
    const orig_draft_rng: ?@TypeOf(g.smp.rng) = if (g.draft_st != null) (if (g.draft_smp) |ds| ds.rng else null) else null;
    const orig_validator = g.json_validator;
    defer g.json_validator = orig_validator;
    const orig_stops = g.stop_seqs;
    defer g.stop_seqs = orig_stops;

    var stop_buf: [gen_mod.max_stop_seqs][]const u8 = undefined;
    const opts = (try applyRequestOptions(w, root.object, g, &stop_buf)) orelse return;
    defer if (opts.seeded) {
        g.smp.rng = orig_rng;
        if (orig_draft_rng) |dr| {
            if (g.draft_st != null) if (g.draft_smp) |ds| {
                ds.rng = dr;
            };
        }
    };

    var prompt_text: std.ArrayList(u8) = .empty;
    defer prompt_text.deinit(gpa);

    var chat: chat_mod.Writer = .{ .gpa = gpa, .buf = &prompt_text, .tpl = .detect(tok) };
    defer chat.deinit();
    try chat.begin();

    if (root.object.get("instructions")) |inst| {
        if (inst == .string and inst.string.len > 0) {
            try chat.turn("system", inst.string);
        }
    }

    if (root.object.get("messages")) |msgs_val| {
        if (msgs_val != .array) {
            try sendHttpError(w, 400, "field 'messages' must be an array");
            return;
        }
        if (msgs_val.array.items.len == 0) {
            try sendHttpError(w, 400, "field 'messages' must not be empty");
            return;
        }
        if (!try appendChatMessages(gpa, w, &chat, msgs_val.array.items, "messages")) return;
    } else if (root.object.get("input")) |inp_val| {
        if (inp_val == .string) {
            try chat.turn("user", inp_val.string);
        } else if (inp_val == .array) {
            if (inp_val.array.items.len == 0) {
                try sendHttpError(w, 400, "field 'input' must not be empty");
                return;
            }
            if (!try appendChatMessages(gpa, w, &chat, inp_val.array.items, "input")) return;
        } else {
            try sendHttpError(w, 400, "field 'input' must be a string or an array");
            return;
        }
    } else {
        try sendHttpError(w, 400, "missing required field 'messages' or 'input'");
        return;
    }
    try chat.assistantHeader(chat_mod.hasThinkSwitch(tok, g.st.model.file.getString("tokenizer.chat_template")), cfg.no_think);

    try runEndpoint(gpa, w, g, .{ .chat = &chat }, opts, cfg, created, if (is_responses_api) .responses else .chat);
}

test "parseHttpHeaders validates Content-Length, Expect, and Transfer-Encoding" {
    const h1 = try parseHttpHeaders("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 42\r\nExpect: 100-Continue\r\n\r\n");
    try std.testing.expectEqual(@as(usize, 42), h1.content_length);
    try std.testing.expect(h1.expect_continue);

    const h2 = try parseHttpHeaders("POST /x HTTP/1.1\r\nContent-Length: 42\r\nContent-Length: 42\r\n\r\n");
    try std.testing.expectEqual(@as(usize, 42), h2.content_length);
    try std.testing.expect(!h2.expect_continue);

    const h3 = try parseHttpHeaders("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    try std.testing.expectEqual(@as(usize, 0), h3.content_length);
    try std.testing.expect(!h3.expect_continue);

    try std.testing.expectError(error.PayloadTooLarge, parseHttpHeaders("POST /x HTTP/1.1\r\nContent-Length: 18446744073709551615\r\n\r\n"));
    try std.testing.expectError(error.PayloadTooLarge, parseHttpHeaders("POST /x HTTP/1.1\r\nContent-Length: 16777217\r\n\r\n"));
    try std.testing.expectError(error.BadRequest, parseHttpHeaders("POST /x HTTP/1.1\r\nContent-Length: -1\r\n\r\n"));
    try std.testing.expectError(error.BadRequest, parseHttpHeaders("POST /x HTTP/1.1\r\nContent-Length: +42\r\n\r\n"));
    try std.testing.expectError(error.BadRequest, parseHttpHeaders("POST /x HTTP/1.1\r\nContent-Length: abc\r\n\r\n"));
    try std.testing.expectError(error.BadRequest, parseHttpHeaders("POST /x HTTP/1.1\r\nContent-Length: \r\n\r\n"));
    try std.testing.expectError(error.BadRequest, parseHttpHeaders("POST /x HTTP/1.1\r\nContent-Length: 10\r\nContent-Length: 20\r\n\r\n"));
    try std.testing.expectError(error.NotImplemented, parseHttpHeaders("POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"));
}

test "writeJsonEscaped escapes controls and sanitizes invalid UTF-8" {
    const gpa = std.testing.allocator;
    var alloc_w: Io.Writer.Allocating = .init(gpa);
    defer alloc_w.deinit();

    try writeJsonEscaped(&alloc_w.writer, "a\"b\\c\n\r\t\x08\x0c\x01");
    try std.testing.expectEqualStrings("a\\\"b\\\\c\\n\\r\\t\\b\\f\\u0001", alloc_w.writer.buffered());

    var bad_w: Io.Writer.Allocating = .init(gpa);
    defer bad_w.deinit();
    try writeJsonEscaped(&bad_w.writer, "ok\xFF\xFE!");
    try std.testing.expect(std.unicode.utf8ValidateSlice(bad_w.writer.buffered()));
    try std.testing.expectEqualStrings("ok\xEF\xBF\xBD\xEF\xBF\xBD!", bad_w.writer.buffered());
}

test "SseSink emits valid JSON SSE chunks across all kinds and intact UTF-8" {
    const gpa = std.testing.allocator;
    var alloc_w: Io.Writer.Allocating = .init(gpa);
    defer alloc_w.deinit();

    // Multi-byte UTF-8 across chunk splits (.chat)
    {
        var sink: SseSink = .{ .w = &alloc_w.writer, .kind = .chat, .model_id = "gemma\"test", .created = 123456 };
        const text = "Привіт🚀";
        try sink.emit(text[0..1]);
        try sink.emit(text[1..5]);
        try sink.emit(text[5..13]);
        try sink.emit(text[13..]);
        try sink.flushPending();

        const out = alloc_w.writer.buffered();
        try std.testing.expect(std.mem.indexOf(u8, out, "\"content\":\"П\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, out, "\"content\":\"🚀\"") != null);
        try std.testing.expect(std.unicode.utf8ValidateSlice(out));

        var it = std.mem.splitSequence(u8, out, "\n\n");
        var count: usize = 0;
        while (it.next()) |line| {
            if (line.len == 0) continue;
            try std.testing.expect(std.mem.startsWith(u8, line, "data: "));
            var p = try std.json.parseFromSlice(std.json.Value, gpa, line[6..], .{});
            defer p.deinit();
            try std.testing.expectEqualStrings("gemma\"test", p.value.object.get("model").?.string);
            try std.testing.expectEqual(@as(i64, 123456), p.value.object.get("created").?.integer);
            count += 1;
        }
        try std.testing.expect(count >= 2);
    }

    // Validate .completions and .responses SSE chunks parse as valid JSON
    for ([_]SseKind{ .completions, .responses }) |kind| {
        var w: Io.Writer.Allocating = .init(gpa);
        defer w.deinit();
        var sink: SseSink = .{ .w = &w.writer, .kind = kind, .req_id = 7, .model_id = "m1", .created = 99 };
        try sink.emit("hello \"world\"");
        try sink.flushPending();
        const out = std.mem.trimEnd(u8, w.writer.buffered(), "\n");
        if (kind == .completions) {
            try std.testing.expect(std.mem.startsWith(u8, out, "data: "));
            var p = try std.json.parseFromSlice(std.json.Value, gpa, out[6..], .{});
            defer p.deinit();
            try std.testing.expectEqualStrings("cmpl-zinfer-7", p.value.object.get("id").?.string);
            try std.testing.expectEqualStrings("hello \"world\"", p.value.object.get("choices").?.array.items[0].object.get("text").?.string);
            try std.testing.expectEqualStrings("m1", p.value.object.get("model").?.string);
        } else {
            try std.testing.expect(std.mem.startsWith(u8, out, "event: response.output_text.delta\ndata: "));
            const data_idx = std.mem.indexOf(u8, out, "data: ").?;
            var p = try std.json.parseFromSlice(std.json.Value, gpa, out[data_idx + 6 ..], .{});
            defer p.deinit();
            try std.testing.expectEqualStrings("response.output_text.delta", p.value.object.get("type").?.string);
        }
    }
}

test "applyRequestOptions, sendHttpError, /v1/responses formatting, and CORS request headers" {
    const gpa = std.testing.allocator;
    const sampler_mod = @import("sampler.zig");

    // 1. parseHttpHeaders parses Access-Control-Request-Headers cleanly
    {
        const raw = "OPTIONS /v1/chat/completions HTTP/1.1\r\nAccess-Control-Request-Headers: Authorization, X-Custom\r\n\r\n";
        const h = try parseHttpHeaders(raw);
        try std.testing.expectEqualStrings("Authorization, X-Custom", raw[h.cors_start..h.cors_end]);
    }

    // 2. sendHttpError returns server_error for 500 and Request Timeout for 408
    {
        var w500: Io.Writer.Allocating = .init(gpa);
        defer w500.deinit();
        try sendHttpError(&w500.writer, 500, "generation failed");
        try std.testing.expect(std.mem.indexOf(u8, w500.writer.buffered(), "\"type\":\"server_error\"") != null);

        var w408: Io.Writer.Allocating = .init(gpa);
        defer w408.deinit();
        try sendHttpError(&w408.writer, 408, "request timeout");
        try std.testing.expect(std.mem.indexOf(u8, w408.writer.buffered(), "408 Request Timeout") != null);
        try std.testing.expect(std.mem.indexOf(u8, w408.writer.buffered(), "\"type\":\"invalid_request_error\"") != null);
    }

    // 3. applyRequestOptions supports n_predict=-1/0, rejects negative max_tokens, preserves unset stops/validator
    {
        var smp = try sampler_mod.Sampler.init(gpa, 16, .{});
        defer smp.deinit(gpa);
        const io = std.testing.io;
        var st: @import("../arch/model.zig").State = undefined;
        const stops = [_][]const u8{"CLI_STOP"};
        var g: gen_mod.Gen = .{
            .gpa = gpa,
            .io = io,
            .st = &st,
            .tok = undefined,
            .smp = &smp,
            .stop_seqs = &stops,
            .json_validator = gen_mod.grammar_mod.JsonValidator.initObjectOnly(),
        };
        defer g.deinit();

        var stop_buf: [gen_mod.max_stop_seqs][]const u8 = undefined;
        var w: Io.Writer.Allocating = .init(gpa);
        defer w.deinit();

        var p_unlim = try std.json.parseFromSlice(std.json.Value, gpa, "{\"n_predict\":-1}", .{});
        defer p_unlim.deinit();
        const opts_unlim = (try applyRequestOptions(&w.writer, p_unlim.value.object, &g, &stop_buf)).?;
        try std.testing.expectEqual(@as(usize, 0), opts_unlim.max_tokens);
        try std.testing.expectEqual(@as(usize, 1), g.stop_seqs.len);
        try std.testing.expectEqualStrings("CLI_STOP", g.stop_seqs[0]);
        try std.testing.expect(g.json_validator != null);

        var p_bad = try std.json.parseFromSlice(std.json.Value, gpa, "{\"max_tokens\":-5}", .{});
        defer p_bad.deinit();
        const opts_bad = try applyRequestOptions(&w.writer, p_bad.value.object, &g, &stop_buf);
        try std.testing.expect(opts_bad == null);
        try std.testing.expect(std.mem.indexOf(u8, w.writer.buffered(), "400 Bad Request") != null);
    }

    // 4. /v1/responses body & SSE lifecycle formatting
    {
        var bw: Io.Writer.Allocating = .init(gpa);
        defer bw.deinit();
        try writeResponsesBody(&bw.writer, 3, 100, "m1", "incomplete", "abc", 4, 5);
        var p = try std.json.parseFromSlice(std.json.Value, gpa, bw.writer.buffered(), .{});
        defer p.deinit();
        try std.testing.expectEqualStrings("resp-zinfer-3", p.value.object.get("id").?.string);
        try std.testing.expectEqualStrings("incomplete", p.value.object.get("status").?.string);
        try std.testing.expectEqualStrings("abc", p.value.object.get("output_text").?.string);
        try std.testing.expectEqualStrings("output_text", p.value.object.get("output").?.array.items[0].object.get("content").?.array.items[0].object.get("type").?.string);

        var sw: Io.Writer.Allocating = .init(gpa);
        defer sw.deinit();
        try writeResponsesStartEvents(&sw.writer, 3);
        try writeResponsesEndEvent(&sw.writer, 3, "incomplete");
        const sse = sw.writer.buffered();
        try std.testing.expect(std.mem.indexOf(u8, sse, "event: response.created\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "event: response.incomplete\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, sse, "[DONE]") == null);
    }

    // 5. Loopback socket timeout via readStreamTimeout returns error.Timeout
    {
        const io = std.testing.io;
        const bind_addr: Io.net.IpAddress = .{ .ip4 = Io.net.Ip4Address.loopback(0) };
        var srv = try bind_addr.listen(io, .{ .reuse_address = true });
        defer srv.deinit(io);
        var client = try srv.socket.address.connect(io, .{ .mode = .stream });
        defer client.close(io);
        var accepted = try srv.accept(io);
        defer accepted.close(io);

        var buf: [64]u8 = undefined;
        const deadline: Io.Timeout = .{ .deadline = .fromNow(io, .{ .raw = .fromMilliseconds(30), .clock = .awake }) };
        try std.testing.expectError(error.Timeout, readStreamTimeout(io, accepted, &buf, deadline));
    }
}

test "extractTextContent and parseStopSeqs handle strings and arrays" {
    const gpa = std.testing.allocator;

    const json_str =
        \\{"stop":["END","STOP","3","4","5","6","7","8","9"],"content":[{"type":"text","text":"Hello "},{"type":"image_url","url":"x"},{"type":"text","text":"world"}]}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json_str, .{});
    defer parsed.deinit();

    var out_text: std.ArrayList(u8) = .empty;
    defer out_text.deinit(gpa);
    try extractTextContent(gpa, parsed.value.object.get("content").?, &out_text);
    try std.testing.expectEqualStrings("Hello world", out_text.items);

    var stop_buf: [gen_mod.max_stop_seqs][]const u8 = undefined;
    const stops = parseStopSeqs(parsed.value.object, &stop_buf);
    try std.testing.expectEqual(gen_mod.max_stop_seqs, stops.len);
    try std.testing.expectEqualStrings("END", stops[0]);
    try std.testing.expectEqualStrings("8", stops[7]);

    var parsed_single = try std.json.parseFromSlice(std.json.Value, gpa, "{\"stop\":\"DONE\",\"content\":\"raw\"}", .{});
    defer parsed_single.deinit();
    out_text.clearRetainingCapacity();
    try extractTextContent(gpa, parsed_single.value.object.get("content").?, &out_text);
    try std.testing.expectEqualStrings("raw", out_text.items);
    const single = parseStopSeqs(parsed_single.value.object, &stop_buf);
    try std.testing.expectEqual(@as(usize, 1), single.len);
    try std.testing.expectEqualStrings("DONE", single[0]);
}

test "appendChatMessages validates message shapes and handleConnection handles HTTP routes & timeout" {
    const gpa = std.testing.allocator;
    const sampler_mod = @import("sampler.zig");

    // 1. appendChatMessages validation
    {
        var w: Io.Writer.Allocating = .init(gpa);
        defer w.deinit();
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(gpa);
        var cw: chat_mod.Writer = .{ .gpa = gpa, .buf = &buf, .tpl = .chatml };
        defer cw.deinit();

        var p_ok = try std.json.parseFromSlice(std.json.Value, gpa, "[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":null},{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"ok\"}]}]", .{});
        defer p_ok.deinit();
        try std.testing.expect(try appendChatMessages(gpa, &w.writer, &cw, p_ok.value.array.items, "messages"));
        try std.testing.expect(buf.items.len > 0);

        for ([_][]const u8{
            "[\"bad\"]",
            "[{\"content\":\"no role\"}]",
            "[{\"role\":\"\",\"content\":\"empty role\"}]",
            "[{\"role\":\"user\"}]",
            "[{\"role\":\"user\",\"content\":123}]",
        }) |bad_json| {
            var ew: Io.Writer.Allocating = .init(gpa);
            defer ew.deinit();
            var pb = try std.json.parseFromSlice(std.json.Value, gpa, bad_json, .{});
            defer pb.deinit();
            try std.testing.expect(!(try appendChatMessages(gpa, &ew.writer, &cw, pb.value.array.items, "messages")));
            try std.testing.expect(std.mem.indexOf(u8, ew.writer.buffered(), "400 Bad Request") != null);
        }
    }

    // 2. handleConnection over local loopback socket pairs (OPTIONS, /health, /props, 404, 400, 408)
    {
        const io = std.testing.io;
        var smp = try sampler_mod.Sampler.init(gpa, 8, .{});
        defer smp.deinit(gpa);
        var vocab_arr = [_][]const u8{ "<|im_start|>", "<|im_end|>", "a" };
        var map: std.StringHashMapUnmanaged(u32) = .empty;
        defer map.deinit(gpa);
        for (vocab_arr, 0..) |v, idx| try map.put(gpa, v, @intCast(idx));
        const tok: Tokenizer = .{
            .kind = .bpe,
            .vocab = &vocab_arr,
            .types = &.{},
            .map = map,
            .piece_off = &.{},
            .piece_buf = &.{},
            .specials = &.{},
            .eog = &.{},
        };
        var model: @import("../arch/model.zig").Model = undefined;
        model.cfg.ctx_train = 512;
        var st: @import("../arch/model.zig").State = undefined;
        st.model = &model;
        st.ctx = 256;
        var g: gen_mod.Gen = .{ .gpa = gpa, .io = io, .st = &st, .tok = &tok, .smp = &smp };
        defer g.deinit();

        const bind_addr: Io.net.IpAddress = .{ .ip4 = Io.net.Ip4Address.loopback(0) };
        var srv = try bind_addr.listen(io, .{ .reuse_address = true });
        defer srv.deinit(io);
        const cfg: ServerConfig = .{ .model_id = "unit-test-model", .timeout_sec = 1 };

        const cases = [_]struct { req: []const u8, expect: []const u8 }{
            .{
                .req = "OPTIONS /v1/models HTTP/1.1\r\nHost: localhost\r\nAccess-Control-Request-Headers: X-Foo, Content-Type\r\n\r\n",
                .expect = "Access-Control-Allow-Headers: X-Foo, Content-Type\r\n",
            },
            .{
                .req = "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n",
                .expect = "{\"status\":\"ok\"}",
            },
            .{
                .req = "GET /props HTTP/1.1\r\nHost: localhost\r\n\r\n",
                .expect = "\"n_ctx\":256",
            },
            .{
                .req = "GET /unknown HTTP/1.1\r\nHost: localhost\r\n\r\n",
                .expect = "404 Not Found",
            },
            .{
                .req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 4\r\n\r\n{bad",
                .expect = "400 Bad Request",
            },
        };

        for (cases) |tc| {
            var client = try srv.socket.address.connect(io, .{ .mode = .stream });
            defer client.close(io);
            var accepted = try srv.accept(io);
            defer accepted.close(io);

            var cw_buf: [512]u8 = undefined;
            var cw = client.writer(io, &cw_buf);
            try cw.interface.writeAll(tc.req);
            try cw.interface.flush();

            try handleConnection(gpa, io, &accepted, &g, cfg);

            var resp_buf: [2048]u8 = undefined;
            var total: usize = 0;
            while (total < resp_buf.len) {
                var bufs = [_][]u8{resp_buf[total..]};
                const n = try client.read(io, &bufs);
                if (n == 0) break;
                total += n;
                if (std.mem.indexOf(u8, resp_buf[0..total], tc.expect) != null) break;
            }
            try std.testing.expect(std.mem.indexOf(u8, resp_buf[0..total], tc.expect) != null);
        }

        // Idle partial-header client receives 408 Request Timeout
        {
            var client = try srv.socket.address.connect(io, .{ .mode = .stream });
            defer client.close(io);
            var accepted = try srv.accept(io);
            defer accepted.close(io);

            var cw_buf: [64]u8 = undefined;
            var cw = client.writer(io, &cw_buf);
            try cw.interface.writeAll("GET /health HTTP/1.1\r\n");
            try cw.interface.flush();

            try handleConnection(gpa, io, &accepted, &g, cfg);

            var resp_buf: [512]u8 = undefined;
            var total: usize = 0;
            while (total < resp_buf.len) {
                var bufs = [_][]u8{resp_buf[total..]};
                const n = try client.read(io, &bufs);
                if (n == 0) break;
                total += n;
                if (std.mem.indexOf(u8, resp_buf[0..total], "408 Request Timeout") != null) break;
            }
            try std.testing.expect(std.mem.indexOf(u8, resp_buf[0..total], "408 Request Timeout") != null);
        }
    }
}
