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
const platform = @import("platform.zig");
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

fn parseHttpHeaders(headers: []const u8) error{ BadRequest, PayloadTooLarge, NotImplemented }!usize {
    var line_it = std.mem.splitScalar(u8, headers, '\n');
    _ = line_it.next(); // request line
    var seen_cl: ?usize = null;
    while (line_it.next()) |raw_line| {
        const line = if (raw_line.len > 0 and raw_line[raw_line.len - 1] == '\r')
            raw_line[0 .. raw_line.len - 1]
        else
            raw_line;
        if (line.len == 0) continue;
        if (line.len >= 18 and std.ascii.eqlIgnoreCase(line[0..18], "transfer-encoding:")) {
            return error.NotImplemented;
        }
        if (line.len >= 15 and std.ascii.eqlIgnoreCase(line[0..15], "content-length:")) {
            const val_str = std.mem.trim(u8, line[15..], " \t");
            if (val_str.len == 0) return error.BadRequest;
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
    return seen_cl orelse 0;
}

pub fn run(
    gpa: std.mem.Allocator,
    io: Io,
    g: *gen_mod.Gen,
    cfg: ServerConfig,
) !void {
    const addr = try Io.net.IpAddress.parseIp4(cfg.host, cfg.port);
    var listener = try addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);

    std.debug.print(
        \\  zinfer HTTP server listening on http://{s}:{d}
        \\  endpoints:
        \\    POST /v1/chat/completions  (OpenAI-compatible)
        \\    POST /v1/completions       (OpenAI Completions API)
        \\    POST /v1/responses         (OpenAI Responses API)
        \\    GET  /v1/models            (Models list)
        \\    GET  /props                (llama.cpp server properties)
        \\    GET  /health               (Health check)
        \\
    , .{ cfg.host, cfg.port });

    while (true) {
        var stream = listener.accept(io) catch |err| {
            std.debug.print("accept error: {s}\n", .{@errorName(err)});
            continue;
        };
        defer stream.close(io);
        platform.setSocketTimeouts(stream.socket.handle, cfg.timeout_sec, cfg.timeout_sec);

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
    var bufs = [_][]u8{&temp_buf};
    var content_len: ?usize = null;
    var body_start: ?usize = null;

    while (true) {
        const n = try stream.read(io, &bufs);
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
                content_len = parseHttpHeaders(req_list.items[0..bs]) catch |e| switch (e) {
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
            } else if (req_list.items.len > max_header_bytes) {
                try sendHttpError(&writer.interface, 431, "request headers too large");
                return;
            }
        }

        if (body_start) |bs| {
            const cl = content_len orelse 0;
            const body_received = req_list.items.len - bs;
            if (body_received > max_body_bytes) {
                try sendHttpError(&writer.interface, 413, "request body too large");
                return;
            }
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
        try writer.interface.writeAll(
            "HTTP/1.1 204 No Content\r\n" ++
                "Access-Control-Allow-Origin: *\r\n" ++
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
                "Access-Control-Allow-Headers: *\r\n" ++
                "Connection: close\r\n\r\n",
        );
        try writer.interface.flush();
        return;
    }

    // 1. GET /v1/models or /models
    if (std.mem.eql(u8, method, "GET") and (std.mem.eql(u8, path, "/v1/models") or std.mem.eql(u8, path, "/models"))) {
        const json_prefix = "{\"object\":\"list\",\"data\":[{\"id\":\"";
        var body_alloc: Io.Writer.Allocating = .init(gpa);
        defer body_alloc.deinit();
        try body_alloc.writer.writeAll(json_prefix);
        try writeJsonEscaped(&body_alloc.writer, cfg.model_id);
        try body_alloc.writer.print("\",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"zinfer\",\"meta\":{{\"n_ctx\":{d},\"n_ctx_train\":{d}}}}}]}}", .{ g.st.ctx, g.st.model.cfg.ctx_train });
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

    // 4. POST /v1/completions or /completions
    if (std.mem.eql(u8, method, "POST") and (std.mem.eql(u8, path, "/v1/completions") or std.mem.eql(u8, path, "/completions"))) {
        const body = req[bs .. bs + cl];
        try handleTextCompletion(gpa, &writer.interface, body, g);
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

        try handleChatCompletion(gpa, &writer.interface, body, g, cfg, is_responses_api);
        return;
    }

    // Unknown endpoint
    try sendHttpError(&writer.interface, 404, "endpoint not found");
}

fn sendHttpError(w: *Io.Writer, status_code: u16, message: []const u8) !void {
    const status_text = switch (status_code) {
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        422 => "Unprocessable Entity",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        else => "Error",
    };
    var body_buf: [1024]u8 = undefined;
    var body_w: Io.Writer = .fixed(&body_buf);
    try body_w.writeAll("{\"error\":{\"message\":\"");
    try writeJsonEscaped(&body_w, message);
    try body_w.print("\",\"type\":\"invalid_request_error\",\"code\":{d}}}}}\n", .{status_code});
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
    for (str) |c| {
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
    }
}

const SseKind = enum { chat, responses, completions };

/// Gen.run sink streaming each token as one SSE delta event.
/// Delegates incomplete UTF-8 buffering to `gen_mod.Utf8StreamBuf`.
const SseSink = struct {
    w: *Io.Writer,
    kind: SseKind,
    utf8: gen_mod.Utf8StreamBuf = .{},

    pub fn emit(s: *SseSink, bytes: []const u8) !void {
        try s.utf8.feed(bytes, s, emitChunk);
    }

    pub fn flushPending(s: *SseSink) !void {
        try s.utf8.flush(s, emitChunk);
    }

    fn emitChunk(s: *SseSink, bytes: []const u8) !void {
        if (bytes.len == 0) return;
        const prefix = switch (s.kind) {
            .responses => "data: {\"type\":\"response.output_text.delta\",\"delta\":\"",
            .chat => "data: {\"id\":\"chatcmpl-zinfer\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"",
            .completions => "data: {\"id\":\"cmpl-zinfer\",\"object\":\"text_completion\",\"choices\":[{\"index\":0,\"text\":\"",
        };
        const suffix = switch (s.kind) {
            .responses => "\"}\n\n",
            .chat, .completions => "\"},\"finish_reason\":null}]}\n\n",
        };
        try s.w.writeAll(prefix);
        try writeJsonEscaped(s.w, bytes);
        try s.w.writeAll(suffix);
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

    var max_tokens: usize = 1024;
    if (obj.get("max_tokens")) |mt| {
        if (mt == .integer and mt.integer > 0) {
            if (std.math.cast(usize, mt.integer)) |v| max_tokens = v;
        }
    } else if (obj.get("max_output_tokens")) |mt| {
        if (mt == .integer and mt.integer > 0) {
            if (std.math.cast(usize, mt.integer)) |v| max_tokens = v;
        }
    }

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
    if (obj.get("seed")) |sd| {
        if (sd == .integer and sd.integer >= 0) g.smp.rng = .init(@intCast(sd.integer));
    }

    g.stop_seqs = parseStopSeqs(obj, stop_buf);

    g.json_validator = null;
    if (obj.get("response_format")) |rf| {
        if (rf == .object) {
            if (rf.object.get("type")) |t_val| {
                if (t_val == .string) {
                    if (std.mem.eql(u8, t_val.string, "json_object")) {
                        g.json_validator = gen_mod.grammar_mod.JsonValidator.initObjectOnly();
                    } else if (std.mem.eql(u8, t_val.string, "json_any")) {
                        g.json_validator = gen_mod.grammar_mod.JsonValidator.initAny();
                    } else if (std.mem.eql(u8, t_val.string, "json_schema")) {
                        try sendHttpError(w, 400, "custom json_schema is not supported; use response_format: {\"type\": \"json_object\"} or \"json_any\"");
                        return null;
                    }
                }
            }
        }
    }

    return .{ .stream = stream_mode, .max_tokens = max_tokens };
}

fn runEndpoint(
    gpa: std.mem.Allocator,
    w: *Io.Writer,
    g: *gen_mod.Gen,
    prompt_text: []const u8,
    opts: RequestOpts,
    kind: SseKind,
) !void {
    const tok = g.tok;
    var tokens: std.ArrayList(u32) = .empty;
    defer tokens.deinit(gpa);
    try tok.encode(gpa, prompt_text, true, true, &tokens);

    if (tokens.items.len == 0) {
        try sendHttpError(w, 400, "prompt produced no tokens");
        return;
    }

    if (tokens.items.len >= g.st.ctx) {
        try sendHttpError(w, 400, "prompt exceeds model context length");
        return;
    }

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
            .responses => {
                try w.writeAll("data: {\"type\":\"response.output_item.added\",\"item\":{\"type\":\"message\",\"role\":\"assistant\",\"content\":[]}}\n\n");
                try w.writeAll("data: {\"type\":\"response.content_part.added\",\"part\":{\"type\":\"text\",\"text\":\"\"}}\n\n");
            },
            .chat => {
                try w.writeAll("data: {\"id\":\"chatcmpl-zinfer\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n");
            },
            .completions => {},
        }
        try w.flush();

        var sink: SseSink = .{ .w = w, .kind = kind };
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

        switch (kind) {
            .responses => try w.writeAll("data: {\"type\":\"response.completed\"}\n\n"),
            .chat => try w.print("data: {{\"id\":\"chatcmpl-zinfer\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}]}}\n\n", .{finish_reason}),
            .completions => try w.print("data: {{\"id\":\"cmpl-zinfer\",\"object\":\"text_completion\",\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"{s}\"}}]}}\n\n", .{finish_reason}),
        }
        try w.writeAll("data: [DONE]\n\n");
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
        switch (kind) {
            .responses => {
                try resp_alloc.writer.writeAll(
                    "{\"id\":\"resp-zinfer\",\"object\":\"response\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"text\",\"text\":\"",
                );
                try writeJsonEscaped(&resp_alloc.writer, resp_text.items);
                try resp_alloc.writer.writeAll("\"}]}],\"usage\":{\"input_tokens\":");
                try resp_alloc.writer.print(
                    "{d},\"output_tokens\":{d},\"total_tokens\":{d}}}}}",
                    .{ tokens.items.len, g.stats.n_gen, tokens.items.len + g.stats.n_gen },
                );
            },
            .chat => {
                try resp_alloc.writer.writeAll(
                    "{\"id\":\"chatcmpl-zinfer\",\"object\":\"chat.completion\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"",
                );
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
                try resp_alloc.writer.writeAll(
                    "{\"id\":\"cmpl-zinfer\",\"object\":\"text_completion\",\"choices\":[{\"index\":0,\"text\":\"",
                );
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
    const orig_draft_k = g.draft_k;
    defer g.draft_k = orig_draft_k;
    const orig_rng = g.smp.rng;
    defer g.smp.rng = orig_rng;
    defer g.json_validator = null;
    defer g.stop_seqs = &.{};

    var stop_buf: [gen_mod.max_stop_seqs][]const u8 = undefined;
    const opts = (try applyRequestOptions(w, root.object, g, &stop_buf)) orelse return;

    const prompt_val = root.object.get("prompt") orelse {
        try sendHttpError(w, 400, "missing required field 'prompt'");
        return;
    };
    if (prompt_val != .string) {
        try sendHttpError(w, 400, "field 'prompt' must be a string");
        return;
    }
    try runEndpoint(gpa, w, g, prompt_val.string, opts, .completions);
}

fn handleChatCompletion(
    gpa: std.mem.Allocator,
    w: *Io.Writer,
    body: []const u8,
    g: *gen_mod.Gen,
    cfg: ServerConfig,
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
    const orig_draft_k = g.draft_k;
    defer g.draft_k = orig_draft_k;
    const orig_rng = g.smp.rng;
    defer g.smp.rng = orig_rng;
    defer g.json_validator = null;
    defer g.stop_seqs = &.{};

    var stop_buf: [gen_mod.max_stop_seqs][]const u8 = undefined;
    const opts = (try applyRequestOptions(w, root.object, g, &stop_buf)) orelse return;

    var prompt_text: std.ArrayList(u8) = .empty;
    defer prompt_text.deinit(gpa);

    var chat: chat_mod.Writer = .{ .gpa = gpa, .buf = &prompt_text, .tpl = .detect(tok) };
    defer chat.deinit();
    try chat.begin();

    if (root.object.get("messages")) |msgs_val| {
        if (msgs_val != .array) {
            try sendHttpError(w, 400, "field 'messages' must be an array");
            return;
        }
        if (msgs_val.array.items.len == 0) {
            try sendHttpError(w, 400, "field 'messages' must not be empty");
            return;
        }
        var text_buf: std.ArrayList(u8) = .empty;
        defer text_buf.deinit(gpa);
        for (msgs_val.array.items) |item| {
            if (item != .object) continue;
            const role_val = item.object.get("role") orelse continue;
            const content_val = item.object.get("content") orelse continue;
            if (role_val != .string) continue;

            text_buf.clearRetainingCapacity();
            try extractTextContent(gpa, content_val, &text_buf);
            try chat.turn(role_val.string, text_buf.items);
        }
    } else if (root.object.get("input")) |inp_val| {
        if (inp_val == .string) {
            try chat.turn("user", inp_val.string);
        } else if (inp_val == .array) {
            var text_buf: std.ArrayList(u8) = .empty;
            defer text_buf.deinit(gpa);
            for (inp_val.array.items) |item| {
                if (item != .object) continue;
                const role_val = item.object.get("role") orelse continue;
                const content_val = item.object.get("content") orelse continue;
                if (role_val != .string) continue;

                text_buf.clearRetainingCapacity();
                try extractTextContent(gpa, content_val, &text_buf);
                try chat.turn(role_val.string, text_buf.items);
            }
        } else {
            try sendHttpError(w, 400, "field 'input' must be a string or an array");
            return;
        }
    } else {
        try sendHttpError(w, 400, "missing required field 'messages' or 'input'");
        return;
    }
    try chat.assistantHeader(chat_mod.hasThinkSwitch(tok, g.st.model.file.getString("tokenizer.chat_template")), cfg.no_think);

    try runEndpoint(gpa, w, g, prompt_text.items, opts, if (is_responses_api) .responses else .chat);
}

test "parseHttpHeaders validates Content-Length and Transfer-Encoding" {
    try std.testing.expectEqual(@as(usize, 42), try parseHttpHeaders("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 42\r\n\r\n"));
    try std.testing.expectEqual(@as(usize, 42), try parseHttpHeaders("POST /x HTTP/1.1\r\nContent-Length: 42\r\nContent-Length: 42\r\n\r\n"));
    try std.testing.expectEqual(@as(usize, 0), try parseHttpHeaders("GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n"));

    try std.testing.expectError(error.PayloadTooLarge, parseHttpHeaders("POST /x HTTP/1.1\r\nContent-Length: 18446744073709551615\r\n\r\n"));
    try std.testing.expectError(error.PayloadTooLarge, parseHttpHeaders("POST /x HTTP/1.1\r\nContent-Length: 16777217\r\n\r\n"));
    try std.testing.expectError(error.BadRequest, parseHttpHeaders("POST /x HTTP/1.1\r\nContent-Length: abc\r\n\r\n"));
    try std.testing.expectError(error.BadRequest, parseHttpHeaders("POST /x HTTP/1.1\r\nContent-Length: \r\n\r\n"));
    try std.testing.expectError(error.BadRequest, parseHttpHeaders("POST /x HTTP/1.1\r\nContent-Length: 10\r\nContent-Length: 20\r\n\r\n"));
    try std.testing.expectError(error.NotImplemented, parseHttpHeaders("POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"));
}

test "writeJsonEscaped escapes quotes, backslashes, and control characters" {
    const gpa = std.testing.allocator;
    var alloc_w: Io.Writer.Allocating = .init(gpa);
    defer alloc_w.deinit();

    try writeJsonEscaped(&alloc_w.writer, "a\"b\\c\n\r\t\x08\x0c\x01");
    try std.testing.expectEqualStrings("a\\\"b\\\\c\\n\\r\\t\\b\\f\\u0001", alloc_w.writer.buffered());
}

test "SseSink emits intact multi-byte UTF-8 across chunk splits" {
    const gpa = std.testing.allocator;
    var alloc_w: Io.Writer.Allocating = .init(gpa);
    defer alloc_w.deinit();

    var sink: SseSink = .{ .w = &alloc_w.writer, .kind = .chat };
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
