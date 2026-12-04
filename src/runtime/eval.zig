//! Perplexity evaluation (--perplexity) and importance matrix (imatrix) collector.

const std = @import("std");
const imatrix_mod = @import("../core/imatrix.zig");
const model_mod = @import("../arch/model.zig");
const Tokenizer = @import("tokenizer.zig").Tokenizer;
const gen_mod = @import("gen.zig");

const Allocator = std.mem.Allocator;

pub const PerplexityResult = struct {
    ppl: f64,
    std_err: f64,
    n_tokens: usize,
    n_chunks: usize,
    elapsed_ms: f64,
};

fn nllAt(logits: []const f32, target: u32) f64 {
    var max_l: f64 = -std.math.inf(f64);
    for (logits) |v| {
        const vf: f64 = v;
        if (std.math.isFinite(vf) and vf > max_l) max_l = vf;
    }
    var sum_exp: f64 = 0.0;
    for (logits) |v| {
        const vf: f64 = v;
        if (std.math.isFinite(vf)) sum_exp += @exp(vf - max_l);
    }
    const log_z = max_l + @log(@max(sum_exp, 1e-30));
    const t_logit: f64 = logits[target];
    if (!std.math.isFinite(t_logit)) return 30.0;
    return log_z - t_logit;
}

pub fn computePerplexity(
    io: std.Io,
    st: *model_mod.State,
    tokens: []const u32,
    max_chunks: usize,
    verbose: bool,
) !PerplexityResult {
    if (tokens.len < 2) return error.PromptTooShort;
    const saved_prune = st.disable_prune;
    st.disable_prune = true;
    defer st.disable_prune = saved_prune;

    var timer = gen_mod.Timer.start(io);
    const vocab = st.model.cfg.vocab;
    const win = @min(st.ctx, 512);
    const chunk_len = @min(win, tokens.len);
    const stride = @max(1, chunk_len / 2);

    var sum_nll: f64 = 0.0;
    var sum_nll_sq: f64 = 0.0;
    var count: usize = 0;
    var n_chunks: usize = 0;

    var offset: usize = 0;
    while (true) {
        if (max_chunks > 0 and n_chunks >= max_chunks) break;
        const end = @min(offset + chunk_len, tokens.len);
        const chunk = tokens[offset..end];
        if (chunk.len < 2) break;

        st.reset();
        const half = @min(@max(1, chunk.len / 2), chunk.len - 1);
        const l0 = try st.forwardN(chunk[0..half], 1);
        const nll0 = nllAt(l0[0..vocab], chunk[half]);
        sum_nll += nll0;
        sum_nll_sq += nll0 * nll0;
        count += 1;

        var p = half;
        while (p < chunk.len - 1) {
            const step = @min(model_mod.max_spec + 1, chunk.len - 1 - p);
            const lb = try st.forwardN(chunk[p .. p + step], step);
            for (0..step) |k| {
                const nll = nllAt(lb[k * vocab ..][0..vocab], chunk[p + 1 + k]);
                sum_nll += nll;
                sum_nll_sq += nll * nll;
                count += 1;
            }
            p += step;
        }
        n_chunks += 1;
        if (verbose) {
            std.debug.print("  [chunk {d}] running PPL = {d:.4} ({d} scored tokens)\n", .{
                n_chunks,
                @exp(sum_nll / @as(f64, @floatFromInt(count))),
                count,
            });
        }
        if (end >= tokens.len) break;
        offset += stride;
        if (offset + chunk_len > tokens.len and tokens.len > chunk_len) break;
    }

    const n_f: f64 = @floatFromInt(@max(count, 1));
    const mean = sum_nll / n_f;
    const ppl = @exp(mean);
    const var_nll = @max(sum_nll_sq / n_f - mean * mean, 0.0);
    const std_err = ppl * @sqrt(var_nll / n_f);

    return .{
        .ppl = ppl,
        .std_err = std_err,
        .n_tokens = count,
        .n_chunks = n_chunks,
        .elapsed_ms = @as(f64, @floatFromInt(timer.read())) / 1e6,
    };
}

pub const ImatrixOptions = struct {
    model_path: []const u8,
    text_path: []const u8,
    out_path: []const u8,
    ctx: usize = 512,
    chunks: usize = 64,
    threads: usize = 0,
    pin: bool = true,
    verbose: bool = false,
};

pub fn collectImatrix(gpa: Allocator, io: std.Io, opts: ImatrixOptions) !void {
    var timer = gen_mod.Timer.start(io);
    const nth = if (opts.threads > 0) opts.threads else model_mod.defaultThreads(io);
    const pool = try model_mod.Pool.create(gpa, io, nth, opts.pin);
    defer pool.destroy(gpa);

    const model = try model_mod.loadModel(gpa, io, opts.model_path, pool, .{
        .repack = false,
        .prune_vocab = false,
        .gpu_layers = 0,
    });
    defer model.destroy(gpa);

    var tok = try Tokenizer.init(gpa, &model.file);
    defer tok.deinit(gpa);

    const text = try std.Io.Dir.cwd().readFileAlloc(io, opts.text_path, gpa, .limited(64 << 20));
    defer gpa.free(text);
    var tokens: std.ArrayList(u32) = .empty;
    defer tokens.deinit(gpa);
    try tok.encode(gpa, text, true, true, &tokens);
    if (tokens.items.len == 0) return error.EmptyCalibrationText;

    const c = &model.cfg;
    const ctx = @min(@max(opts.ctx, 16), c.ctx_train);
    var st = try model_mod.State.init(gpa, model, pool, ctx, @min(512, ctx), .f16);
    defer st.deinit();
    st.disable_prune = true;

    var collector = try imatrix_mod.ImatrixCollector.initFromFile(gpa, &model.file);
    defer collector.deinit(gpa);
    st.ws.imatrix = &collector;
    defer st.ws.imatrix = null;

    const win = @min(ctx, 512);
    var chunk_idx: usize = 0;
    var offset: usize = 0;
    var processed_toks: usize = 0;

    while (offset < tokens.items.len) {
        if (opts.chunks > 0 and chunk_idx >= opts.chunks) break;
        const end = @min(offset + win, tokens.items.len);
        const chunk = tokens.items[offset..end];
        if (chunk.len == 0) break;

        st.reset();
        const tail = @min(chunk.len, model_mod.max_spec + 1);
        const head_len = chunk.len - tail;
        if (head_len > 0) {
            _ = try st.forwardN(chunk[0..head_len], 0);
        }
        _ = try st.forwardN(chunk[head_len..], tail);

        chunk_idx += 1;
        processed_toks += chunk.len;
        offset = end;
        if (opts.verbose) {
            std.debug.print("  imatrix chunk {d}: {d} tokens processed\n", .{ chunk_idx, processed_toks });
        }
    }

    try collector.data.save(io, opts.out_path);
    const ms = @as(f64, @floatFromInt(timer.read())) / 1e6;
    std.debug.print("imatrix saved to '{s}': {d}/{d} tensors recorded over {d} chunks ({d} tokens, {d:.1} ms)\n", .{
        opts.out_path,
        collector.populatedEntries(),
        collector.data.entryCount(),
        chunk_idx,
        processed_toks,
        ms,
    });
}
