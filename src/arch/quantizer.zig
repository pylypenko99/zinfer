//! End-to-end streaming GGUF v3 model quantizer with PMM, imatrix, and QuaRot FWHT.

const std = @import("std");
const gguf = @import("../core/gguf.zig");
const gguf_writer = @import("../core/gguf_writer.zig");
const imatrix_mod = @import("../core/imatrix.zig");
const config_mod = @import("../core/config.zig");
const quant = @import("../backend/cpu/quant.zig");
const quantize = @import("../backend/cpu/quantize.zig");
const pool_mod = @import("../backend/cpu/pool.zig");
const loader = @import("loader.zig");

const Allocator = std.mem.Allocator;

pub const Options = struct {
    in_path: []const u8,
    out_path: []const u8,
    preset: quantize.Preset,
    imatrix_path: ?[]const u8 = null,
    fwht: bool = false,
    use_pmm: bool = true,
    threads: usize = 0,
    verbose: bool = false,
};

pub const Stats = struct {
    n_tensors: usize,
    in_bytes: u64,
    out_bytes: u64,
    avg_rel_rmse: f64,
    fwht_applied: bool,
    fwht_block: usize,
    imatrix_matched: usize,
    elapsed_ms: f64,
};

const Role = enum {
    token_embd,
    output,
    output_norm,
    attn_norm,
    ffn_norm,
    read_residual_attn, // attn_q, attn_k, attn_v, attn_gate -> fold attn_norm + FWHT rows
    read_residual_ffn, // ffn_gate, ffn_up -> fold ffn_norm + FWHT rows
    write_residual, // attn_output.weight, ffn_down.weight -> FWHT cols
    write_residual_bias, // attn_output.bias, ffn_down.bias -> FWHT rows
    other,
};

const TensorPlan = struct {
    name: []const u8,
    src_info: ?gguf.TensorInfo, // null only for synthetic untied output.weight
    src_offset: u64,
    dims: [4]u64,
    n_dims: u32,
    dst_type: gguf.GgmlType,
    out_bytes: usize,
    role: Role,
    layer_idx: usize,
};

/// Offline QuaRot residual-stream FWHT is algebraically exact when every block
/// uses plain RMSNorm + attention + dense FFN without post-norms, PLE, or scalars.
pub fn canApplyFwht(desc: *const loader.ModelDesc) ?usize {
    const c = &desc.cfg;
    const block = quantize.fwhtBlockSize(c.dim);
    if (block < 32 or c.n_embd_per_layer > 0) return null;
    for (desc.layers) |*L| {
        if (L.post_mix_norm != null or L.post_ffn_norm != null or L.inp_gate != null or L.proj != null or L.layer_output_scale != null) {
            return null;
        }
        if (L.mixer != .attention or L.ffn != .dense) return null;
        if (L.mixer.attention.gate != null) {
            // Supported as read_residual_attn; ok.
        }
    }
    return block;
}

fn classifyTensor(name: []const u8, out_norm_name: []const u8) struct { role: Role, layer: usize } {
    if (std.mem.eql(u8, name, "token_embd.weight")) return .{ .role = .token_embd, .layer = 0 };
    if (std.mem.eql(u8, name, "output.weight")) return .{ .role = .output, .layer = 0 };
    if (std.mem.eql(u8, name, out_norm_name)) return .{ .role = .output_norm, .layer = 0 };

    if (std.mem.startsWith(u8, name, "blk.")) {
        const rest0 = name[4..];
        if (std.mem.indexOfScalar(u8, rest0, '.')) |dot| {
            const il = std.fmt.parseInt(usize, rest0[0..dot], 10) catch return .{ .role = .other, .layer = 0 };
            const suf = rest0[dot + 1 ..];
            if (std.mem.eql(u8, suf, "attn_norm.weight")) return .{ .role = .attn_norm, .layer = il };
            if (std.mem.eql(u8, suf, "ffn_norm.weight")) return .{ .role = .ffn_norm, .layer = il };
            if (std.mem.eql(u8, suf, "attn_q.weight") or
                std.mem.eql(u8, suf, "attn_k.weight") or
                std.mem.eql(u8, suf, "attn_v.weight") or
                std.mem.eql(u8, suf, "attn_gate.weight"))
            {
                return .{ .role = .read_residual_attn, .layer = il };
            }
            if (std.mem.eql(u8, suf, "ffn_gate.weight") or
                std.mem.eql(u8, suf, "ffn_up.weight"))
            {
                return .{ .role = .read_residual_ffn, .layer = il };
            }
            if (std.mem.eql(u8, suf, "attn_output.weight") or
                std.mem.eql(u8, suf, "ffn_down.weight"))
            {
                return .{ .role = .write_residual, .layer = il };
            }
            if (std.mem.eql(u8, suf, "attn_output.bias") or
                std.mem.eql(u8, suf, "ffn_down.bias"))
            {
                return .{ .role = .write_residual_bias, .layer = il };
            }
        }
    }
    return .{ .role = .other, .layer = 0 };
}

fn tensorOutBytes(typ: gguf.GgmlType, dims: [4]u64, n_dims: u32) !usize {
    var nelems: usize = 1;
    for (0..n_dims) |d| {
        const dim_val = std.math.cast(usize, dims[d]) orelse return error.InvalidGguf;
        nelems = std.math.mul(usize, nelems, dim_val) catch return error.InvalidGguf;
    }
    const cols = std.math.cast(usize, dims[0]) orelse return error.InvalidGguf;
    const rb = typ.rowBytes(cols) orelse blk: {
        // Fallback when 1D/small tensor isn't block-aligned (kept as f32/f16)
        const l = typ.layout() orelse return error.UnsupportedTensorType;
        if (nelems % l.block != 0) return error.BadTensorShape;
        break :blk (nelems / l.block) * l.bytes;
    };
    if (cols > 0 and nelems % cols == 0) {
        return std.math.mul(usize, nelems / cols, rb) catch error.InvalidGguf;
    }
    return error.BadTensorShape;
}

pub fn quantizeModel(gpa: Allocator, io: std.Io, opts: Options) !Stats {
    var t0: std.Io.Timestamp = .now(io, .awake);

    const desc = try loader.ModelDesc.open(gpa, io, opts.in_path);
    defer desc.destroy(gpa);

    var imatrix_opt: ?imatrix_mod.ImatrixData = if (opts.imatrix_path) |p|
        try imatrix_mod.ImatrixData.load(gpa, io, p)
    else
        null;
    defer if (imatrix_opt) |*im| im.deinit(gpa);

    var fwht_block: usize = 0;
    var fwht_applied = false;
    if (opts.fwht) {
        if (canApplyFwht(desc)) |b| {
            fwht_block = b;
            fwht_applied = true;
        } else {
            std.debug.print("warning: --fwht requested, but model has post-norms, PLE, short-conv, or non-power-of-2 dim ({d}); continuing without FWHT\n", .{desc.cfg.dim});
        }
    }

    const raw_align = desc.file.getUint("general.alignment") orelse 32;
    const alignment = std.math.cast(usize, raw_align) orelse return error.InvalidGguf;

    // Collect and sort original tensors by file offset for deterministic output.
    const n_orig = desc.file.tensors.count();
    const has_explicit_out = desc.file.tensors.contains("output.weight");
    const need_synthetic_out = fwht_applied and !has_explicit_out;
    const total_tensors = n_orig + @as(usize, @intFromBool(need_synthetic_out));

    var plans = try gpa.alloc(TensorPlan, total_tensors);
    defer gpa.free(plans);
    var specs = try gpa.alloc(gguf_writer.TensorSpec, total_tensors);
    defer gpa.free(specs);

    {
        var idx: usize = 0;
        var it = desc.file.tensors.valueIterator();
        while (it.next()) |ti| {
            const cls = classifyTensor(ti.name, desc.cfg.out_norm_name);
            var dst_type = quantize.chooseTensorType(opts.preset, ti.name, ti.*, desc.cfg.n_layers);
            // Residual bias vectors when rotated must stay f32 precision.
            if (fwht_applied and (cls.role == .attn_norm or cls.role == .ffn_norm or cls.role == .output_norm or cls.role == .write_residual_bias)) {
                dst_type = .f32;
            }
            const out_bytes = try tensorOutBytes(dst_type, ti.dims, ti.n_dims);
            plans[idx] = .{
                .name = ti.name,
                .src_info = ti.*,
                .src_offset = ti.offset,
                .dims = ti.dims,
                .n_dims = ti.n_dims,
                .dst_type = dst_type,
                .out_bytes = out_bytes,
                .role = cls.role,
                .layer_idx = cls.layer,
            };
            idx += 1;
        }
        std.mem.sort(TensorPlan, plans[0..n_orig], {}, struct {
            fn lt(_: void, a: TensorPlan, b: TensorPlan) bool {
                return a.src_offset < b.src_offset;
            }
        }.lt);

        if (need_synthetic_out) {
            const emb_ti = desc.file.tensors.get("token_embd.weight").?;
            const out_type = quantize.chooseTensorType(opts.preset, "output.weight", emb_ti, desc.cfg.n_layers);
            const out_bytes = try tensorOutBytes(out_type, emb_ti.dims, emb_ti.n_dims);
            plans[n_orig] = .{
                .name = "output.weight",
                .src_info = null,
                .src_offset = std.math.maxInt(u64),
                .dims = emb_ti.dims,
                .n_dims = emb_ti.n_dims,
                .dst_type = out_type,
                .out_bytes = out_bytes,
                .role = .output,
                .layer_idx = 0,
            };
        }
    }

    for (plans, 0..) |p, i| {
        specs[i] = .{
            .name = p.name,
            .dims = p.dims,
            .n_dims = p.n_dims,
            .typ = p.dst_type,
            .nbytes = p.out_bytes,
        };
    }

    const raw_kvs = try gguf_writer.scanRawKvs(gpa, desc.file.map);
    defer gpa.free(raw_kvs);

    const overrides = [_]gguf_writer.KvOverride{
        .{ .key = "general.file_type", .val = .{ .u32 = opts.preset.fileType() } },
        .{ .key = "general.quantization_version", .val = .{ .u32 = 2 } },
        .{ .key = "zinfer.quantizer", .val = .{ .string = "pmm-fwht" } },
        .{ .key = "zinfer.quantizer.pmm", .val = .{ .boolean = opts.use_pmm } },
        .{ .key = "zinfer.quantizer.fwht", .val = .{ .boolean = fwht_applied } },
        .{ .key = "zinfer.quantizer.imatrix", .val = .{ .boolean = imatrix_opt != null } },
    };

    const out_file = try std.Io.Dir.cwd().createFile(io, opts.out_path, .{});
    defer out_file.close(io);
    var io_buf: [64 * 1024]u8 = undefined;
    var fwriter = out_file.writer(io, &io_buf);
    const w = &fwriter.interface;

    try gguf_writer.Writer.writeHeaderAndTable(w, raw_kvs, &overrides, specs, alignment);

    const n_threads = if (opts.threads > 0) opts.threads else pool_mod.defaultThreads(io);
    const pool = try pool_mod.Pool.create(gpa, io, n_threads, true);
    defer pool.destroy(gpa);

    // Determine largest buffer widths needed for streaming.
    var max_cols: usize = desc.cfg.dim;
    for (plans) |p| {
        const cols = std.math.cast(usize, p.dims[0]) orelse 1;
        if (cols > max_cols) max_cols = cols;
    }
    const imp_raw = try gpa.alloc(f32, max_cols);
    defer gpa.free(imp_raw);
    const imp_smooth = try gpa.alloc(f32, max_cols);
    defer gpa.free(imp_smooth);
    const tmp_deq = try gpa.alloc(f32, max_cols);
    defer gpa.free(tmp_deq);

    var rmse_sum: f64 = 0.0;
    var rmse_count: usize = 0;
    var imatrix_matched: usize = 0;
    var out_bytes_total: u64 = 0;

    const chunk_rows_cap: usize = 2048;

    for (plans) |p| {
        const src_ti = p.src_info orelse desc.file.tensors.get("token_embd.weight").?;
        const cols = std.math.cast(usize, p.dims[0]) orelse return error.InvalidGguf;
        const rows = if (p.n_dims >= 2)
            std.math.cast(usize, p.dims[1]) orelse return error.InvalidGguf
        else
            1;
        const extra_slices: usize = if (p.n_dims >= 3) blk: {
            var k: usize = 1;
            for (2..p.n_dims) |d| k *= @intCast(p.dims[d]);
            break :blk k;
        } else 1;
        const total_rows = rows * extra_slices;

        // Fast path: 1D unit-folded RMSNorm when FWHT is active.
        if (fwht_applied and (p.role == .attn_norm or p.role == .ffn_norm or p.role == .output_norm)) {
            for (0..cols) |_| {
                try w.writeInt(u32, @bitCast(@as(f32, 1.0)), .little);
            }
            try gguf_writer.Writer.finishTensorPadding(w, p.out_bytes, alignment);
            out_bytes_total += p.out_bytes;
            continue;
        }

        const need_row_fwht = fwht_applied and (p.role == .token_embd or
            p.role == .output or
            p.role == .read_residual_attn or
            p.role == .read_residual_ffn or
            p.role == .write_residual_bias);
        const need_col_fwht = fwht_applied and p.role == .write_residual;
        const need_norm_fold = fwht_applied and (p.role == .read_residual_attn or p.role == .read_residual_ffn or p.role == .output);

        // Zero-copy pass-through when type and representation stay unchanged.
        if (!need_row_fwht and !need_col_fwht and !need_norm_fold and p.dst_type == src_ti.typ) {
            try gguf_writer.Writer.writePaddedTensor(w, src_ti.data[0..p.out_bytes], alignment);
            out_bytes_total += p.out_bytes;
            continue;
        }

        const src_row_bytes = src_ti.typ.rowBytes(cols) orelse blk: {
            if (src_ti.typ == .f32) break :blk cols * 4;
            if (src_ti.typ == .f16 or src_ti.typ == .bf16) break :blk cols * 2;
            return error.UnsupportedTensorType;
        };
        const dst_row_bytes = p.dst_type.rowBytes(cols) orelse blk: {
            if (p.dst_type == .f32) break :blk cols * 4;
            return error.UnsupportedTensorType;
        };

        // Lookup optional importance weights (tied output falls back to token_embd).
        var imp_slice: ?[]const f32 = null;
        if (imatrix_opt) |*im| {
            const ok = im.getImportance(p.name, imp_raw[0..cols]) or
                (std.mem.eql(u8, p.name, "output.weight") and im.getImportance("token_embd.weight", imp_raw[0..cols]));
            if (ok) {
                imatrix_matched += 1;
                if (fwht_applied and (p.role == .read_residual_attn or p.role == .read_residual_ffn or p.role == .output)) {
                    const norm_w: ?[]const f32 = switch (p.role) {
                        .read_residual_attn => desc.layers[p.layer_idx].attn_norm,
                        .read_residual_ffn => desc.layers[p.layer_idx].ffn_norm,
                        .output => desc.out_norm,
                        else => null,
                    };
                    quantize.smoothImatrixForFwht(imp_raw[0..cols], imp_smooth[0..cols], norm_w, false, fwht_block);
                    imp_slice = imp_smooth[0..cols];
                } else {
                    imp_slice = imp_raw[0..cols];
                }
            }
        }

        if (need_col_fwht) {
            // Full matrix needed for column-wise FWHT along rows == dim.
            const fmat = try gpa.alloc(f32, total_rows * cols);
            defer gpa.free(fmat);
            for (0..total_rows) |r| {
                quant.dequantRow(src_ti.typ, src_ti.data.ptr + r * src_row_bytes, fmat[r * cols ..][0..cols]);
            }
            for (0..extra_slices) |es| {
                quantize.applyFwhtCols(fmat[es * rows * cols ..][0 .. rows * cols], rows, cols, fwht_block);
            }
            const qbuf = try gpa.alloc(u8, total_rows * dst_row_bytes);
            defer gpa.free(qbuf);
            quantize.quantizeMatrixParallel(pool, p.dst_type, fmat, total_rows, cols, imp_slice, qbuf, opts.use_pmm);

            if (p.n_dims >= 2) {
                const rmse = quantize.relativeRmse(p.dst_type, fmat, qbuf, cols, tmp_deq[0..cols]);
                rmse_sum += rmse;
                rmse_count += 1;
                if (opts.verbose) {
                    std.debug.print("  {s: <34} {s: >6} -> {s: >6} rel_rmse={d:.5} (fwht_col)\n", .{ p.name, @tagName(src_ti.typ), @tagName(p.dst_type), rmse });
                }
            }
            try gguf_writer.Writer.writePaddedTensor(w, qbuf, alignment);
            out_bytes_total += p.out_bytes;
            continue;
        }

        // Streaming row-chunked quantization (and optional norm fold + FWHT rows).
        const batch_rows = @min(total_rows, chunk_rows_cap);
        const fchunk = try gpa.alloc(f32, batch_rows * cols);
        defer gpa.free(fchunk);
        const qchunk = try gpa.alloc(u8, batch_rows * dst_row_bytes);
        defer gpa.free(qchunk);

        var r0: usize = 0;
        var tensor_err2: f64 = 0.0;
        var tensor_ref2: f64 = 0.0;
        while (r0 < total_rows) {
            const cur = @min(batch_rows, total_rows - r0);
            const fview = fchunk[0 .. cur * cols];
            const qview = qchunk[0 .. cur * dst_row_bytes];

            for (0..cur) |i| {
                const r = r0 + i;
                quant.dequantRow(src_ti.typ, src_ti.data.ptr + r * src_row_bytes, fview[i * cols ..][0..cols]);
            }

            if (need_norm_fold) {
                const norm_w: []const f32 = switch (p.role) {
                    .read_residual_attn => desc.layers[p.layer_idx].attn_norm,
                    .read_residual_ffn => desc.layers[p.layer_idx].ffn_norm,
                    .output => desc.out_norm,
                    else => unreachable,
                };
                quantize.foldNormIntoRows(fview, cur, cols, norm_w, false);
            }
            if (need_row_fwht) {
                quantize.applyFwhtRows(fview, cur, cols, fwht_block);
            }

            quantize.quantizeMatrixParallel(pool, p.dst_type, fview, cur, cols, imp_slice, qview, opts.use_pmm);
            try w.writeAll(qview);

            // Sample error from first chunk (or full small tensors) for RMSE summary.
            if (p.n_dims >= 2 and r0 == 0) {
                const eval_rows = @min(cur, 256);
                for (0..eval_rows) |er| {
                    quant.dequantRow(p.dst_type, qview.ptr + er * dst_row_bytes, tmp_deq[0..cols]);
                    const srow = fview[er * cols ..][0..cols];
                    for (srow, tmp_deq[0..cols]) |sv, dv| {
                        const sf: f64 = sv;
                        const df: f64 = sf - @as(f64, dv);
                        tensor_err2 += df * df;
                        tensor_ref2 += sf * sf;
                    }
                }
            }
            r0 += cur;
        }
        try gguf_writer.Writer.finishTensorPadding(w, p.out_bytes, alignment);
        out_bytes_total += p.out_bytes;

        if (p.n_dims >= 2 and tensor_ref2 > 1e-18) {
            const rmse = @sqrt(tensor_err2 / tensor_ref2);
            rmse_sum += rmse;
            rmse_count += 1;
            if (opts.verbose) {
                std.debug.print("  {s: <34} {s: >6} -> {s: >6} rel_rmse={d:.5}{s}\n", .{
                    p.name,
                    @tagName(src_ti.typ),
                    @tagName(p.dst_type),
                    rmse,
                    if (imp_slice != null) " [imatrix]" else "",
                });
            }
        }
    }

    try w.flush();

    return .{
        .n_tensors = plans.len,
        .in_bytes = @intCast(desc.file.map.len),
        .out_bytes = out_bytes_total,
        .avg_rel_rmse = if (rmse_count > 0) rmse_sum / @as(f64, @floatFromInt(rmse_count)) else 0.0,
        .fwht_applied = fwht_applied,
        .fwht_block = fwht_block,
        .imatrix_matched = imatrix_matched,
        .elapsed_ms = @as(f64, @floatFromInt(t0.untilNow(io, .awake).nanoseconds)) / 1e6,
    };
}
