#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"

compile_matmul() {
    local qt="$1"
    local out="$2"
    glslc -O --target-env=vulkan1.1 -DQUANT_TYPE="$qt" "$DIR/matmul_raw.comp" -o "$DIR/$out"
    spirv-val --target-env vulkan1.1 "$DIR/$out"
}

compile_matmul 0 matmul_f32.spv
compile_matmul 1 matmul_f16.spv
compile_matmul 2 matmul_q8_0.spv
compile_matmul 3 matmul_q4_0.spv
compile_matmul 4 matmul_q5_0.spv
compile_matmul 5 matmul_q4_k.spv
compile_matmul 6 matmul_q6_k.spv

for name in rmsnorm rope silu_gelu_mul add_bias kv_write_f16 attention_f16; do
    glslc -O --target-env=vulkan1.1 "$DIR/$name.comp" -o "$DIR/$name.spv"
    spirv-val --target-env vulkan1.1 "$DIR/$name.spv"
done

echo "All 13 SPIR-V shaders compiled and validated."
