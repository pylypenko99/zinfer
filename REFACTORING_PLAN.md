# План рефакторингу `zinfer`: модульність, дебаг і готовність до GPU

Цей документ визначає скорегований архітектурний план поступової перебудови `zinfer` (`v0.3.0`, Zig `0.17.1`, базова CPU-збірка з `link_libc = false`) за принципом **Strangler Fig**: без переписування рушія з нуля, зі збереженням тестів та швидкодії `tok/s` (AVX2 / AVX-512 / VNNI) на кожному кроці.

**Головне правило:** розвести три змішані шари відповідальності — *опис моделі й форвард*, *CPU-розкладку пам’яті (`x8`, `Act`)* та *виконання ядер / `pool.run`* — без втрати ф’юзованих оптимізацій, описаних у [`ROADMAP.md`](./ROADMAP.md).

---

## Ключові корективи відносно початкового ескізу (`zinfer_gpu.html`)

1. **Інтерфейс `Backend` — на рівні злитих (fused) макро-операцій, а не поодиноких `matmul`.**
   Якщо розбити операції на окремі `matmulQ`/`matmulK`/`matmulV`, CPU втратить продуктивність через зайві бар’єри `pool.run` і повторну роботу з активаціями. Контракт має зберігати:
   - `fusedNorm` (`src/matmul.zig`),
   - мульти-вихідний `MatOut` для Q+K+V+gate за один бар’єр,
   - злитий `ffnWorkerFusedX8` із Predictive Contextual Sparsity,
   - `Act.gatherFrom` та `buildMoEBuckets` (`src/moe.zig`),
   - coarse-to-fine + SIMD softcap (`src/lm_head.zig`).
2. **Першокласна підтримка `truncate` і `shared_kv_layers` у контракті бекенду.**
   Спекулятивне декодування (`src/gen.zig`) покладається на `State.truncate(pos, conv)`, а Gemma 4 використовує спільні KV-слоти (`kv_slot`). Бекенд зобов’язаний забезпечувати дешевий відкат `pos`/`conv_state`, а `--gpu-layers` не може розривати групу шарів зі спільним `kv_slot` між CPU та GPU.
3. **Гібридний `--gpu-layers` через `tagged union` на рівні шару.**
   Статична параметризація `comptime B: type` працює для однорідного прогону (весь CPU або весь `ScalarRef`). Для пошарового offload і fallback рідкісних операцій межею поліморфізму стає `LayerBackend = union(enum) { cpu, vulkan }` із явними бар’єрами `syncToHost` / `syncToDevice`.
4. **Vulkan на Linux і `link_libc = false`.**
   Стандартна CPU-збірка в `build.zig` зберігає `.link_libc = false` і нуль зовнішніх залежностей. На Linux динамічне завантаження `dlopen("libvulkan.so.1")` потребує `libc` (на відміну від `LoadLibraryA` на Windows), тому Vulkan і майбутній ROCm підключаються через опційні прапорці `-Dvulkan=true` / `-Drocm=true` із `.link_libc = true` лише для GPU-збірки.
5. **Вужчий Етап 4 замість повного переписування графа.**
   Структура `Layer` у `src/loader.zig` уже композитна (`mixer: union(enum) { attention, shortconv }`, `ffn: Ffn`, опційні `post_mix_norm`, `post_ffn_norm`, `q_norm`, `k_norm`, `swa`, `inp_gate`, `proj`). Потрібно лише прибрати залишкові перевірки `c.arch == .gemma4` у `src/model.zig` у явні поля `Attention`/`Config` та підготувати третій варіант міксера `.mla`.
6. **Точні межі дерева файлів.**
   `src/tests.zig` залишається кореневою точкою входу тестів, а модулі `attention.zig`, `ffn.zig`, `moe.zig`, `lm_head.zig` і `rope.zig` належать до `src/backend/cpu/`, оскільки містять CPU/SIMD-ядра, а не лише опис архітектури.

---

## Дорожня карта (5 етапів)

### Етап 1. Запобіжники: `ScalarRef`, comptime-трейсер і Bench Gate
- **Збірка:** додати `build_options` у `build.zig` з опцією `-Dtrace=true|false` (за замовчуванням `false` → компілятор вирізає хуки в нуль інструкцій у `ReleaseFast`).
- **Трейсер (`src/trace.zig`):** при `-Dtrace=true` і прапорці `--trace-layer <idx|all>` друкує `min`, `max`, `L2`, кількість `NaN/Inf` і перші 4 значення після `attn_norm`, `qkv`, `rope/kv`, `attn_out`, `ffn_norm`, `ffn_out`, `logits`.
- **Еталон (`src/ref_scalar.zig`, `ScalarRef`):** мінімальний скалярний `f32`-референс для `rmsnorm`, `rope`, деквантування + `matmul` по сирих GGUF-блоках (без `x8` та SIMD) і базової уваги.
- **Тести і базовий замір:** автоматична звірка `CPU SIMD` проти `ScalarRef` у `src/tests.zig` для всіх підтримуваних `GgmlType`, golden-дамп логітів на малих GGUF-моделях і фіксація базових `pp128` / `tg64` / пікової RAM.
- **Критерій готовності:** 100% тестів зелені, нульовий overhead при `-Dtrace=false`, зафіксовано baseline швидкодії.

### Етап 2. Розділення GGUF-дескрипторів і CPU-розкладки пам’яті
- **Новий `RawTensor`:** `{ typ: GgmlType, data: [*]const u8, rows, cols, row_bytes }` без `x8`, без `canRepack()` і без залежності від `repack.zig`.
- **Чистий `loader.zig`:** читає GGUF через `mmap` і повертає `ModelDesc` (конфіг, метадані шарів, сирі `RawTensor`, таблиці частот), не викликаючи `repack.zig` і `pool.zig`.
- **Підготовка ваг на боці бекенду:**
  - `CpuWeights.prepare(desc, pool, opts)` виконує матеріалізацію, `x8`-репакінг і побудову `output_coarse` для `lm_head.zig`;
  - `ScalarRef` працює напряму з `ModelDesc` без копій ваг;
  - майбутній Vulkan-бекенд вантажить сирі блоки у `VkBuffer`.
- **Критерій готовності:** жодного імпорту `repack.zig` у `loader.zig` та `model.zig`; споживання RAM і `tok/s` на CPU без змін.

### Етап 3. Ф’юзований інтерфейс `Backend`, `Workspace` і поділ на пакети
- **Контракт `backend/iface.zig`:** злиті макро-операції (`fusedNorm`, `matmulBatch`, `prepKvAndQ`, `attend`, `shortConv`, `ffnDense`, `ffnMoE`, `lmHead`) + керування станом (`reset`, `truncate`, `snapshotConv`, `syncToHost`, `syncToDevice`).
- **Перенесення стану:** буфери активацій `Act` (включно з лінивими `q8k`/`q8b`), `q`/`k`/`v`, `k_cache`/`v_cache`, `conv_state` і `Pool` переходять у `Backend.Workspace` (`CpuBackend` для CPU).
- **Структуризація `src/`:** поділ плаского каталогу на 4 шари з односторонніми імпортами `runtime → arch → backend → core` (плюс кореневий `src/tests.zig`).
- **Критерій готовності:** `arch/model.zig` не імпортує `pool.zig`, `repack.zig`, `quant.zig`; диференційний тест `CPU SIMD == ScalarRef` і bench gate проходять без регресій.

### Етап 4. Дочистка архітектурних прапорців і готовність до MLA
- **Прибрати залишки `cfg.arch == .gemma4` з `model.zig`:**
  - `Attention.v_norm: bool` (замість перевірки архітектури для `rmsnorm(vq, ...)`),
  - явні поля `n_rot_swa` та `ntk_dim` у конфігу/шарі (обчислюються один раз при завантаженні),
  - вибір імені вихідної нормалізації (`token_embd_norm.weight` vs `output_norm.weight`) у таблиці мапінгу `loader.zig`.
- **Підготовка DeepSeek MLA:** додати варіант `.mla` до `Layer.mixer` на базі вже наявних у `attention.zig` примітивів `mlaSplitKv` та `mlaScore` без змін у циклах Gemma/Llama/LFM.
- **Критерій готовності:** у `arch/model.zig` нуль перевірок `cfg.arch == ...`; усі тести архітектур зелені.

### Етап 5. Опційний GPU-бекенд (`backend/vulkan/`) і гібридний `--gpu-layers`
- **Опція збірки:** `-Dvulkan=true` у `build.zig` (вмикає `.link_libc = true` на Linux для `libvulkan.so.1`; на Windows — `vulkan-1.dll`).
- **SPIR-V MVP:** прекомпільовані шейдери через `@embedFile` для `rmsnorm`, `rope`, `Q4_K`/`Q6_K`/`Q8_0` GEMV/GEMM, `f16`/`q8_0` KV-cache attention, `silu_mul`/`gelu_mul`.
- **Гібридний планувальник:**
  - `LayerBackend = union(enum) { cpu, vulkan }` на рівні шару;
  - атомарне призначення груп шарів зі спільним `kv_slot` (Gemma 4 `shared_kv_layers`) на один пристрій;
  - автоматичний fallback непідтримуваних операцій (наприклад, `q2_k` KV-кеш з FWHT) на CPU через явний `syncToHost` / `syncToDevice`;
  - дешевий `truncate(pos)` для спекулятивного декодування (відкат індексу в GPU-метаданих без копіювання VRAM).
- **Критерій готовності:** пошаровий трейс `Vulkan == CPU SIMD` збігається в межах `f16/f32` допуску; `--gpu-layers` і спекулятивне декодування працюють стабільно.

---

## Цільова структура `src/`

Односторонній граф залежностей: **`runtime → arch → backend → core`**.

| Каталог | Файли | Зона відповідальності та межа імпортів |
| :--- | :--- | :--- |
| `src/tests.zig` | `tests.zig` | Коренева точка входу для `zig build test` (зберігає існуючу конфігурацію тестування). |
| `src/core/` | `gguf.zig`, `config.zig`, `platform.zig`, `tensor.zig` (новий), `trace.zig` (новий) | Формат GGUF, `RawTensor`, `mmap`, системні виклики ОС, `comptime`-хуки трейсингу. Нуль залежностей від бекендів. |
| `src/backend/` | `iface.zig` (новий), `cpu/` (`matmul.zig`, `quant.zig`, `repack.zig`, `kv_quant.zig`, `pool.zig`, `attention.zig`, `ffn.zig`, `moe.zig`, `lm_head.zig`, `rope.zig`), `ref/scalar.zig` (новий), `vulkan/` (Етап 5) | Уся математика, `x8`-розкладка, KV-cache тайлинг, багатопоточність і SPIR-V/ROCm ядра. Жодного знання про токенайзер, чат чи HTTP. |
| `src/arch/` | `loader.zig`, `model.zig` | Побудова `ModelDesc` з GGUF, композиція шарів (`Attention` / `ShortConv` / `MLA`, `Ffn`) та оркестрація форварду без прив’язки до SIMD/`pool.zig`. |
| `src/runtime/` | `gen.zig`, `sampler.zig`, `tokenizer.zig`, `chat.zig`, `grammar.zig`, `server.zig`, `main.zig` | Цикл генерації, спекулятивне декодування, семплінг, граматики, HTTP-сервер і CLI. |

---

## Правила збереження швидкодії в Zig та контракт `Backend`

| Потенційне вузьке місце | Чого уникати | Рішення в `zinfer` |
| :--- | :--- | :--- |
| Диспетчеризація бекенду | Віртуальний виклик усередині циклу по рядках чи головах | `comptime B: type` для однорідного CPU/`ScalarRef` прогону; `LayerBackend = union(enum)` один раз на шар у гібридному режимі |
| Розбиття ф’юзованих ядер | Окремі виклики Q, K, V або окремі gate/up у FFN | Макро-операції рівня `matmulBatch([]const MatOut)` та `ffnDense` / `ffnMoE` із збереженням Contextual Sparsity |
| Ліниве квантування `Act` (`q8k`/`q8b`) | Повторне квантування одного й того ж вхідного вектора | Кешування `have_q8k`/`have_q8b` і буферів `Act` усередині `CpuBackend.Workspace` |
| `x8`-репакінг і вирівнювання | Геттери з перевіркою формату в гарячому внутрішньому циклі | Типізовані `CpuTensor` усередині `backend/cpu/`; ядра бачать вирівняні `[*]align(64) const u8` напряму |
| Дебаг-трейсинг і перевірки NaN | Рановий `if (trace)` у кожному циклі | `comptime trace_enabled: bool` через `build_options` — у `ReleaseFast` вихідний код чистий |

### Базовий контракт макро-операцій (`backend/iface.zig`)

- `fusedNorm(ws, dst_act, src_x, w, eps, kind)`
- `matmulBatch(ws, outs, act)`
- `prepKvAndQ(ws, attn, nt, pos0)` / `attend(ws, attn, nt, pos0, dst, accumulate)`
- `shortConv(ws, conv, nt, dst, accumulate)`
- `ffnDense(ws, ffn, ffn_norm, post_norm, nt)`
- `ffnMoE(ws, moe, ffn_norm, post_norm, nt)`
- `lmHead(ws, nt, logits_out)`
- `reset()`, `truncate(pos, conv_snapshot)`, `snapshotConv()`, `syncToHost(buf)`, `syncToDevice(buf)`
