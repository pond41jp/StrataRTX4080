# RTX 4080 (16 GB) Multimodal & Long-Context Agent Optimizations

This document describes the purpose, architecture changes, recommended settings, and hardware measurements of the **StrataRTX4080** fork ([pond41jp/StrataRTX4080](https://github.com/pond41jp/StrataRTX4080)), based on [Niko1221/Strata](https://github.com/Niko1221/Strata) `0.2.23` (engine `0.1.70`).

---

## Fork Purpose / 本フォークの趣旨

**English:**
StrataRTX4080 optimizes Strata (`strata-inkling` CUDA backend and Terminal controls) for **16 GB NVIDIA GeForce RTX 4080 (`sm_89`, Ada Lovelace)** systems running long-context multimodal coding agents (such as OpenCode with browser screenshot verification and `Inkling-2-Mini SQ-15` at 128K context). Upstream defaults forced Vision onto the CPU below 24 GB VRAM, invalidated the KV cache whenever images entered conversation history, recomputed 40K–60K tokens from scratch when agents pruned mid-history tool outputs, and left the 16 GB VRAM budget vulnerable to Windows WDDM paging or PCIe KV spills. This fork resolves all four bottlenecks without degrading model accuracy.

**日本語（趣旨）:**
本リポジトリ（**StrataRTX4080**）は、**NVIDIA GeForce RTX 4080（16 GB VRAM / Ada Lovelace `sm_89`）** 環境において、画像検証（スクリーンショット）を伴う長文コーディングエージェント（OpenCode ＋ `Inkling-2-Mini SQ-15` 128Kコンテキスト等）を最高速度かつ高品質で動作させることを目的とした [Strata](https://github.com/Niko1221/Strata) の最適化フォークです。
標準版で発生していた「24 GB未満でのGPU Vision制限」「履歴内の画像混入によるKVキャッシュ全滅」「エージェントの途中履歴整理（Pruning / Compaction）による数分間のゼロ再計算」「16 GB環境でのWindows WDDMメモリ退避・PCIe KVスピル」の4つのボトルネックを解消しています。

---

## Summary of Changes / 主な変更点

### 1. GPU Vision Enabled & Kept Resident on < 24 GB GPUs (24 GB制限解除とGPU Vision常駐化)
- **Files:** `engine/src/inkling2/ink_vision_policy.h`, `engine/src/inkling2/cuda/ink_cuda_backend.cu`, `terminal/strata_control/vision_reader.py`, `terminal/setup.py`
- Lowered the default GPU Vision threshold (`kVisionGpuMinGiB` / `GPU_MIN_VRAM_GB`) from `23.5` GiB to `0.0` GiB so 16 GB RTX 4080 cards use the CUDA BF16 Tensor Core Vision encoder (`0.1–0.5 s` per image instead of several seconds on CPU), while preserving automatic fallback to CPU if VRAM allocation fails.
- Changed `kVisionIdleSecondsDefault` / `ELASTIC_IDLE_S_DEFAULT` from `120` s to `0` (never unload while serving) and aligned `vit_elastic_` with `vit_idle_s_ > 0.0`. Because `strata-inkling` already holds back `1,025 MiB` from the expert pool when GPU Vision is planned, keeping the `606 MiB` Vision weights resident costs zero extra expert capacity and eliminates repeated `1.2–2.1 s` reload stalls.

### 2. Content-Hashed Multimodal KV Prefix Cache & ViT Skip (画像混入時のKVキャッシュ維持とViT再計算省略)
- **Files:** `engine/src/inkling2/ink_vision.h`, `engine/src/inkling2/ink_serve.h`
- Replaced raw token-ID prefix matching (`int32_t`, where every image patch was identical placeholder `200054`) with collision-free 64-bit keys (`uint64_t`):
  - `text_token_key(id)` for text tokens.
  - `image_token_key(content_hash, grid_h, grid_w, patch_idx)` using a 64-bit FNV-1a hash of the raw image file bytes, spatial grid dimensions, and patch index.
- In `prepare_req()`, images whose expanded token range `[img_start, img_end)` falls within the reused KV prefix (`img_end <= reuse`) skip ViT encoding completely while still emitting `IMG` metadata lines for protocol compatibility.

### 3. 4-Point Rolling Milestone KV Checkpoints (段階KVチェックポイントによる途中編集・Compaction高速復帰)
- **Files:** `engine/src/inkling2/ink_backend.h`, `engine/src/inkling2/cuda/ink_cuda_backend.cu`, `engine/src/inkling2/ink_serve.h`
- Added up to `kMaxMilestoneCkpts = 4` automatic intermediate checkpoints per slot in pinned host RAM (**0 MiB extra VRAM**, ~`164 MiB` host RAM per checkpoint for 48-visit ShortConv + 40 SWA-1024 KV rings; the 8 global-attention KV visits are append-only in VRAM and reused in place):
  - Slot 0: `pos = 4096` (system prompt + tool definitions anchor)
  - Slot 1: `pos = 8192` (initial user instructions + reference screenshot anchor; survives agent `compaction`)
  - Slots 2 & 3: rolling odd/even multiples of `16384` (`16K / 48K / 80K / 112K` and `32K / 64K / 96K`)
- When an agent prunes an old tool output mid-prompt or compacts conversation history, `prepare_req()` restores the highest matching milestone boundary instead of falling back to `reuse = 0`. Verified 100% bit-identical to cold evaluation under `STRATA_INK_EXACT=1`.

### 4. `COMPACT_HYBRID` + Explicit `--vram-experts-gb` Cap for 16 GB Ada GPUs (`COMPACT_HYBRID` と明示VRAM上限の併用)
- **File:** `engine/src/inkling2/cuda/ink_runner.cuh`
- Updated `do_compact_vram` so `COMPACT_HYBRID` remains active even when an explicit `--vram-experts-gb` cap is passed.
- With `COMPACT=1`, `COMPACT_HYBRID=1`, `COMPACT_XCODE=0`, and `COMPACT_KV=0`, the BF16 token embedding (`883 MiB`) moves to mapped pinned host RAM and BF16 attention/unembed weights use `Q8_ROW`, shrinking the dense trunk from **`2.07 GB` to `1.07 GB` (`1,024 MiB` VRAM saved)** without lossy expert transcoding or lossy KV quantization.
- On a 16 GB RTX 4080, pairing this freed `1,024 MiB` with `--vram-experts-gb 8.35 --chunk 2048 --draft off`, `TC_ATTN=1`, and `DENSE_OPT=1`:
  - Keeps **all 131,072 Global KV tokens on-demand in VRAM** (avoiding the 48K+ PCIe host-KV offload cliff where `--draft on` drops decode to `3.9–7.6 tok/s`).
  - Places **2,267 / 3,072** 3x-loop-weighted experts in VRAM.
  - Leaves **`2,153 MiB` free VRAM after startup (`1,547 MiB` free even after `606 MiB` GPU Vision is resident)**, staying safely above Windows 11 WDDM's ~`1,500 MiB` paging threshold even while running OpenCode and WebGL 3D browser previews concurrently.

---

## Quick Start (RTX 4080 16 GB + Inkling-2-Mini SQ-15 128K)

### Launch via `strata launch`

```powershell
strata launch --family inkling-2-mini --model sq-15 --context 128k --kv k8v8 --vision gpu --drafting off --tune skip `
  --set chunk=2048 --set vision-idle-s=0 --set vram-experts-gb=8.35 `
  --set STRATA_INK_SM120_ROW=4080 --set STRATA_INK_SM120=1 `
  --set STRATA_INK_SM120_COMPACT=1 --set STRATA_INK_SM120_COMPACT_HYBRID=1 `
  --set STRATA_INK_SM120_COMPACT_XCODE=0 --set STRATA_INK_SM120_COMPACT_KV=0 `
  --set STRATA_INK_SM120_TC_ATTN=1 --set STRATA_INK_SM120_DENSE_OPT=1 `
  --set STRATA_INK_SM120_PLD=0 --set STRATA_INK_SM120_CORE_GRAPH=0 `
  --save-preset "SQ-15 128K"
```

Once saved, start anytime with:

```powershell
strata launch --preset "SQ-15 128K"
```

### Build `strata-inkling` from Source on Windows (MSVC 2022 + CUDA 12.8+ / 13.x)

```powershell
cmake -S engine/src/inkling2 -B build-inkling -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CUDA_ARCHITECTURES=89 `
  -DCMAKE_POLICY_DEFAULT_CMP0141=NEW `
  -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded
cmake --build build-inkling --target strata-inkling -j8
```

---

## Measured Results / 実測ベンチマーク

### Controlled 48K Multimodal-Resident Benchmark

> **Measured on:** NVIDIA GeForce RTX 4080 16 GB (`sm_89`), Windows 11, 64 GB RAM, `Inkling-2-Mini-SQ-15.strata` + `Inkling-2-Mini-Vision-v2.strata` (`606 MiB` GPU Vision weights loaded and resident in VRAM), `--max-context 131072 --kv k8v8`, Strata engine `0.1.70` (local CUDA 12.8 build on CUDA 13 driver), 47,973-token prompt + 160-token decode.

| Configuration | Short Chat (`T=0.6`) | Short Code (`T=0`) | 48K Prefill | 48K Decode (`T=0`) | 48K Decode (`T=0.6`) | Free VRAM (after Vision) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`vram=8.14`, `chunk=512`, `draft=off`, BF16 trunk) | `45.7 tok/s` | `36.6 tok/s` | `542 tok/s` (`88.5 s`) | `33.4 tok/s` | `45.1 tok/s` | `880 MiB` |
| **Optimized (`COMPACT_HYBRID`, `vram=8.35`, `chunk=2048`, `TC_ATTN=1`)** | **`48.2 tok/s`** | **`35.6 tok/s`** | **`1,780 tok/s` (`27.0 s`)** | **`42.2 tok/s`** | **`54.7 tok/s`** | **`1,547 MiB`** |

### Milestone KV Checkpoint & ViT Skip Verification (20K Multimodal Prompt)

> **Measured on:** Same RTX 4080 16 GB system, 20,034-token prompt containing a `240x240` image at token `5,000`, `STRATA_INK_EXACT=1`.

| Scenario | Reused KV Prefix | Prefill Time | Speedup vs Cold | Greedy Token Match vs Cold |
| --- | ---: | ---: | ---: | --- |
| Cold evaluation (saves `4096`, `8192`, `16384` + end ckpt) | `0` | `16,532 ms` | `1.0x` | Reference |
| Mid-prompt mutation at token `18,000` (simulating tool output pruning) | **`16,384`** (ViT skipped) | **`3,370 ms`** | **`4.9x`** | **32/32 bit-identical (`100%`)** |
| History compaction rewrite at token `9,000` | **`8,192`** (ViT skipped) | **`933 ms`** | **`6.9x`** | **32/32 bit-identical (`100%`)** |

### End-to-End OpenCode 3D Voxel Diorama Agent Runs (with Live Browser Screenshots & WebGL)

> **Measured on:** Same RTX 4080 16 GB system running OpenCode (`build` agent) + live browser WebGL rendering + JPEG screenshot verification against `Inkling-2-Mini SQ-15` (`128K` context).

| Metric | Initial (`VoxelText2`, before image KV fix) | Step 1 (`VoxelText4`, image KV fix only) | **Final (`VoxelText5`, full optimization)** |
| --- | --- | --- | --- |
| **KV Cache Hit Rate** | `0%` after first screenshot (3–5 min stall every turn) | `94.41%` (`6,330,754` read) | **`95.87%` (`1,386,965` read)** |
| **`cache.read == 0` Full Recomputations (after Turn 1)** | Every turn after image | `5` times (`927 s` / `15.5 min` lost) | **`0` times (`0 s` lost)** |
| **Mid-Prompt Pruning Recovery (~45K–47K ctx)** | Full recompute | `cache.read: 0` -> `357.3 s` stall (Turn #130) | **`cache.read: 32,768` -> `60.6 s` (Turn #25, ~5 min saved)** |
| **Mean TTFT (Response Start Latency)** | `> 180 s` after image | `13.94 s` (max `367.5 s`) | **`4.31 s` (median `2.17 s`, max `60.6 s`)** |
| **True Decode Speed (`0K–20K` ctx)** | — | `39.5 tok/s` | **`46.4 tok/s`** (peak `47.6 tok/s` over 8,716 tokens) |
| **True Decode Speed (`35K–50K` ctx)** | — | `27.5 tok/s` | **`35.6 tok/s` (+29.5%)** |
| **True Decode Speed (`50K–54K` ctx)** | — | `26.3 tok/s` | **`33.3 tok/s` (+26.6%, up to `40.8 tok/s`)** |
| **GPU Vision Unload/Reload Cycles** | CPU only | `10` cycles (`120 s` timeout) | **`0` cycles (loaded once in `0.80 s`, resident)** |

---

## Operations & Troubleshooting Notes / 運用・トラブルシューティング

### 1. Preventing Official Auto-Updates from Overwriting Local `StrataMod` Builds
- **Cause:** `shape_engine.py` (`update_one()` / `_prune()` with `KEEP_VERSIONS = 2`) compares installed engine versions numerically and prunes older folders without checking `pinned` status. When an official release has a higher version (e.g., `0.1.73 > 0.1.70`), the updater downloads it and deletes the local `0.1.70-windows-x86_64-cuda-local` folder.
- **Fix:** Install the rebuilt local engine under a higher version tag such as `0.99.71-windows-x86_64-cuda-local` and activate it with `strata components use 0.99.71`. Because `0.99.71` sorts newer than `0.1.x` / `0.2.x` releases, startup update checks return `current` without downloading or pruning the local build.

### 2. Changing the Listen Port & OpenCode Endpoint
- The launch preset (`%APPDATA%\Strata\launch-presets\sq-15-128k.json`) controls `"port"` (e.g. `8080` instead of `47831`).
- Verify with `strata launch --preset "SQ-15 128K" --plan` and ensure OpenCode's provider `baseURL` in `~/.config/opencode/opencode.jsonc` matches (`http://127.0.0.1:8080/v1`).

### 3. Long-Context Stability in OpenCode (128K Window & Compaction)
- **Do not expand past `128K` (`131072`):** On 16 GB VRAM (`k8v8`), tokens beyond ~75K already spill to host RAM, and letting uncompacted history grow above ~100K–118K degrades attention and triggers repetitive tool-call loops.
- **Enable auto-compaction with explicit `limit.context`:** In `~/.config/opencode/opencode.jsonc`, keep `"compaction": { "auto": true, "buffer": 60548 }` and ensure every active model entry defines `"limit": { "context": 131072, "output": 16384 }` so auto-compaction triggers around ~70K tokens instead of stalling near 118K. For milestone handoffs, start a fresh session from `handoff.md`.
