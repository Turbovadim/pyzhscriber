# Parakeet inference performance

November 15, 2026. Baseline: `1669514` (engine `6c7304e`). Measured with `parakeet-ultra-Q8_0.gguf` on native Metal, fresh session per recording, default threads and timestamps, using `examples/model_bench.rs` and `scripts/compare-bench.py`.

## Changes

1. **Few-row matmul kernel for encoder inputs up to 48 frames.** Metal's few-row MMA kernel handled at most 16 activation rows; above that it switched to `mul_mm`, which costs about three times as much for these Q8_0 weights at dictation lengths (96 chained 1024x4096 matmuls: 3.3 ms at 16 rows, 9.7 ms at 17). Encoder time doubled at about 1.3 s of audio. A new opt-in mul_mat hint, `GGML_HINT_SRC1_FEW_ROWS`, lets the MMA kernel tile up to 48 rows; beyond that `mul_mm` wins again. Only the Parakeet encoder graph sets the hint, so every other family keeps its kernel selection.
2. **Q8_0 decoder weights stay Q8_0.** The predictor LSTM, joint projections and embedding were dequantized to fp32 at load: about 72 MB of copies, all read on every decoder step. Q8_0 weights now stay Q8_0, and a NEON kernel multiplies them by the fp32 activations directly. Unlike ggml's Q8_0 matmul, it does not quantize the activations, so only the summation order changes. The embedding is dequantized one row per step. Other weight types keep the fp32 path.
3. **Fused decoder steps.** Each LSTM layer step (both gate matvecs, bias, activations and cell update) is one custom op split by hidden unit, and the joint network is two ops instead of six. The fused ops reuse ggml-cpu's activation definitions and operation order.
4. **Batched token confidences.** The TDT entropy confidence over all 8,193 logits ran serially for every emitted token. Tokens now queue their logits and are scored up to 64 at a time on the decoder pool with the same function. All 5,644 confidences on the 300-clip manifest are bit-identical to the unbatched code.

Shared code touched: `ggml/include/ggml.h` (the new hint value) and `ggml-metal-common.cpp` (the row limit when the hint is set). Every other backend compares the hint field only with `GGML_HINT_SRC0_IS_HADAMARD`, so the new value is inert there. No conformer, mel, session or Rust code changed.

## Results

Other agents shared the machine, so runs of whole manifests drifted by up to 2.5x within minutes. The headline numbers therefore interleave finely: the 300-clip manifest is split into 30 chunks of 10 clips, each run with a warmup clip that is excluded, in baseline/candidate/candidate/baseline order per chunk. Each clip's latency is the mean of its two runs per build. The second pass reversed the order.

| parakeet-ultra, 300 clips | Baseline | Candidate |
| --- | ---: | ---: |
| Median latency, pass 1 | 33.81 ms | 25.65 ms (-24.1%) |
| p90 latency, pass 1 | 72.90 ms | 62.20 ms (-14.7%) |
| Median latency, pass 2 | 47.49 ms | 35.64 ms (-24.9%) |
| p90 latency, pass 2 | 85.71 ms | 73.21 ms (-14.6%) |
| Clips faster, pass 1 / pass 2 | | 291/300, 270/300 |
| Median encoder, pass 1 | 24.17 ms | 19.83 ms |
| Median decoder, pass 1 | 6.14 ms | 3.29 ms |
| Median model load, pass 1 | 69.2 ms | 60.5 ms |

parakeet-unified-en-0.6b, the default English route (same code, RNN-T head), with `--language en` as the app passes it: median 34.38 ms to 29.06 ms (-15.5%), p90 70.13 ms to 64.75 ms (-7.7%), faster on 288/300 clips.

Encoder compute by encoder length (frames are 80 ms; same build pair, `TRANSCRIBE_PERF_DEBUG=all`):

| Frames | Baseline median | Candidate median |
| --- | ---: | ---: |
| up to 15 | 9.4 ms | 8.1 ms |
| 16 to 24 | 22.0 ms | 13.4 ms |
| 25 to 32 | 22.9 ms | 15.0 ms |
| 33 to 40 | 23.0 ms | 18.6 ms |
| 41 to 48 | 24.8 ms | 20.1 ms |
| above 48 | unchanged | unchanged |

Decoder, same 60 clips, runs taken back to back: median decode 5.94 ms to 3.05 ms; predictor 221 to 117 microseconds per emitted token; joint 132 to 85 microseconds per iteration; confidence 31.4 to 10.0 ms in total.

Memory, 300-clip manifest with external 50 ms `proc_pid_rusage` sampling over 10 runs per build: peak physical footprint 279 to 291 MiB before, 184 to 211 MiB after. Footprint right after load fell from about 222 MiB to 127 MiB.

## Output agreement

The decoder changes (2 to 4) produce identical text, language and segments on all 965 clips of an every-third-recording manifest, for both parakeet-ultra and unified-en.

The encoder kernel change is not bit-exact. `mul_mm` rounds activations to f16; the MMA kernel keeps them in f32, as baseline already did for inputs of 16 frames or fewer. Results:

| Set | parakeet-ultra | unified-en |
| --- | ---: | ---: |
| 300-clip manifest | 300/300 identical | 300/300 identical |
| 965 clips | 958/965 identical | 962/965 identical |

The 10 differing clips are all about 14 to 34 frames long, mostly single-word changes on ambiguous or code-switched words. As a higher-precision reference, the F32 parakeet-ultra model ran on the CPU backend (fp32 matmuls, fp32 attention K/V). On the 7 differing parakeet-ultra clips the baseline had 5 word edits against that reference and the candidate 1. On 200 random other clips both had 6 edits. With the unified-en F32 model the 3 differing clips tied (1 edit each; on the clip that differs only in timing, the baseline matched the reference) and 200 random clips tied at 3 edits. The local recordings have no verified transcripts, so this shows agreement with a more precise computation, not WER. If exact output parity matters more than the speedup, drop commit `63e01b4`; the decoder commits do not depend on it.

Other families on the shared ggml change, baseline against candidate: Whisper large-v3-turbo and Qwen3-ASR 1.7B 60/60 identical; GigaAM v3 E2E-CTC (default Russian route) 300/300 identical, including token timestamps.

## Not done

- `mul_mm` above 48 rows is latency bound: few threadgroups, each looping over all of K. A two-way K split measured 18% faster on the 1024x4096 matmuls. A split-K tensor kernel would help clips longer than 4 s and p90.
- Session setup costs about 1.7 ms per recording: graph splitting (0.95 ms, mostly Metal's concurrency reordering) and buffer allocation. Fresh sessions per dictation repeat it.
- The first recording compiles about 28 Metal pipelines (about 18 ms). The app preloads models off the critical path, so an opt-in warmup at preload would hide that.
- The decoder still creates its thread pool per decode call (about 0.35 ms).
