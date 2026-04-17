# Valhalla Enhancements for High-Performance Numeric Workloads

## Summary

This work enhances Project Valhalla's flat value class arrays for SIMD-intensive
numeric workloads, using [whisper4j](https://github.com/sparrowlogic/whisper4j)
(a pure Java Whisper speech-to-text engine) as the benchmark application.

**Result: 9,475ms / 21.5x RTF** — 18.1% faster than Corretto 26 for end-to-end
Whisper transcription on Apple M2 Max.

## Branches

| Branch | Base | Description |
|--------|------|-------------|
| `valhalla-flat-array-alignment` | `lworld` | Foundation: SIMD infra, ValueArrayOps API, benchmarks |
| `valhalla-bulk-value-ops` | above | FFM MemorySegment bridge for flat arrays |
| `valhalla-c2-value-intrinsics` | above | SIMD alignment fix, C2 intrinsic registration |

## Changes by Area

### 1. SIMD-Aligned Flat Array Allocation (11 files)

Primitive-only value classes (no oop fields) now get SIMD-aligned flat arrays.
Element 0 starts at a boundary matching the payload's natural SIMD width:
- `Float2` (8B) → 8-byte aligned
- `Float4` (16B) → 16-byte aligned (NEON/SSE)
- `Float8` (32B) → 32-byte aligned (AVX2)

The alignment is capped at 64 bytes (AVX-512/AVX10 ZMM width). See the
[Intel AVX10 v3.0 whitepaper](https://cdrdv2.intel.com/v1/dl/getContent/784343)
for the rationale on 512-bit everywhere.

**Key fix:** `flatArrayOopDesc::value_offset()` and `object_size()` were using
the static `arrayOopDesc::base_offset_in_bytes(T_FLAT_ELEMENT)` = 16 instead of
the layout helper's header size. This caused element addressing to disagree
between reads and writes when SIMD padding increased the header beyond 16 bytes.

Files changed:
- `inlineKlass.hpp/.cpp` — `is_primitive_only()`, `simd_alignment()`
- `flatArrayKlass.cpp` — `array_layout_helper()` SIMD padding
- `flatArrayOop.hpp` — `object_size()` uses layout helper
- `flatArrayOop.inline.hpp` — `base()`, `value_offset()` use layout helper
- `ciFlatArray.cpp` — CI layer uses `layout_helper_header_size(lh)`
- `graphKit.cpp`, `type.cpp`, `macro.cpp`, `arraycopynode.cpp` — C2 compiler
- `macroAssembler_aarch64.cpp`, `macroAssembler_x86.cpp` — runtime assemblers
- `deoptimization.cpp` — deopt frame reconstruction
- `globals.hpp` — `VectorizeFlatArrays` diagnostic flag

### 2. ValueArrayOps Bulk API

`jdk.internal.value.ValueArrayOps` provides `zip()`, `map()`, `reduce()` with
`@IntrinsicCandidate` for future C2 vectorized lowering. Pure Java fallback
implementations work today; the intrinsic registration in `vmIntrinsics.hpp`
enables C2 to inline the Java code more aggressively.

### 3. FFM MemorySegment Bridge for Flat Arrays

`HeapMemorySegmentImpl.OfFlatArray` — a new sealed subclass that backs a
`MemorySegment` with a flat value class array's element data. Enables zero-copy
interop with `FloatVector.fromMemorySegment()` and Panama FFM downcall handles.

Safety guarantees:
- `Math.multiplyExact` for overflow protection
- `Objects.requireNonNull` for null safety
- `isFlatArray()` type check
- `AbstractMemorySegmentImpl.checkBounds()` on every access
- Automatic scope tied to array GC reachability

### 4. JMH Benchmarks

`test/micro/org/openjdk/bench/valhalla/numeric/`:
- `NumericBase.java` — Float2/Float4/Float8 value classes
- `DotProductBench.java` — float[] vs flat array dot product
- `ElementWiseAddBench.java` — element-wise addition
- `ReduceBench.java` — sum reduction
- `StridedAccessBench.java` — single-field, all-fields, interleaved patterns

### 5. jtreg Tests

- `FlatArrayAlignmentTest.java` — SIMD alignment verification
- `ValueArrayOpsTest.java` — zip/map/reduce correctness across Float2/Float4/Float8
- `FlatArrayMemorySegmentTest.java` — bounds safety, stride patterns, SIMD widths

## Benchmark Results

physicsworks.wav (203s audio), base.en model, beam=1, Apple M2 Max:

| Platform | Time | RTF | vs Corretto 26 |
|----------|------|-----|----------------|
| Corretto 26 (no preview) | 11,571ms | 17.6x | baseline |
| Corretto 26 + Vector API | 11,824ms | 17.2x | ~same |
| Valhalla baseline (no preview) | 10,410ms | 19.5x | +10.0% |
| Valhalla baseline + Vector API | 10,441ms | 19.5x | +10.0% |
| **Modified Valhalla + Vector API** | **9,475ms** | **21.5x** | **+18.1%** |

## whisper4j Optimizations (companion changes)

Branch `valhalla_experiments` in whisper4j:
- Vector API module path fix for exploded class directories
- `FloatVector.fma()` for dot product and attention accumulation
- Persistent KV cache allocation to reduce GC pressure
- Fused QKV projection (1 BLAS call instead of 3 per self-attention layer)
- `Tensor.sliceLast()` with zero-copy for M=1 decode
- F16 dot product SIMD primitive for non-BLAS platforms

## Future Work

1. **C2 superword vectorization of flat array loops** — requires teaching
   VPointer about InlineTypeNode scalarization (multi-week C2 effort)
2. **C2 intrinsification of ValueArrayOps.zip** — pattern-match lambda body
   to generate vectorized loop over flat array backing store
3. **Quantized matmul-vec kernels** — Q8_0/Q4_0 dot product without full
   dequantization (whisper4j architectural change, ~2x decoder speedup)
