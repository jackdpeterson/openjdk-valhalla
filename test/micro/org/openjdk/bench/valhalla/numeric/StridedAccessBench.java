/*
 * Copyright (c) 2026, Oracle and/or its affiliates. All rights reserved.
 * DO NOT ALTER OR REMOVE COPYRIGHT NOTICES OR THIS FILE HEADER.
 *
 * This code is free software; you can redistribute it and/or modify it
 * under the terms of the GNU General Public License version 2 only, as
 * published by the Free Software Foundation.
 *
 * This code is distributed in the hope that it will be useful, but WITHOUT
 * ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
 * FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
 * version 2 for more details (a copy is included in the LICENSE file that
 * accompanied this code).
 *
 * You should have received a copy of the GNU General Public License version
 * 2 along with this work; if not, write to the Free Software Foundation,
 * Inc., 51 Franklin St, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * Please contact Oracle, 500 Oracle Parkway, Redwood Shores, CA 94065 USA
 * or visit www.oracle.com if you need additional information or have any
 * questions.
 */
package org.openjdk.bench.valhalla.numeric;

import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.CompilerControl;
import org.openjdk.jmh.annotations.Fork;

import org.openjdk.bench.valhalla.numeric.NumericBase.*;

/**
 * Strided access pattern benchmarks. Tests how C2 handles different memory
 * access patterns over flat value class arrays:
 * - Single-field access (stride = element size): arr[i].x only
 * - All-fields access (contiguous within element): arr[i].x, .y, .z, .w
 * - Interleaved gather (same field across consecutive elements)
 *
 * These patterns appear in whisper4j's attention heads (single-field stride
 * for per-head slicing) and matmul (all-fields for dot product accumulation).
 */
@Fork(value = 3, jvmArgsAppend = {"--enable-preview", "--add-exports", "java.base/jdk.internal.value=ALL-UNNAMED"})
public class StridedAccessBench extends NumericBase {

    // ---- Float2 stride patterns (8-byte element, 2 floats) ----

    /** Access only .x from each Float2 — stride = 8 bytes between loads. */
    @Benchmark
    @CompilerControl(CompilerControl.Mode.DONT_INLINE)
    public float singleField_Float2(Float2State st) {
        Float2[] a = st.a;
        float sum = 0;
        for (int i = 0; i < a.length; i++) {
            sum += a[i].x;
        }
        return sum;
    }

    /** Access both fields from each Float2 — contiguous 8 bytes per element. */
    @Benchmark
    @CompilerControl(CompilerControl.Mode.DONT_INLINE)
    public float allFields_Float2(Float2State st) {
        Float2[] a = st.a;
        float sum = 0;
        for (int i = 0; i < a.length; i++) {
            sum += a[i].x + a[i].y;
        }
        return sum;
    }

    // ---- Float4 stride patterns (16-byte element, 4 floats) ----

    /** Access only .x from each Float4 — stride = 16 bytes between loads. */
    @Benchmark
    @CompilerControl(CompilerControl.Mode.DONT_INLINE)
    public float singleField_Float4(Float4State st) {
        Float4[] a = st.a;
        float sum = 0;
        for (int i = 0; i < a.length; i++) {
            sum += a[i].x;
        }
        return sum;
    }

    /** Access all 4 fields from each Float4 — contiguous 16 bytes per element. */
    @Benchmark
    @CompilerControl(CompilerControl.Mode.DONT_INLINE)
    public float allFields_Float4(Float4State st) {
        Float4[] a = st.a;
        float sum = 0;
        for (int i = 0; i < a.length; i++) {
            sum += a[i].x + a[i].y + a[i].z + a[i].w;
        }
        return sum;
    }

    /** Gather pattern: .x from 4 consecutive elements (simulates vector gather). */
    @Benchmark
    @CompilerControl(CompilerControl.Mode.DONT_INLINE)
    public float interleaved_Float4(Float4State st) {
        Float4[] a = st.a;
        float sum = 0;
        int len = a.length - 3;
        for (int i = 0; i < len; i += 4) {
            sum += a[i].x + a[i + 1].x + a[i + 2].x + a[i + 3].x;
        }
        return sum;
    }

    // ---- Float8 stride patterns (32-byte element, 8 floats) ----

    /** Access only .a from each Float8 — stride = 32 bytes between loads. */
    @Benchmark
    @CompilerControl(CompilerControl.Mode.DONT_INLINE)
    public float singleField_Float8(Float8State st) {
        Float8[] a = st.a;
        float sum = 0;
        for (int i = 0; i < a.length; i++) {
            sum += a[i].a;
        }
        return sum;
    }

    /** Access all 8 fields from each Float8 — contiguous 32 bytes per element. */
    @Benchmark
    @CompilerControl(CompilerControl.Mode.DONT_INLINE)
    public float allFields_Float8(Float8State st) {
        Float8[] a = st.a;
        float sum = 0;
        for (int i = 0; i < a.length; i++) {
            sum += a[i].a + a[i].b + a[i].c + a[i].d
                 + a[i].e + a[i].f + a[i].g + a[i].h;
        }
        return sum;
    }

    /** Gather pattern: .a from 4 consecutive Float8 elements. */
    @Benchmark
    @CompilerControl(CompilerControl.Mode.DONT_INLINE)
    public float interleaved_Float8(Float8State st) {
        Float8[] a = st.a;
        float sum = 0;
        int len = a.length - 3;
        for (int i = 0; i < len; i += 4) {
            sum += a[i].a + a[i + 1].a + a[i + 2].a + a[i + 3].a;
        }
        return sum;
    }
}
