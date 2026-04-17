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
 * Element-wise addition benchmarks. This is the pattern used by whisper4j's
 * tensor add, attention residual connections, and bias addition.
 * Tests whether C2 can vectorize value class construction in a loop.
 */
@Fork(value = 3, jvmArgsAppend = {"--enable-preview", "--add-exports", "java.base/jdk.internal.value=ALL-UNNAMED"})
public class ElementWiseAddBench extends NumericBase {

    @Benchmark
    @CompilerControl(CompilerControl.Mode.DONT_INLINE)
    public float[] add_floatArray(FloatArrayState st) {
        float[] a = st.a, b = st.b, dst = st.dst;
        for (int i = 0; i < a.length; i++) {
            dst[i] = a[i] + b[i];
        }
        return dst;
    }

    @Benchmark
    @CompilerControl(CompilerControl.Mode.DONT_INLINE)
    public Float2[] add_flatFloat2(Float2State st) {
        Float2[] a = st.a, b = st.b, dst = st.dst;
        for (int i = 0; i < a.length; i++) {
            dst[i] = new Float2(a[i].x + b[i].x, a[i].y + b[i].y);
        }
        return dst;
    }

    @Benchmark
    @CompilerControl(CompilerControl.Mode.DONT_INLINE)
    public Float4[] add_flatFloat4(Float4State st) {
        Float4[] a = st.a, b = st.b, dst = st.dst;
        for (int i = 0; i < a.length; i++) {
            dst[i] = new Float4(a[i].x + b[i].x, a[i].y + b[i].y,
                                a[i].z + b[i].z, a[i].w + b[i].w);
        }
        return dst;
    }

    @Benchmark
    @CompilerControl(CompilerControl.Mode.DONT_INLINE)
    public Float8[] add_flatFloat8(Float8State st) {
        Float8[] a = st.a, b = st.b, dst = st.dst;
        for (int i = 0; i < a.length; i++) {
            dst[i] = new Float8(a[i].a + b[i].a, a[i].b + b[i].b,
                                a[i].c + b[i].c, a[i].d + b[i].d,
                                a[i].e + b[i].e, a[i].f + b[i].f,
                                a[i].g + b[i].g, a[i].h + b[i].h);
        }
        return dst;
    }
}
