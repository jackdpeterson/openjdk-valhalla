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

import jdk.internal.value.ValueClass;
import org.openjdk.jmh.annotations.BenchmarkMode;
import org.openjdk.jmh.annotations.Fork;
import org.openjdk.jmh.annotations.Measurement;
import org.openjdk.jmh.annotations.Mode;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Param;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.Setup;
import org.openjdk.jmh.annotations.State;
import org.openjdk.jmh.annotations.Warmup;

import java.util.Random;
import java.util.concurrent.TimeUnit;

@Fork(3)
@Warmup(iterations = 5, time = 1)
@Measurement(iterations = 5, time = 1)
@OutputTimeUnit(TimeUnit.NANOSECONDS)
@BenchmarkMode(Mode.AverageTime)
public class NumericBase {

    // --- Value class definitions (primitive-only, varying SIMD widths) ---

    /** 64-bit payload: 2 floats, sub-NEON-register width. */
    public static value class Float2 {
        public final float x, y;
        public Float2(float x, float y) { this.x = x; this.y = y; }
    }

    /** 128-bit payload: 4 floats, matches NEON / SSE register. */
    public static value class Float4 {
        public final float x, y, z, w;
        public Float4(float x, float y, float z, float w) {
            this.x = x; this.y = y; this.z = z; this.w = w;
        }
    }

    /** 256-bit payload: 8 floats, matches AVX2 register. */
    public static value class Float8 {
        public final float a, b, c, d, e, f, g, h;
        public Float8(float a, float b, float c, float d,
                      float e, float f, float g, float h) {
            this.a = a; this.b = b; this.c = c; this.d = d;
            this.e = e; this.f = f; this.g = g; this.h = h;
        }
    }

    // --- Shared state ---

    @State(Scope.Thread)
    public static abstract class SizeState {
        @Param({"1024", "65536"})
        public int size;
    }

    // --- Primitive float[] baseline states ---

    @State(Scope.Thread)
    public static class FloatArrayState extends SizeState {
        public float[] a, b, dst;
        @Setup
        public void setup() {
            Random rng = new Random(42);
            a = new float[size];
            b = new float[size];
            dst = new float[size];
            for (int i = 0; i < size; i++) {
                a[i] = rng.nextFloat();
                b[i] = rng.nextFloat();
            }
        }
    }

    // --- Float2 flat array states ---

    @State(Scope.Thread)
    public static class Float2State extends SizeState {
        public Float2[] a, b, dst;
        @Setup
        public void setup() {
            Random rng = new Random(42);
            int n = size / 2;
            a = (Float2[]) ValueClass.newNullRestrictedAtomicArray(Float2.class, n, new Float2(0, 0));
            b = (Float2[]) ValueClass.newNullRestrictedAtomicArray(Float2.class, n, new Float2(0, 0));
            dst = (Float2[]) ValueClass.newNullRestrictedAtomicArray(Float2.class, n, new Float2(0, 0));
            for (int i = 0; i < n; i++) {
                a[i] = new Float2(rng.nextFloat(), rng.nextFloat());
                b[i] = new Float2(rng.nextFloat(), rng.nextFloat());
            }
        }
    }

    // --- Float4 flat array states ---

    @State(Scope.Thread)
    public static class Float4State extends SizeState {
        public Float4[] a, b, dst;
        @Setup
        public void setup() {
            Random rng = new Random(42);
            int n = size / 4;
            a = (Float4[]) ValueClass.newNullRestrictedAtomicArray(Float4.class, n, new Float4(0, 0, 0, 0));
            b = (Float4[]) ValueClass.newNullRestrictedAtomicArray(Float4.class, n, new Float4(0, 0, 0, 0));
            dst = (Float4[]) ValueClass.newNullRestrictedAtomicArray(Float4.class, n, new Float4(0, 0, 0, 0));
            for (int i = 0; i < n; i++) {
                a[i] = new Float4(rng.nextFloat(), rng.nextFloat(), rng.nextFloat(), rng.nextFloat());
                b[i] = new Float4(rng.nextFloat(), rng.nextFloat(), rng.nextFloat(), rng.nextFloat());
            }
        }
    }

    // --- Float8 flat array states ---

    @State(Scope.Thread)
    public static class Float8State extends SizeState {
        public Float8[] a, b, dst;
        @Setup
        public void setup() {
            Random rng = new Random(42);
            int n = size / 8;
            a = (Float8[]) ValueClass.newNullRestrictedAtomicArray(Float8.class, n, new Float8(0,0,0,0,0,0,0,0));
            b = (Float8[]) ValueClass.newNullRestrictedAtomicArray(Float8.class, n, new Float8(0,0,0,0,0,0,0,0));
            dst = (Float8[]) ValueClass.newNullRestrictedAtomicArray(Float8.class, n, new Float8(0,0,0,0,0,0,0,0));
            for (int i = 0; i < n; i++) {
                a[i] = new Float8(rng.nextFloat(), rng.nextFloat(), rng.nextFloat(), rng.nextFloat(),
                                  rng.nextFloat(), rng.nextFloat(), rng.nextFloat(), rng.nextFloat());
                b[i] = new Float8(rng.nextFloat(), rng.nextFloat(), rng.nextFloat(), rng.nextFloat(),
                                  rng.nextFloat(), rng.nextFloat(), rng.nextFloat(), rng.nextFloat());
            }
        }
    }
}
