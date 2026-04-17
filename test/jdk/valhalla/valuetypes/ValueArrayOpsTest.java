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

/*
 * @test ValueArrayOpsTest
 * @summary Correctness tests for ValueArrayOps.zip, map, and reduce across
 *          value class element types of varying SIMD widths (Float2=64b,
 *          Float4=128b, Float8=256b).
 * @modules java.base/jdk.internal.value
 * @enablePreview
 * @run main ValueArrayOpsTest
 */

import jdk.internal.value.ValueArrayOps;
import jdk.internal.value.ValueClass;

public class ValueArrayOpsTest {

    // --- Value class definitions covering different SIMD register widths ---

    /** 64-bit: 2 floats, sub-NEON/SSE register. */
    static value class Float2 {
        float x, y;
        Float2(float x, float y) { this.x = x; this.y = y; }
        Float2 add(Float2 o) { return new Float2(x + o.x, y + o.y); }
        Float2 scale(float s) { return new Float2(x * s, y * s); }
        float sum() { return x + y; }
    }

    /** 128-bit: 4 floats, matches NEON / SSE register. */
    static value class Float4 {
        float x, y, z, w;
        Float4(float x, float y, float z, float w) {
            this.x = x; this.y = y; this.z = z; this.w = w;
        }
        Float4 add(Float4 o) { return new Float4(x+o.x, y+o.y, z+o.z, w+o.w); }
        Float4 mul(Float4 o) { return new Float4(x*o.x, y*o.y, z*o.z, w*o.w); }
        Float4 sub(Float4 o) { return new Float4(x-o.x, y-o.y, z-o.z, w-o.w); }
        Float4 scale(float s) { return new Float4(x*s, y*s, z*s, w*s); }
        float sum() { return x + y + z + w; }
    }

    /** 256-bit: 8 floats, matches AVX2 / YMM register. */
    static value class Float8 {
        float a, b, c, d, e, f, g, h;
        Float8(float a, float b, float c, float d,
               float e, float f, float g, float h) {
            this.a=a; this.b=b; this.c=c; this.d=d;
            this.e=e; this.f=f; this.g=g; this.h=h;
        }
        Float8 add(Float8 o) {
            return new Float8(a+o.a, b+o.b, c+o.c, d+o.d,
                              e+o.e, f+o.f, g+o.g, h+o.h);
        }
        float sum() { return a+b+c+d+e+f+g+h; }
    }

    static final float EPS = 1e-5f;

    public static void main(String[] args) {
        testZipFloat2();
        testZipFloat4();
        testZipFloat8();
        testZipFloat4Mul();
        testZipFloat4Sub();
        testMapFloat4();
        testReduceFloat4();
        testReduceFloat2();
        testReduceFloat8();
        testEdgeCases();
        System.out.println("All ValueArrayOps tests passed.");
    }

    // --- zip tests ---

    @SuppressWarnings("unchecked")
    static void testZipFloat2() {
        int n = 100;
        Float2[] a = (Float2[]) ValueClass.newNullRestrictedAtomicArray(Float2.class, n, new Float2(0,0));
        Float2[] b = (Float2[]) ValueClass.newNullRestrictedAtomicArray(Float2.class, n, new Float2(0,0));
        Float2[] dst = (Float2[]) ValueClass.newNullRestrictedAtomicArray(Float2.class, n, new Float2(0,0));
        for (int i = 0; i < n; i++) {
            a[i] = new Float2(i, i + 0.5f);
            b[i] = new Float2(1, 2);
        }
        ValueArrayOps.zip(a, b, dst, Float2::add);
        for (int i = 0; i < n; i++) {
            assertClose(dst[i].x, i + 1, "Float2 zip x[" + i + "]");
            assertClose(dst[i].y, i + 2.5f, "Float2 zip y[" + i + "]");
        }
    }

    @SuppressWarnings("unchecked")
    static void testZipFloat4() {
        int n = 64;
        Float4[] a = (Float4[]) ValueClass.newNullRestrictedAtomicArray(Float4.class, n, new Float4(0,0,0,0));
        Float4[] b = (Float4[]) ValueClass.newNullRestrictedAtomicArray(Float4.class, n, new Float4(0,0,0,0));
        Float4[] dst = (Float4[]) ValueClass.newNullRestrictedAtomicArray(Float4.class, n, new Float4(0,0,0,0));
        for (int i = 0; i < n; i++) {
            a[i] = new Float4(i, i*2, i*3, i*4);
            b[i] = new Float4(1, 1, 1, 1);
        }
        ValueArrayOps.zip(a, b, dst, Float4::add);
        for (int i = 0; i < n; i++) {
            assertClose(dst[i].x, i + 1, "Float4 zip x[" + i + "]");
            assertClose(dst[i].w, i*4 + 1, "Float4 zip w[" + i + "]");
        }
    }

    @SuppressWarnings("unchecked")
    static void testZipFloat8() {
        int n = 32;
        Float8[] a = (Float8[]) ValueClass.newNullRestrictedAtomicArray(Float8.class, n, new Float8(0,0,0,0,0,0,0,0));
        Float8[] b = (Float8[]) ValueClass.newNullRestrictedAtomicArray(Float8.class, n, new Float8(0,0,0,0,0,0,0,0));
        Float8[] dst = (Float8[]) ValueClass.newNullRestrictedAtomicArray(Float8.class, n, new Float8(0,0,0,0,0,0,0,0));
        for (int i = 0; i < n; i++) {
            a[i] = new Float8(i,i,i,i,i,i,i,i);
            b[i] = new Float8(1,2,3,4,5,6,7,8);
        }
        ValueArrayOps.zip(a, b, dst, Float8::add);
        for (int i = 0; i < n; i++) {
            assertClose(dst[i].a, i + 1, "Float8 zip a[" + i + "]");
            assertClose(dst[i].h, i + 8, "Float8 zip h[" + i + "]");
        }
    }

    @SuppressWarnings("unchecked")
    static void testZipFloat4Mul() {
        int n = 16;
        Float4[] a = (Float4[]) ValueClass.newNullRestrictedAtomicArray(Float4.class, n, new Float4(0,0,0,0));
        Float4[] b = (Float4[]) ValueClass.newNullRestrictedAtomicArray(Float4.class, n, new Float4(0,0,0,0));
        Float4[] dst = (Float4[]) ValueClass.newNullRestrictedAtomicArray(Float4.class, n, new Float4(0,0,0,0));
        for (int i = 0; i < n; i++) {
            a[i] = new Float4(2, 3, 4, 5);
            b[i] = new Float4(10, 20, 30, 40);
        }
        ValueArrayOps.zip(a, b, dst, Float4::mul);
        assertClose(dst[0].x, 20, "Float4 mul x");
        assertClose(dst[0].w, 200, "Float4 mul w");
    }

    @SuppressWarnings("unchecked")
    static void testZipFloat4Sub() {
        int n = 16;
        Float4[] a = (Float4[]) ValueClass.newNullRestrictedAtomicArray(Float4.class, n, new Float4(0,0,0,0));
        Float4[] b = (Float4[]) ValueClass.newNullRestrictedAtomicArray(Float4.class, n, new Float4(0,0,0,0));
        Float4[] dst = (Float4[]) ValueClass.newNullRestrictedAtomicArray(Float4.class, n, new Float4(0,0,0,0));
        for (int i = 0; i < n; i++) {
            a[i] = new Float4(10, 20, 30, 40);
            b[i] = new Float4(1, 2, 3, 4);
        }
        ValueArrayOps.zip(a, b, dst, Float4::sub);
        assertClose(dst[0].x, 9, "Float4 sub x");
        assertClose(dst[0].w, 36, "Float4 sub w");
    }

    // --- map tests ---

    @SuppressWarnings("unchecked")
    static void testMapFloat4() {
        int n = 64;
        Float4[] src = (Float4[]) ValueClass.newNullRestrictedAtomicArray(Float4.class, n, new Float4(0,0,0,0));
        Float4[] dst = (Float4[]) ValueClass.newNullRestrictedAtomicArray(Float4.class, n, new Float4(0,0,0,0));
        for (int i = 0; i < n; i++) {
            src[i] = new Float4(i, i*2, i*3, i*4);
        }
        ValueArrayOps.map(src, dst, v -> v.scale(2.0f));
        for (int i = 0; i < n; i++) {
            assertClose(dst[i].x, i * 2.0f, "Float4 map x[" + i + "]");
            assertClose(dst[i].w, i * 8.0f, "Float4 map w[" + i + "]");
        }
    }

    // --- reduce tests ---

    @SuppressWarnings("unchecked")
    static void testReduceFloat4() {
        int n = 100;
        Float4[] src = (Float4[]) ValueClass.newNullRestrictedAtomicArray(Float4.class, n, new Float4(0,0,0,0));
        for (int i = 0; i < n; i++) {
            src[i] = new Float4(1, 1, 1, 1);
        }
        Float4 result = ValueArrayOps.reduce(src, new Float4(0,0,0,0), Float4::add);
        assertClose(result.x, 100, "Float4 reduce x");
        assertClose(result.w, 100, "Float4 reduce w");
    }

    @SuppressWarnings("unchecked")
    static void testReduceFloat2() {
        int n = 50;
        Float2[] src = (Float2[]) ValueClass.newNullRestrictedAtomicArray(Float2.class, n, new Float2(0,0));
        for (int i = 0; i < n; i++) {
            src[i] = new Float2(i, i * 0.5f);
        }
        Float2 result = ValueArrayOps.reduce(src, new Float2(0,0), Float2::add);
        // sum(0..49) = 1225
        assertClose(result.x, 1225, "Float2 reduce x");
        assertClose(result.y, 612.5f, "Float2 reduce y");
    }

    @SuppressWarnings("unchecked")
    static void testReduceFloat8() {
        int n = 10;
        Float8[] src = (Float8[]) ValueClass.newNullRestrictedAtomicArray(Float8.class, n, new Float8(0,0,0,0,0,0,0,0));
        for (int i = 0; i < n; i++) {
            src[i] = new Float8(1,1,1,1,1,1,1,1);
        }
        Float8 result = ValueArrayOps.reduce(src, new Float8(0,0,0,0,0,0,0,0), Float8::add);
        assertClose(result.a, 10, "Float8 reduce a");
        assertClose(result.h, 10, "Float8 reduce h");
    }

    // --- edge cases ---

    @SuppressWarnings("unchecked")
    static void testEdgeCases() {
        // Empty arrays
        Float4[] empty = (Float4[]) ValueClass.newNullRestrictedAtomicArray(Float4.class, 0, new Float4(0,0,0,0));
        ValueArrayOps.zip(empty, empty, empty, Float4::add);
        ValueArrayOps.map(empty, empty, v -> v);
        Float4 r = ValueArrayOps.reduce(empty, new Float4(42,0,0,0), Float4::add);
        assertClose(r.x, 42, "reduce empty returns identity");

        // Length-1 arrays
        Float4[] one = (Float4[]) ValueClass.newNullRestrictedAtomicArray(Float4.class, 1, new Float4(0,0,0,0));
        one[0] = new Float4(5, 6, 7, 8);
        Float4[] oneDst = (Float4[]) ValueClass.newNullRestrictedAtomicArray(Float4.class, 1, new Float4(0,0,0,0));
        ValueArrayOps.zip(one, one, oneDst, Float4::add);
        assertClose(oneDst[0].x, 10, "zip length-1");

        // Mismatched lengths should throw
        Float4[] two = (Float4[]) ValueClass.newNullRestrictedAtomicArray(Float4.class, 2, new Float4(0,0,0,0));
        try {
            ValueArrayOps.zip(one, two, one, Float4::add);
            throw new AssertionError("Expected IllegalArgumentException for mismatched lengths");
        } catch (IllegalArgumentException e) {
            // expected
        }

        // Null arguments should throw
        try {
            ValueArrayOps.zip(null, one, one, Float4::add);
            throw new AssertionError("Expected NullPointerException");
        } catch (NullPointerException e) {
            // expected
        }
    }

    static void assertClose(float actual, float expected, String msg) {
        if (Math.abs(actual - expected) > EPS) {
            throw new AssertionError(msg + ": expected " + expected + " but got " + actual);
        }
    }
}
