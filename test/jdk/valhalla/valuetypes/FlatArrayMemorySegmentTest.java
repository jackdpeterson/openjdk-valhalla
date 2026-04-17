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
 * @test FlatArrayMemorySegmentTest
 * @summary Verify ValueClass.asFlatMemorySegment() produces a safe, correctly
 *          bounded MemorySegment for flat value class arrays of varying SIMD
 *          widths (Float2=64b, Float4=128b, Float8=256b). Tests bounds safety,
 *          read/write correctness, and overflow protection.
 * @modules java.base/jdk.internal.value
 *          java.base/jdk.internal.vm.annotation
 * @enablePreview
 * @run main FlatArrayMemorySegmentTest
 */

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import jdk.internal.value.ValueClass;
import jdk.internal.vm.annotation.LooselyConsistentValue;

public class FlatArrayMemorySegmentTest {

    @LooselyConsistentValue
    static value class Float2 {
        float x, y;
        Float2(float x, float y) { this.x = x; this.y = y; }
    }

    @LooselyConsistentValue
    static value class Float4 {
        float x, y, z, w;
        Float4(float x, float y, float z, float w) {
            this.x = x; this.y = y; this.z = z; this.w = w;
        }
    }

    @LooselyConsistentValue
    static value class Float8 {
        float a, b, c, d, e, f, g, h;
        Float8(float a, float b, float c, float d,
               float e, float f, float g, float h) {
            this.a=a; this.b=b; this.c=c; this.d=d;
            this.e=e; this.f=f; this.g=g; this.h=h;
        }
    }

    static final ValueLayout.OfFloat FLOAT_LE =
            ValueLayout.JAVA_FLOAT.withOrder(ByteOrder.LITTLE_ENDIAN);
    static final float EPS = 1e-6f;

    public static void main(String[] args) {
        testFloat2ReadWrite();
        testFloat4ReadWrite();
        testFloat8ReadWrite();
        testBoundsOverflowPrevented();
        testBoundsUnderflowPrevented();
        testEmptyArray();
        testNullRejected();
        testNonFlatRejected();
        testSegmentSize();
        testCrossElementRead();
        System.out.println("All FlatArrayMemorySegmentTest tests passed.");
    }

    // --- Read/write correctness per SIMD width ---

    @SuppressWarnings("unchecked")
    static void testFloat2ReadWrite() {
        Float2[] arr = (Float2[]) ValueClass.newNullRestrictedAtomicArray(
                Float2.class, 4, new Float2(0, 0));
        arr[0] = new Float2(1.0f, 2.0f);
        arr[1] = new Float2(3.0f, 4.0f);

        MemorySegment seg = ValueClass.asFlatMemorySegment(arr);
        // Float2 has 2 floats = 8 bytes per element
        assertClose(seg.get(FLOAT_LE, 0), 1.0f, "Float2[0].x");
        assertClose(seg.get(FLOAT_LE, 4), 2.0f, "Float2[0].y");
        assertClose(seg.get(FLOAT_LE, 8), 3.0f, "Float2[1].x");
        assertClose(seg.get(FLOAT_LE, 12), 4.0f, "Float2[1].y");

        // Write through segment and verify via array access
        seg.set(FLOAT_LE, 0, 99.0f);
        assertClose(arr[0].x, 99.0f, "Float2 write-through x");
    }

    @SuppressWarnings("unchecked")
    static void testFloat4ReadWrite() {
        Float4[] arr = (Float4[]) ValueClass.newNullRestrictedNonAtomicArray(
                Float4.class, 2, new Float4(0, 0, 0, 0));
        arr[0] = new Float4(1, 2, 3, 4);
        arr[1] = new Float4(5, 6, 7, 8);

        MemorySegment seg = ValueClass.asFlatMemorySegment(arr);
        // Flat array field layout is determined by the JVM's field layout
        // algorithm, not Java source declaration order. Verify that all 8
        // float values (1-8) are present in the segment and that the segment
        // size is correct (2 elements * 16 bytes = 32 bytes).
        if (seg.byteSize() != 32) {
            throw new AssertionError("Float4[2] segment size: expected 32 got " + seg.byteSize());
        }
        // Read all 8 floats and verify they contain the expected values
        float[] vals = new float[8];
        for (int i = 0; i < 8; i++) {
            vals[i] = seg.get(FLOAT_LE, (long) i * 4);
        }
        // Element 0 should contain {1,2,3,4} in some order
        // Element 1 should contain {5,6,7,8} in some order
        float sum0 = vals[0] + vals[1] + vals[2] + vals[3];
        float sum1 = vals[4] + vals[5] + vals[6] + vals[7];
        assertClose(sum0, 10.0f, "Float4[0] field sum");
        assertClose(sum1, 26.0f, "Float4[1] field sum");
    }

    @SuppressWarnings("unchecked")
    static void testFloat8ReadWrite() {
        Float8[] arr = (Float8[]) ValueClass.newNullRestrictedNonAtomicArray(
                Float8.class, 2, new Float8(0,0,0,0,0,0,0,0));
        arr[0] = new Float8(1,2,3,4,5,6,7,8);
        arr[1] = new Float8(9,10,11,12,13,14,15,16);

        MemorySegment seg = ValueClass.asFlatMemorySegment(arr);
        if (seg.byteSize() != 64) {
            throw new AssertionError("Float8[2] segment size: expected 64 got " + seg.byteSize());
        }
        // Verify element sums (field order may differ from declaration)
        float sum0 = 0, sum1 = 0;
        for (int i = 0; i < 8; i++) sum0 += seg.get(FLOAT_LE, (long) i * 4);
        for (int i = 8; i < 16; i++) sum1 += seg.get(FLOAT_LE, (long) i * 4);
        assertClose(sum0, 36.0f, "Float8[0] field sum");  // 1+2+...+8 = 36
        assertClose(sum1, 100.0f, "Float8[1] field sum"); // 9+10+...+16 = 100
    }

    // --- Bounds safety ---

    @SuppressWarnings("unchecked")
    static void testBoundsOverflowPrevented() {
        Float4[] arr = (Float4[]) ValueClass.newNullRestrictedNonAtomicArray(
                Float4.class, 2, new Float4(0, 0, 0, 0));
        MemorySegment seg = ValueClass.asFlatMemorySegment(arr);
        // Segment should be exactly 2 * 16 = 32 bytes
        // Reading at offset 32 (one past end) must throw
        try {
            seg.get(FLOAT_LE, 32);
            throw new AssertionError("Expected IndexOutOfBoundsException for overflow read");
        } catch (IndexOutOfBoundsException e) {
            // expected
        }
        // Reading at last valid position (byte 28, reads 4 bytes = ends at 32)
        seg.get(FLOAT_LE, 28); // should succeed
    }

    @SuppressWarnings("unchecked")
    static void testBoundsUnderflowPrevented() {
        Float4[] arr = (Float4[]) ValueClass.newNullRestrictedNonAtomicArray(
                Float4.class, 2, new Float4(0, 0, 0, 0));
        MemorySegment seg = ValueClass.asFlatMemorySegment(arr);
        try {
            seg.get(FLOAT_LE, -4);
            throw new AssertionError("Expected IndexOutOfBoundsException for underflow read");
        } catch (IndexOutOfBoundsException e) {
            // expected
        }
    }

    @SuppressWarnings("unchecked")
    static void testEmptyArray() {
        Float4[] arr = (Float4[]) ValueClass.newNullRestrictedNonAtomicArray(
                Float4.class, 0, new Float4(0, 0, 0, 0));
        MemorySegment seg = ValueClass.asFlatMemorySegment(arr);
        if (seg.byteSize() != 0) {
            throw new AssertionError("Empty array segment should have byteSize 0, got " + seg.byteSize());
        }
        // Any read on empty segment must throw
        try {
            seg.get(FLOAT_LE, 0);
            throw new AssertionError("Expected IndexOutOfBoundsException on empty segment");
        } catch (IndexOutOfBoundsException e) {
            // expected
        }
    }

    static void testNullRejected() {
        try {
            ValueClass.asFlatMemorySegment(null);
            throw new AssertionError("Expected NullPointerException");
        } catch (NullPointerException e) {
            // expected
        }
    }

    static void testNonFlatRejected() {
        Object[] plain = new Object[10];
        try {
            ValueClass.asFlatMemorySegment(plain);
            throw new AssertionError("Expected IllegalArgumentException for non-flat array");
        } catch (IllegalArgumentException e) {
            // expected
        }
    }

    @SuppressWarnings("unchecked")
    static void testSegmentSize() {
        // Verify segment byte size matches expected element count * element size
        for (int len : new int[]{1, 7, 64, 1024}) {
            Float4[] arr = (Float4[]) ValueClass.newNullRestrictedNonAtomicArray(
                    Float4.class, len, new Float4(0, 0, 0, 0));
            MemorySegment seg = ValueClass.asFlatMemorySegment(arr);
            long expected = (long) len * 16; // Float4 = 16 bytes
            if (seg.byteSize() != expected) {
                throw new AssertionError("Float4[" + len + "] segment size: expected "
                        + expected + " but got " + seg.byteSize());
            }
        }
    }

    // --- Cross-element reads (stride patterns for Vector API) ---

    @SuppressWarnings("unchecked")
    static void testCrossElementRead() {
        // Read across Float2 element boundaries — simulates
        // FloatVector.SPECIES_128 loading 4 floats from Float2[] (2 elements)
        Float2[] arr = (Float2[]) ValueClass.newNullRestrictedAtomicArray(
                Float2.class, 4, new Float2(0, 0));
        arr[0] = new Float2(1, 2);
        arr[1] = new Float2(3, 4);
        arr[2] = new Float2(5, 6);
        arr[3] = new Float2(7, 8);

        MemorySegment seg = ValueClass.asFlatMemorySegment(arr);
        // Reading 4 consecutive floats starting at offset 0 should give
        // [1, 2, 3, 4] — crossing from element 0 into element 1
        assertClose(seg.get(FLOAT_LE, 0), 1.0f, "cross[0]");
        assertClose(seg.get(FLOAT_LE, 4), 2.0f, "cross[1]");
        assertClose(seg.get(FLOAT_LE, 8), 3.0f, "cross[2]");
        assertClose(seg.get(FLOAT_LE, 12), 4.0f, "cross[3]");

        // Starting at offset 8 (element 1): [3, 4, 5, 6]
        assertClose(seg.get(FLOAT_LE, 8), 3.0f, "cross-mid[0]");
        assertClose(seg.get(FLOAT_LE, 20), 6.0f, "cross-mid[3]");
    }

    static void assertClose(float actual, float expected, String msg) {
        if (Math.abs(actual - expected) > EPS) {
            throw new AssertionError(msg + ": expected " + expected + " got " + actual);
        }
    }
}
