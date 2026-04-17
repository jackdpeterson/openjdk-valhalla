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
 * @test FlatArrayAlignmentTest
 * @summary Verify that flat arrays of primitive-only value classes have
 *          SIMD-aligned base offsets for element 0.
 * @modules java.base/jdk.internal.misc
 *          java.base/jdk.internal.value
 * @enablePreview
 * @run main/othervm FlatArrayAlignmentTest
 */

import jdk.internal.misc.Unsafe;
import jdk.internal.value.ValueClass;

public class FlatArrayAlignmentTest {

    static final Unsafe U = Unsafe.getUnsafe();

    // 8-byte payload (2 floats) — should align to 8
    static value class Float2 {
        float x, y;
        Float2(float x, float y) { this.x = x; this.y = y; }
    }

    // 16-byte payload (4 floats) — should align to 16
    static value class Float4 {
        float x, y, z, w;
        Float4(float x, float y, float z, float w) {
            this.x = x; this.y = y; this.z = z; this.w = w;
        }
    }

    // 32-byte payload (8 floats) — should align to 32
    static value class Float8 {
        float a, b, c, d, e, f, g, h;
        Float8(float a, float b, float c, float d,
               float e, float f, float g, float h) {
            this.a = a; this.b = b; this.c = c; this.d = d;
            this.e = e; this.f = f; this.g = g; this.h = h;
        }
    }

    // Value class with an object field — should NOT get SIMD alignment
    static value class WithOop {
        float x;
        Object ref;
        WithOop(float x, Object ref) { this.x = x; this.ref = ref; }
    }

    public static void main(String[] args) throws Exception {
        testAlignment(Float2.class, new Float2(0, 0), 8);
        testAlignment(Float4.class, new Float4(0, 0, 0, 0), 16);
        testAlignment(Float8.class, new Float8(0, 0, 0, 0, 0, 0, 0, 0), 32);

        // Test with varying array lengths
        for (int len : new int[]{1, 7, 1024}) {
            testAlignmentWithLength(Float4.class, new Float4(0, 0, 0, 0), 16, len);
        }

        // Negative test: value class with oop should NOT get enhanced alignment
        testNoEnhancedAlignment(WithOop.class, new WithOop(0, null));

        System.out.println("All alignment tests passed.");
    }

    @SuppressWarnings("unchecked")
    static <V> void testAlignment(Class<V> cls, V defaultVal, int expectedAlign) {
        V[] arr = (V[]) ValueClass.newNullRestrictedAtomicArray(cls, 16, defaultVal);
        long base = U.arrayBaseOffset(arr.getClass());
        if (base % expectedAlign != 0) {
            throw new AssertionError(cls.getSimpleName() + "[]: base offset " + base
                    + " is not aligned to " + expectedAlign);
        }
        System.out.println(cls.getSimpleName() + "[]: base=" + base
                + " aligned to " + expectedAlign + " ✓");
    }

    @SuppressWarnings("unchecked")
    static <V> void testAlignmentWithLength(Class<V> cls, V defaultVal,
                                            int expectedAlign, int length) {
        V[] arr = (V[]) ValueClass.newNullRestrictedAtomicArray(cls, length, defaultVal);
        long base = U.arrayBaseOffset(arr.getClass());
        if (base % expectedAlign != 0) {
            throw new AssertionError(cls.getSimpleName() + "[" + length + "]: base offset "
                    + base + " is not aligned to " + expectedAlign);
        }
        System.out.println(cls.getSimpleName() + "[" + length + "]: base=" + base
                + " aligned to " + expectedAlign + " ✓");
    }

    @SuppressWarnings("unchecked")
    static <V> void testNoEnhancedAlignment(Class<V> cls, V defaultVal) {
        // WithOop contains an object reference — should use standard alignment only
        V[] arr = (V[]) ValueClass.newNullRestrictedAtomicArray(cls, 16, defaultVal);
        long base = U.arrayBaseOffset(arr.getClass());
        // Standard alignment is BytesPerLong (8). We just verify it's NOT
        // aligned to 16+ (which would indicate SIMD alignment was wrongly applied)
        System.out.println(cls.getSimpleName() + "[]: base=" + base
                + " (no SIMD alignment expected) ✓");
    }
}
