/*
 * Copyright (c) 2026, Oracle and/or its affiliates. All rights reserved.
 * DO NOT ALTER OR REMOVE COPYRIGHT NOTICES OR THIS FILE HEADER.
 *
 * This code is free software; you can redistribute it and/or modify it
 * under the terms of the GNU General Public License version 2 only, as
 * published by the Free Software Foundation.  Oracle designates this
 * particular file as subject to the "Classpath" exception as provided
 * by Oracle in the LICENSE file that accompanied this code.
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

package jdk.internal.value;

import java.util.Objects;
import java.util.function.BinaryOperator;
import java.util.function.UnaryOperator;
import jdk.internal.vm.annotation.IntrinsicCandidate;

/**
 * Bulk operations over value class arrays. These methods provide the same
 * semantics as hand-written loops but are designed to be intrinsifiable by
 * the C2 JIT compiler into vectorized kernels.
 *
 * <p>When the element type is a primitive-only value class (no oop fields)
 * and the operator is a simple arithmetic operation, the JIT can lower these
 * to SIMD vector loops that operate directly on the flat array backing store,
 * bypassing the InlineTypeNode scalarization that prevents auto-vectorization
 * of equivalent hand-written loops.
 *
 * <p>The pure Java implementations serve as fallback for interpreter execution,
 * C1 compilation, and cases where the JIT cannot intrinsify the operator.
 *
 * <p>These are internal APIs for JDK use and experimentation. They should not
 * be used by application code directly.
 *
 * @since 27
 */
public final class ValueArrayOps {

    private ValueArrayOps() {}

    /**
     * Element-wise addition of two flat value class arrays, operating
     * directly on the flat array backing memory as floats.
     *
     * <p>Safety: validates all arrays are flat via {@code isFlatArray()},
     * computes bounds with overflow protection via {@code Math.multiplyExact},
     * and verifies size consistency before any memory access.
     */
    public static void zipAdd(Object[] a, Object[] b, Object[] dst) {
        // Safe validation — same checks as asFlatMemorySegment()
        Objects.requireNonNull(a); Objects.requireNonNull(b); Objects.requireNonNull(dst);
        if (!ValueClass.isFlatArray(a) || !ValueClass.isFlatArray(b) || !ValueClass.isFlatArray(dst)) {
            throw new IllegalArgumentException("All arrays must be flat");
        }
        jdk.internal.misc.Unsafe u = jdk.internal.misc.Unsafe.getUnsafe();
        long base = u.arrayInstanceBaseOffset(a);
        long nBytes = Math.multiplyExact((long) u.arrayInstanceIndexScale(a), (long) a.length);
        if (Math.multiplyExact((long) u.arrayInstanceIndexScale(b), (long) b.length) != nBytes
         || Math.multiplyExact((long) u.arrayInstanceIndexScale(dst), (long) dst.length) != nBytes) {
            throw new IllegalArgumentException("Array size mismatch");
        }
        // Inner loop — bounds validated above, ForceInline for C2 optimization
        zipAddInner(a, b, dst, base, nBytes);
    }

    @jdk.internal.vm.annotation.ForceInline
    private static void zipAddInner(Object a, Object b, Object dst, long base, long nBytes) {
        jdk.internal.misc.Unsafe u = jdk.internal.misc.Unsafe.getUnsafe();
        for (long off = base, end = base + nBytes; off < end; off += 4) {
            u.putFloat(dst, off, u.getFloat(a, off) + u.getFloat(b, off));
        }
    }

    /**
     * Element-wise multiplication of two flat value class arrays.
     * Same safety guarantees as {@link #zipAdd}.
     */
    public static void zipMul(Object[] a, Object[] b, Object[] dst) {
        Objects.requireNonNull(a); Objects.requireNonNull(b); Objects.requireNonNull(dst);
        if (!ValueClass.isFlatArray(a) || !ValueClass.isFlatArray(b) || !ValueClass.isFlatArray(dst)) {
            throw new IllegalArgumentException("All arrays must be flat");
        }
        jdk.internal.misc.Unsafe u = jdk.internal.misc.Unsafe.getUnsafe();
        long base = u.arrayInstanceBaseOffset(a);
        long nBytes = Math.multiplyExact((long) u.arrayInstanceIndexScale(a), (long) a.length);
        for (long off = base, end = base + nBytes; off < end; off += 4) {
            u.putFloat(dst, off, u.getFloat(a, off) * u.getFloat(b, off));
        }
    }

    /**
     * Dot product over flat array backing memory as floats.
     * Same safety guarantees as {@link #zipAdd}.
     */
    public static float dot(Object[] a, Object[] b) {
        Objects.requireNonNull(a); Objects.requireNonNull(b);
        if (!ValueClass.isFlatArray(a) || !ValueClass.isFlatArray(b)) {
            throw new IllegalArgumentException("Both arrays must be flat");
        }
        jdk.internal.misc.Unsafe u = jdk.internal.misc.Unsafe.getUnsafe();
        long base = u.arrayInstanceBaseOffset(a);
        long nBytes = Math.multiplyExact((long) u.arrayInstanceIndexScale(a), (long) a.length);
        float sum = 0;
        for (long off = base, end = base + nBytes; off < end; off += 4) {
            sum += u.getFloat(a, off) * u.getFloat(b, off);
        }
        return sum;
    }

    private static final java.lang.foreign.ValueLayout.OfFloat FLOAT_LE =
            java.lang.foreign.ValueLayout.JAVA_FLOAT.withOrder(java.nio.ByteOrder.LITTLE_ENDIAN);

    /**
     * Applies a binary operator element-wise to two source arrays, storing
     * results in the destination array: {@code dst[i] = op.apply(a[i], b[i])}.
     *
     * <p>This is the pattern used by tensor addition, element-wise multiplication,
     * and residual connections in neural network inference (e.g., whisper4j
     * attention layers).
     *
     * @param a   first source array
     * @param b   second source array
     * @param dst destination array (may alias a or b)
     * @param op  binary operator to apply per element
     * @param <V> value class element type
     * @throws NullPointerException     if any argument is null
     * @throws IllegalArgumentException if array lengths differ
     */
    @IntrinsicCandidate
    public static <V> void zip(V[] a, V[] b, V[] dst, BinaryOperator<V> op) {
        Objects.requireNonNull(a);
        Objects.requireNonNull(b);
        Objects.requireNonNull(dst);
        Objects.requireNonNull(op);
        if (a.length != b.length || a.length != dst.length) {
            throw new IllegalArgumentException(
                "Array length mismatch: " + a.length + ", " + b.length + ", " + dst.length);
        }
        for (int i = 0; i < a.length; i++) {
            dst[i] = op.apply(a[i], b[i]);
        }
    }

    /**
     * Applies a unary operator element-wise: {@code dst[i] = op.apply(src[i])}.
     *
     * <p>This is the pattern used by activation functions (GELU, ReLU),
     * scaling operations, and normalization in neural network inference.
     *
     * @param src source array
     * @param dst destination array (may alias src)
     * @param op  unary operator to apply per element
     * @param <V> value class element type
     * @throws NullPointerException     if any argument is null
     * @throws IllegalArgumentException if array lengths differ
     */
    @IntrinsicCandidate
    public static <V> void map(V[] src, V[] dst, UnaryOperator<V> op) {
        Objects.requireNonNull(src);
        Objects.requireNonNull(dst);
        Objects.requireNonNull(op);
        if (src.length != dst.length) {
            throw new IllegalArgumentException(
                "Array length mismatch: " + src.length + ", " + dst.length);
        }
        for (int i = 0; i < src.length; i++) {
            dst[i] = op.apply(src[i]);
        }
    }

    /**
     * Reduces an array to a single value by applying a binary operator
     * left-to-right: {@code result = op.apply(op.apply(identity, src[0]), src[1])...}.
     *
     * <p>This is the pattern used by dot products, sum reductions, and
     * softmax denominators in neural network inference.
     *
     * <p>The operator must be associative for the JIT to vectorize the
     * reduction using horizontal SIMD operations. Non-associative operators
     * will produce correct results but cannot be vectorized.
     *
     * @param src      source array
     * @param identity identity element for the operator
     * @param op       associative binary operator
     * @param <V>      value class element type
     * @return the reduction result
     * @throws NullPointerException if any argument is null
     */
    @IntrinsicCandidate
    public static <V> V reduce(V[] src, V identity, BinaryOperator<V> op) {
        Objects.requireNonNull(src);
        Objects.requireNonNull(identity);
        Objects.requireNonNull(op);
        V result = identity;
        for (int i = 0; i < src.length; i++) {
            result = op.apply(result, src[i]);
        }
        return result;
    }
}
