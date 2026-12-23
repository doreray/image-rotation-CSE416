/**
 * Copyright (c) 2024 MIT License by 6.106 Staff
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 **/

#include "my_utils.h"
#include <immintrin.h>

// Convert between the image byte order and a word with the leftmost pixel in its MSB.
static inline uint32_t byte_swap32(uint32_t word) {
    return __builtin_bswap32(word);
}

/**
 * Get a 32x32 block of bits of the image
 * 
 * @param img The image being looked at
 * @param row_size Size of the row
 * @param i x-position of the block in bits
 * @param j y-position of the block in bits
 * @param block A 32x32 block containing 32 rows and 4 bytes in each row (8 bit per byte)
 * 
 * @return block of bits
 */
void get_block(uint8_t *img, const bytes_t row_size, uint32_t i, uint32_t j, uint32_t block[32]){
    // Get the byte offset to determine the starting position of the block
    // Divide i by 8 (i/8) to move to the byte containing i
    uint64_t byte_offset = j * row_size + (i/8);


    for (int row = 0; row < 32; row++) {
        // Copy the row at a specific location in memory to the block
        memcpy(
            &block[row],
            img + byte_offset + row * row_size,
            sizeof(uint32_t)
        );

        block[row] = byte_swap32(block[row]);
    }
}

// AVX2 gathers eight strided row words at once, then PSHUFB restores the
// MSB-first word convention used by the bit rotation kernel.
void get_block_simd_io(uint8_t *img, const bytes_t row_size, uint32_t i, uint32_t j,
                       uint32_t block[32]) {
    const size_t byte_offset = (size_t)j * row_size + i / 8;
    int32_t row_offsets[8];
    for (int r = 0; r < 8; ++r)
        row_offsets[r] = (int32_t)((size_t)r * row_size);
    const __m256i offsets = _mm256_loadu_si256((const __m256i *)row_offsets);
    const __m256i reverse_each_word = _mm256_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    for (int group = 0; group < 4; ++group) {
        const uint8_t *base = img + byte_offset + (size_t)group * 8 * row_size;
        __m256i words = _mm256_i32gather_epi32((const int *)base, offsets, 1);
        words = _mm256_shuffle_epi8(words, reverse_each_word);
        _mm256_storeu_si256((__m256i *)(block + group * 8), words);
    }
}

/**
 * Set a 32x32 block of bits of the image
 * 
 * @param img The image being looked at
 * @param row_size Size of the row
 * @param i x-position of the block
 * @param j y-position of the block
 * @param block Block to swap a part of the image with
 * 
 * @return block of bits
 */
void set_block(uint8_t *img, const bytes_t row_size, uint32_t i, uint32_t j,
            uint32_t block[32]) {
                uint64_t byte_offset = j * row_size + (i/8);

                for (int row = 0; row < 32; row++) {

                    block[row] = byte_swap32(block[row]);

                    // Copy the block to a specific location in memory
                    memcpy(
                        img + byte_offset + row * row_size,
                        &block[row],
                        sizeof(uint32_t)
                    );
                }
}

// Convert each group of eight block words with PSHUFB, then write the strided
// rows with ordinary unaligned stores (AVX2 has no scatter store instruction).
void set_block_simd_io(uint8_t *img, const bytes_t row_size, uint32_t i, uint32_t j,
                       const uint32_t block[32]) {
    const size_t byte_offset = (size_t)j * row_size + i / 8;
    const __m256i reverse_each_word = _mm256_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    uint32_t rows[8];
    for (int group = 0; group < 4; ++group) {
        __m256i words = _mm256_loadu_si256((const __m256i *)(block + group * 8));
        words = _mm256_shuffle_epi8(words, reverse_each_word);
        _mm256_storeu_si256((__m256i *)rows, words);
        for (int r = 0; r < 8; ++r)
            memcpy(img + byte_offset + (size_t)(group * 8 + r) * row_size,
                   &rows[r], sizeof(uint32_t));
    }
}

static inline __m256i rotate_rows(__m256i value, __m256i count) {
    const __m256i all31 = _mm256_set1_epi32(31);
    const __m256i inverse = _mm256_and_si256(
        _mm256_sub_epi32(_mm256_set1_epi32(32), count), all31);
    return _mm256_or_si256(_mm256_sllv_epi32(value, count),
                           _mm256_srlv_epi32(value, inverse));
}

static inline __m256i shift_rows4(__m256i previous, __m256i current) {
    return _mm256_permute2x128_si256(previous, current, 0x21);
}

static inline __m256i mix_mask(__m256i here, __m256i from,
                               __m256i keep, __m256i take) {
    return _mm256_or_si256(_mm256_and_si256(here, keep),
                           _mm256_and_si256(from, take));
}

void rotate_block_DNC(uint32_t block[32]) {
    // Four vectors hold all rows. The column-mask stages follow team_C_p04;
    // the fused final shift and row rotation follow team_D_p03.
    __m256i v0 = _mm256_loadu_si256((const __m256i *)(block + 0));
    __m256i v1 = _mm256_loadu_si256((const __m256i *)(block + 8));
    __m256i v2 = _mm256_loadu_si256((const __m256i *)(block + 16));
    __m256i v3 = _mm256_loadu_si256((const __m256i *)(block + 24));

    // Initial row rotation: row r left by r+1 bits modulo 32.
    v0 = rotate_rows(v0, _mm256_setr_epi32(1,2,3,4,5,6,7,8));
    v1 = rotate_rows(v1, _mm256_setr_epi32(9,10,11,12,13,14,15,16));
    v2 = rotate_rows(v2, _mm256_setr_epi32(17,18,19,20,21,22,23,24));
    v3 = rotate_rows(v3, _mm256_setr_epi32(25,26,27,28,29,30,31,0));

    // Move selected column groups down by 16 rows.
    {
        __m256i old0=v0, old1=v1, old2=v2, old3=v3;
        v0 = _mm256_blend_epi16(old2, old0, 0xAA);
        v1 = _mm256_blend_epi16(old3, old1, 0xAA);
        v2 = _mm256_blend_epi16(old0, old2, 0xAA);
        v3 = _mm256_blend_epi16(old1, old3, 0xAA);
    }

    // Keep alternating bytes in place; move the other bytes down by 8 rows.
    {
        __m256i old0=v0, old1=v1, old2=v2, old3=v3;
        const __m256i keep = _mm256_set1_epi32((int)UINT32_C(0xFF00FF00));
        v0 = _mm256_blendv_epi8(old3, old0, keep);
        v1 = _mm256_blendv_epi8(old0, old1, keep);
        v2 = _mm256_blendv_epi8(old1, old2, keep);
        v3 = _mm256_blendv_epi8(old2, old3, keep);
    }

    // Move alternating nibbles down by 4 rows.
    {
        __m256i old0=v0, old1=v1, old2=v2, old3=v3;
        const __m256i keep = _mm256_set1_epi32((int)UINT32_C(0xF0F0F0F0));
        const __m256i take = _mm256_xor_si256(keep, _mm256_set1_epi32(-1));
        v0 = mix_mask(old0, shift_rows4(old3, old0), keep, take);
        v1 = mix_mask(old1, shift_rows4(old0, old1), keep, take);
        v2 = mix_mask(old2, shift_rows4(old1, old2), keep, take);
        v3 = mix_mask(old3, shift_rows4(old2, old3), keep, take);
    }

    // Move alternating two-bit groups down by 2 rows.
    {
        __m256i old0=v0, old1=v1, old2=v2, old3=v3;
        const __m256i keep = _mm256_set1_epi32((int)UINT32_C(0xCCCCCCCC));
        const __m256i take = _mm256_xor_si256(keep, _mm256_set1_epi32(-1));
        v0 = mix_mask(old0, _mm256_alignr_epi8(old0, shift_rows4(old3, old0), 8), keep, take);
        v1 = mix_mask(old1, _mm256_alignr_epi8(old1, shift_rows4(old0, old1), 8), keep, take);
        v2 = mix_mask(old2, _mm256_alignr_epi8(old2, shift_rows4(old1, old2), 8), keep, take);
        v3 = mix_mask(old3, _mm256_alignr_epi8(old3, shift_rows4(old2, old3), 8), keep, take);
    }

    // Fuse the final masked one-row shift with the global down-one shift:
    // result[r] = (stage[r-1] & AA...) | (stage[r-2] & 55...).
    // Both shifted sources use the same 4-row intermediate, saving a second
    // set of cross-vector permutes compared with separate stages.
    {
        __m256i old0=v0, old1=v1, old2=v2, old3=v3;
        const __m256i keep = _mm256_set1_epi32((int)UINT32_C(0xAAAAAAAA));
        const __m256i take = _mm256_xor_si256(keep, _mm256_set1_epi32(-1));
        __m256i s40=shift_rows4(old3, old0), s41=shift_rows4(old0, old1);
        __m256i s42=shift_rows4(old1, old2), s43=shift_rows4(old2, old3);
        __m256i sh10=_mm256_alignr_epi8(old0, s40, 12);
        __m256i sh11=_mm256_alignr_epi8(old1, s41, 12);
        __m256i sh12=_mm256_alignr_epi8(old2, s42, 12);
        __m256i sh13=_mm256_alignr_epi8(old3, s43, 12);
        __m256i sh20=_mm256_alignr_epi8(old0, s40, 8);
        __m256i sh21=_mm256_alignr_epi8(old1, s41, 8);
        __m256i sh22=_mm256_alignr_epi8(old2, s42, 8);
        __m256i sh23=_mm256_alignr_epi8(old3, s43, 8);
        v0=mix_mask(sh10,sh20,keep,take);
        v1=mix_mask(sh11,sh21,keep,take);
        v2=mix_mask(sh12,sh22,keep,take);
        v3=mix_mask(sh13,sh23,keep,take);
    }

    // Final row rotation by r bits.
    v0 = rotate_rows(v0, _mm256_setr_epi32(0,1,2,3,4,5,6,7));
    v1 = rotate_rows(v1, _mm256_setr_epi32(8,9,10,11,12,13,14,15));
    v2 = rotate_rows(v2, _mm256_setr_epi32(16,17,18,19,20,21,22,23));
    v3 = rotate_rows(v3, _mm256_setr_epi32(24,25,26,27,28,29,30,31));
    _mm256_storeu_si256((__m256i *)(block + 0), v0);
    _mm256_storeu_si256((__m256i *)(block + 8), v1);
    _mm256_storeu_si256((__m256i *)(block + 16), v2);
    _mm256_storeu_si256((__m256i *)(block + 24), v3);
}