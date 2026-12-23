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

#include "../utils/utils.h"
#include "my_utils.h"

// Rotates a bit array clockwise 90 degrees.
//
// The bit array is of `N` by `N` bits where N is a multiple of 64
void rotate_bit_matrix(uint8_t *img, const bits_t N) {
  // Group nearby 32x32 block cycles into 128-bit traversal tiles.
  // Get the number of bytes per row in `img`
  const uint32_t row_size = bits_to_bytes(N);

  const uint32_t half = N / 2;
  const uint32_t tile_bits = 128;
  uint32_t w, h, quadrant;
  for (uint32_t h_tile = 0; h_tile < half; h_tile += tile_bits) {
    for (uint32_t w_tile = 0; w_tile < half; w_tile += tile_bits) {
      for (h = h_tile; h < half && h < h_tile + tile_bits; h += 32) {
        for (w = w_tile; w < half && w < w_tile + tile_bits; w += 32) {
          // One block cycle ahead, the rotated destinations touch new rows.
          // Prefetch those rows while the current blocks are being rotated.
          const uint32_t lookahead = tile_bits == 128 ? 32 : 128;
          const uint32_t future_w = w + lookahead;
          if (future_w < N / 2) {
            const uint8_t *right = img + (size_t)future_w * row_size
                + (N - h - 32) / 8;
            const uint8_t *left = img + (N - future_w - 32) * row_size + h / 8;
            for (uint32_t row = 0; row < 32; row++) {
              __builtin_prefetch(right + (size_t)row * row_size, 0, 3);
              __builtin_prefetch(left + (size_t)row * row_size, 0, 3);
            }
          }

          uint32_t i = w, j = h;
          uint32_t buffers[2][32];
          uint32_t *current = buffers[0];
          uint32_t *next = buffers[1];
          get_block_simd_io(img, row_size, i, j, current);

          // Move a bit from one quadrant to the next and do this
          // for all 4 quadrants of the `img`
          for (quadrant = 0; quadrant < 4; quadrant++) {
            uint32_t next_i = N - j - 32, next_j = i;
            // Preserve the destination before overwriting it. The last destination
            // is the starting block, which was already loaded before the cycle.
            if (quadrant < 3) {
              get_block_simd_io(img, row_size, next_i, next_j, next);
            }

            // Rotate block with divide and conquer.
            rotate_block_DNC(current);
            set_block_simd_io(img, row_size, next_i, next_j, current);

            uint32_t *old = current;
            current = next;
            next = old;

            // Update the `i` and `j` with the next quadrant's values and
            // the `next_i` and `next_j` will get the new destination values
            i = next_i;
            j = next_j;
          }
        }
      }
    }
  }

  return;
}
