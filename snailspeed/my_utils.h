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

#ifndef MY_UTILS_H
#define MY_UTILS_H

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef size_t bytes_t;

// Your utility functions go here
void get_block(uint8_t *img, const bytes_t row_size, uint32_t i, uint32_t j, uint32_t block[32]);
void get_block_simd_io(uint8_t *img, const bytes_t row_size, uint32_t i, uint32_t j, uint32_t block[32]);

void set_block(uint8_t *img, const bytes_t row_size, uint32_t i, uint32_t j,
             uint32_t block[32]);
void set_block_simd_io(uint8_t *img, const bytes_t row_size, uint32_t i, uint32_t j,
                       const uint32_t block[32]);

void rotate_block_DNC(uint32_t block[32]);

#endif  // MY_UTILS_H
