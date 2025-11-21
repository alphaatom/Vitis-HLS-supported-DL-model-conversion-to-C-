// autoencoder_hls.cpp

#include "autoencoder_hls.h"

// Helper function for ReLU activation
void relu(float input[1][16][32][32]) {
    for (int b = 0; b < 1; b++) {
        for (int c = 0; c < 16; c++) {
            for (int i = 0; i < 32; i++) {
                for (int j = 0; j < 32; j++) {
                    if (input[b][c][i][j] < 0) input[b][c][i][j] = 0;
                }
            }
        }
    }
}

// Helper function for 2D Convolution
void conv2d(float input[1][3][32][32],
            float output[1][16][30][30],
            float weights[16][3][3][3],
            float bias[16]) {
#pragma HLS PIPELINE
    for (int f = 0; f < 16; f++) {
#pragma HLS UNROLL
        for (int i = 0; i < 30; i++) {
#pragma HLS UNROLL
            for (int j = 0; j < 30; j++) {
                float sum = bias[f];
                for (int c = 0; c < 3; c++) {
                    for (int ki = 0; ki < 3; ki++) {
                        for (int kj = 0; kj < 3; kj++) {
#pragma HLS UNROLL
                            sum += input[0][c][i + ki][j + kj] * weights[f][c][ki][kj];
                        }
                    }
                }
                output[0][f][i][j] = sum;
            }
        }
    }
}

// Top-level function for the Autoencoder
void autoencoder(float input[1][3][32][32],
                 float output[1][3][28][28],
                 float encoder_w1[16][3][3][3], float encoder_b1[16],
                 float decoder_w1[3][16][3][3], float decoder_b1[3]) {
#pragma HLS INTERFACE ap_none port=input
#pragma HLS INTERFACE ap_none port=output
#pragma HLS INTERFACE ap_none port=encoder_w1
#pragma HLS INTERFACE ap_none port=encoder_b1
#pragma HLS INTERFACE ap_none port=decoder_w1
#pragma HLS INTERFACE ap_none port=decoder_b1

    float enc_out[1][16][30][30];
    float dec_out[1][3][28][28];

    conv2d(input, enc_out, encoder_w1, encoder_b1); // Apply encoder convolution
    relu(enc_out);  // Apply ReLU activation after encoding

    // Decoder: Apply convolution using decoder weights
    for (int f = 0; f < 3; f++) {
#pragma HLS UNROLL
        for (int i = 0; i < 28; i++) {
#pragma HLS UNROLL
            for (int j = 0; j < 28; j++) {
                float sum = decoder_b1[f];
                for (int c = 0; c < 16; c++) {
                    for (int ki = 0; ki < 3; ki++) {
                        for (int kj = 0; kj < 3; kj++) {
#pragma HLS UNROLL
                            sum += enc_out[0][c][i + ki][j + kj] * decoder_w1[f][c][ki][kj];
                        }
                    }
                }
                dec_out[0][f][i][j] = sum;
            }
        }
    }

    // Copy final output to the output array
    for (int b = 0; b < 1; b++) {
#pragma HLS UNROLL
        for (int c = 0; c < 3; c++) {
#pragma HLS UNROLL
            for (int i = 0; i < 28; i++) {
                for (int j = 0; j < 28; j++) {
                    output[b][c][i][j] = dec_out[b][c][i][j];
                }
            }
        }
    }
}
