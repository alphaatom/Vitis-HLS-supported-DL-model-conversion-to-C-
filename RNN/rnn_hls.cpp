#include <cmath>
#include "rnn_weights.h"
#include "rnn_bias.h"
#include "fc_weights.h"
#include "fc_bias.h"
#include "image_data.h"

#define BATCH_SIZE 1
#define SEQUENCE_LENGTH 32
#define INPUT_SIZE 96
#define HIDDEN_SIZE 128
#define NUM_CLASSES 10

// Local copies of weights/biases
float rnn_weights_2d[HIDDEN_SIZE][INPUT_SIZE];
float rnn_bias_local[HIDDEN_SIZE];
float fc_weights_2d[NUM_CLASSES][HIDDEN_SIZE];
float fc_bias_local[NUM_CLASSES];

// Initialize weights and biases into 2D format
void initialize_weights_biases() {
    for (int h = 0; h < HIDDEN_SIZE; h++) {
        rnn_bias_local[h] = rnn_bias[h];
        for (int i = 0; i < INPUT_SIZE; i++) {
            rnn_weights_2d[h][i] = rnn_weights[h * INPUT_SIZE + i];
        }
    }

    for (int c = 0; c < NUM_CLASSES; c++) {
        fc_bias_local[c] = fc_bias[c];
        for (int h = 0; h < HIDDEN_SIZE; h++) {
            fc_weights_2d[c][h] = fc_weights[c * HIDDEN_SIZE + h];
        }
    }
}

// RNN forward pass (for HLS synthesis)
void rnn_forward_hls(
    float input[BATCH_SIZE][SEQUENCE_LENGTH][INPUT_SIZE],
    float output[BATCH_SIZE][NUM_CLASSES]
) {
#pragma HLS ARRAY_PARTITION variable=input complete dim=3
#pragma HLS ARRAY_PARTITION variable=output complete dim=2

    float hidden_state[BATCH_SIZE][HIDDEN_SIZE] = {0};

    // Time steps
    for (int t = 0; t < SEQUENCE_LENGTH; t++) {
        for (int b = 0; b < BATCH_SIZE; b++) {
            for (int h = 0; h < HIDDEN_SIZE; h++) {
#pragma HLS PIPELINE II=1
                float sum = rnn_bias_local[h];
                for (int i = 0; i < INPUT_SIZE; i++) {
                    sum += input[b][t][i] * rnn_weights_2d[h][i];
                }
                hidden_state[b][h] = std::tanh(sum);
            }
        }
    }

    // Fully connected layer
    for (int b = 0; b < BATCH_SIZE; b++) {
        for (int c = 0; c < NUM_CLASSES; c++) {
            float sum = fc_bias_local[c];
            for (int h = 0; h < HIDDEN_SIZE; h++) {
                sum += hidden_state[b][h] * fc_weights_2d[c][h];
            }
            output[b][c] = sum;
        }
    }
}

// Apply softmax (not typically synthesized — use in testbench only)
void softmax(float output[BATCH_SIZE][NUM_CLASSES]) {
    for (int b = 0; b < BATCH_SIZE; b++) {
        float max_val = output[b][0];
        for (int c = 1; c < NUM_CLASSES; c++) {
            if (output[b][c] > max_val)
                max_val = output[b][c];
        }

        float exp_sum = 0.0f;
        for (int c = 0; c < NUM_CLASSES; c++) {
            output[b][c] = std::exp(output[b][c] - max_val);
            exp_sum += output[b][c];
        }

        for (int c = 0; c < NUM_CLASSES; c++) {
            output[b][c] /= exp_sum;
        }
    }
}

// HLS top-level function
extern "C" {
void rnn_hls(float input[BATCH_SIZE][SEQUENCE_LENGTH][INPUT_SIZE],
             float output[BATCH_SIZE][NUM_CLASSES]) {
#pragma HLS INTERFACE m_axi port=input offset=slave bundle=gmem
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=gmem
#pragma HLS INTERFACE s_axilite port=input  bundle=control
#pragma HLS INTERFACE s_axilite port=output bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    initialize_weights_biases();
    rnn_forward_hls(input, output);
}
}
