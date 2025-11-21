#include <iostream>
#include <cmath>
#include "rnn_weights.h"
#include "rnn_bias.h"
#include "fc_weights.h"
#include "fc_bias.h"
#include "image_data.h"

// Define constants
#define BATCH_SIZE 1
#define SEQUENCE_LENGTH 32
#define INPUT_SIZE 96
#define HIDDEN_SIZE 128
#define NUM_CLASSES 10

// Function to print the output
void print_output(float output[BATCH_SIZE][NUM_CLASSES]) {
    std::cout << "Output:\n";
    for (int b = 0; b < BATCH_SIZE; b++) {
        for (int c = 0; c < NUM_CLASSES; c++) {
            std::cout << "Class " << c << ": " << output[b][c] << "\n";
        }
    }
}

// Softmax function for testing (to get predicted class)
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

// Find the index of the maximum value (predicted class)
int find_max_index(float* arr, int len) {
    int max_idx = 0;
    float max_val = arr[0];
    for (int i = 1; i < len; i++) {
        if (arr[i] > max_val) {
            max_val = arr[i];
            max_idx = i;
        }
    }
    return max_idx;
}

int main() {
    // Initialize input and output arrays
    float input[BATCH_SIZE][SEQUENCE_LENGTH][INPUT_SIZE] = {0};
    float output[BATCH_SIZE][NUM_CLASSES] = {0};

    // Fill the input with some test data (e.g., image data from a dataset)
    for (int t = 0; t < SEQUENCE_LENGTH; t++) {
        for (int i = 0; i < INPUT_SIZE; i++) {
            input[0][t][i] = image_data[t * INPUT_SIZE + i];  // Image data is assumed to be in image_data.h
        }
    }

    // Call the top-level function (this is where the HLS function is called)
    rnn_hls(input, output);

    // Print the output (for simulation/debugging purposes)
    print_output(output);

    // Apply softmax to the output (not typically synthesized, use for verification)
    softmax(output);

    // Print the softmax output (for simulation/debugging purposes)
    std::cout << "Softmax Output:\n";
    print_output(output);

    // Get the predicted class
    int predicted_class = find_max_index(output[0], NUM_CLASSES);
    std::cout << "Predicted Class: " << predicted_class << std::endl;

    return 0;
}
