#include <iostream>
#include <cmath>
#include <algorithm>  // For std::max_element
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

// Local copies of weights/biases (non-const for HLS)
float rnn_weights_2d[HIDDEN_SIZE][INPUT_SIZE];
float rnn_bias_local[HIDDEN_SIZE];           
float fc_weights_2d[NUM_CLASSES][HIDDEN_SIZE];
float fc_bias_local[NUM_CLASSES];            

// Softmax function (applied per batch)
void softmax(float output[BATCH_SIZE][NUM_CLASSES]) {
    for (int b = 0; b < BATCH_SIZE; b++) {
        // Find max for numerical stability
        float max_val = *std::max_element(output[b], output[b] + NUM_CLASSES);
        
        // Compute exponentials and sum
        float exp_sum = 0.0f;
        for (int c = 0; c < NUM_CLASSES; c++) {
            output[b][c] = exp(output[b][c] - max_val);  // Prevents overflow
            exp_sum += output[b][c];
        }
        
        // Normalize to probabilities
        for (int c = 0; c < NUM_CLASSES; c++) {
            output[b][c] /= exp_sum;
        }
    }
}

void initialize_weights_biases() {
    // Convert RNN weights from flat array to 2D array
    for (int h = 0; h < HIDDEN_SIZE; h++) {
        rnn_bias_local[h] = rnn_bias[h];     
        for (int i = 0; i < INPUT_SIZE; i++) {
            rnn_weights_2d[h][i] = rnn_weights[h * INPUT_SIZE + i];
        }
    }
    
    // Convert FC weights and biases
    for (int c = 0; c < NUM_CLASSES; c++) {
        fc_bias_local[c] = fc_bias[c];       
        for (int h = 0; h < HIDDEN_SIZE; h++) {
            fc_weights_2d[c][h] = fc_weights[c * HIDDEN_SIZE + h];
        }
    }
}

// Forward pass for RNN (non-const arguments for HLS)
void rnn_forward(float input[BATCH_SIZE][SEQUENCE_LENGTH][INPUT_SIZE], 
                 float rnn_weights[HIDDEN_SIZE][INPUT_SIZE], 
                 float rnn_bias[HIDDEN_SIZE], 
                 float fc_weights[NUM_CLASSES][HIDDEN_SIZE], 
                 float fc_bias[NUM_CLASSES], 
                 float output[BATCH_SIZE][NUM_CLASSES]) {
    float hidden_state[BATCH_SIZE][HIDDEN_SIZE] = {0};

    for (int t = 0; t < SEQUENCE_LENGTH; t++) {
        for (int b = 0; b < BATCH_SIZE; b++) {
            for (int h = 0; h < HIDDEN_SIZE; h++) {
                float sum = rnn_bias[h];
                for (int i = 0; i < INPUT_SIZE; i++) {
                    sum += input[b][t][i] * rnn_weights[h][i];
                }
                hidden_state[b][h] = std::tanh(sum);
            }
        }
    }

    for (int b = 0; b < BATCH_SIZE; b++) {
        for (int c = 0; c < NUM_CLASSES; c++) {
            float sum = fc_bias[c];
            for (int h = 0; h < HIDDEN_SIZE; h++) {
                sum += hidden_state[b][h] * fc_weights[c][h];
            }
            output[b][c] = sum;
        }
    }
}

int main() {
    initialize_weights_biases();  // Copy weights/biases into local arrays
    
    float input[BATCH_SIZE][SEQUENCE_LENGTH][INPUT_SIZE] = {0};
    for (int t = 0; t < SEQUENCE_LENGTH; t++) {
        for (int i = 0; i < INPUT_SIZE; i++) {
            input[0][t][i] = image_data[t * INPUT_SIZE + i];
        }
    }

    float output[BATCH_SIZE][NUM_CLASSES] = {0};

    // Call RNN forward pass
    rnn_forward(input, rnn_weights_2d, rnn_bias_local, fc_weights_2d, fc_bias_local, output);

    // Apply Softmax to convert outputs to probabilities
    softmax(output);

    // Print probabilities
    std::cout << "Class Probabilities:" << std::endl;
    for (int c = 0; c < NUM_CLASSES; c++) {
        std::cout << "Class " << c << ": " << output[0][c] << std::endl;
    }

    // Find predicted class (index with highest probability)
    int predicted_class = std::max_element(output[0], output[0] + NUM_CLASSES) - output[0];
    std::cout << "\nPredicted Class: " << predicted_class << std::endl;

    return 0;
}