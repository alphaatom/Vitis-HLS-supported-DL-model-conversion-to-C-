// testbench.cpp

#include <iostream>
#include "autoencoder_hls.h"

int main() {
    float input[1][3][32][32];
    float output[1][3][28][28];

    float encoder_w1[16][3][3][3] = {0};
    float encoder_b1[16] = {0};
    float decoder_w1[3][16][3][3] = {0};
    float decoder_b1[3] = {0};

    // Dummy input image
    for (int c = 0; c < 3; c++)
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 32; j++)
                input[0][c][i][j] = (float)(i * j % 255) / 255.0;

    // Dummy weights
    for (int f = 0; f < 16; f++)
        for (int c = 0; c < 3; c++)
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    encoder_w1[f][c][i][j] = 0.1f;

    for (int f = 0; f < 3; f++)
        for (int c = 0; c < 16; c++)
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    decoder_w1[f][c][i][j] = 0.1f;

    autoencoder(input, output, encoder_w1, encoder_b1, decoder_w1, decoder_b1);

    // Print output
    for (int c = 0; c < 3; c++) {
        for (int i = 0; i < 28; i++) {
            for (int j = 0; j < 28; j++) {
                std::cout << output[0][c][i][j] << " ";
            }
            std::cout << "\n";
        }
        std::cout << "--------\n";
    }

    return 0;
}
