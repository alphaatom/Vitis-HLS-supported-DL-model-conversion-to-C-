// main.cpp
#include <iostream>
#include <cmath>
#include <algorithm>
#include "squeezenet_headers\squeezenet_config.h"
#include "squeezenet_headers\squeezenet_params.h"
#include "image_data.h"


// -----------------------------------------------------------------------------
// Helpers: ReLU, Softmax, Argmax
// -----------------------------------------------------------------------------
inline float relu(float x) { return x > 0 ? x : 0; }

template<int C>
void softmax(float x[C]) {
    float m = *std::max_element(x, x + C);
    float s = 0;
    for(int i = 0; i < C; i++) {
        x[i] = std::exp(x[i] - m);
        s += x[i];
    }
    for(int i = 0; i < C; i++) x[i] /= s;
}

template<int C>
int argmax(const float x[C]) {
    return std::distance(x, std::max_element(x, x + C));
}

// -----------------------------------------------------------------------------
// Convolutions
// -----------------------------------------------------------------------------
template<int IN_CH, int OUT_CH>
void conv3x3(
    const float in[IN_CH][INPUT_HEIGHT][INPUT_WIDTH],
    const float weight[OUT_CH][IN_CH][3][3],
    const float bias[OUT_CH],
    float out[OUT_CH][INPUT_HEIGHT][INPUT_WIDTH]
) {
    for(int oc = 0; oc < OUT_CH; oc++) {
        for(int i = 0; i < INPUT_HEIGHT; i++) {
            for(int j = 0; j < INPUT_WIDTH; j++) {
                float sum = bias[oc];
                for(int ic = 0; ic < IN_CH; ic++) {
                    for(int ki = 0; ki < 3; ki++) {
                        for(int kj = 0; kj < 3; kj++) {
                            int ii = i + ki - 1, jj = j + kj - 1;
                            if (ii >= 0 && ii < INPUT_HEIGHT && jj >= 0 && jj < INPUT_WIDTH) {
                                sum += in[ic][ii][jj] * weight[oc][ic][ki][kj];
                            }
                        }
                    }
                }
                out[oc][i][j] = relu(sum);
            }
        }
    }
}

template<int IN_CH, int OUT_CH>
void conv1x1(
    const float in[IN_CH][INPUT_HEIGHT][INPUT_WIDTH],
    const float weight[OUT_CH][IN_CH][1][1],
    const float bias[OUT_CH],
    float out[OUT_CH][INPUT_HEIGHT][INPUT_WIDTH]
) {
    for(int oc = 0; oc < OUT_CH; oc++) {
        for(int i = 0; i < INPUT_HEIGHT; i++) {
            for(int j = 0; j < INPUT_WIDTH; j++) {
                float sum = bias[oc];
                for(int ic = 0; ic < IN_CH; ic++) {
                    sum += in[ic][i][j] * weight[oc][ic][0][0];
                }
                out[oc][i][j] = relu(sum);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Fire Module
// -----------------------------------------------------------------------------
template<int IN_CH, int SQ_CH, int E1_CH, int E3_CH>
void fire_module(
    const float in[IN_CH][INPUT_HEIGHT][INPUT_WIDTH],
    const float sq_w[SQ_CH][IN_CH][1][1],
    const float sq_b[SQ_CH],
    const float e1_w[E1_CH][SQ_CH][1][1],
    const float e1_b[E1_CH],
    const float e3_w[E3_CH][SQ_CH][3][3],
    const float e3_b[E3_CH],
    float out[E1_CH + E3_CH][INPUT_HEIGHT][INPUT_WIDTH]
) {
    static float sq_out[SQ_CH][INPUT_HEIGHT][INPUT_WIDTH];
    static float e1_out[E1_CH][INPUT_HEIGHT][INPUT_WIDTH];
    static float e3_out[E3_CH][INPUT_HEIGHT][INPUT_WIDTH];

    conv1x1<IN_CH, SQ_CH>(in,    sq_w,   sq_b,   sq_out);
    conv1x1<SQ_CH, E1_CH>(sq_out, e1_w,   e1_b,   e1_out);
    conv3x3<SQ_CH, E3_CH>(sq_out, e3_w,   e3_b,   e3_out);

    // Concatenate expand1x1 and expand3x3
    for(int c = 0; c < E1_CH; c++)
      for(int i = 0; i < INPUT_HEIGHT; i++)
        for(int j = 0; j < INPUT_WIDTH; j++)
          out[c][i][j] = e1_out[c][i][j];

    for(int c = 0; c < E3_CH; c++)
      for(int i = 0; i < INPUT_HEIGHT; i++)
        for(int j = 0; j < INPUT_WIDTH; j++)
          out[E1_CH + c][i][j] = e3_out[c][i][j];
}

// -----------------------------------------------------------------------------
// Global Average Pooling
// -----------------------------------------------------------------------------
template<int C>
void global_avg_pool(
    const float in[C][INPUT_HEIGHT][INPUT_WIDTH],
    float out[C]
) {
    const int N = INPUT_HEIGHT * INPUT_WIDTH;
    for(int c = 0; c < C; c++) {
        float sum = 0;
        for(int i = 0; i < INPUT_HEIGHT; i++)
          for(int j = 0; j < INPUT_WIDTH; j++)
            sum += in[c][i][j];
        out[c] = sum / N;
    }
}

// -----------------------------------------------------------------------------
// main(): assemble the network & run a dummy inference
// -----------------------------------------------------------------------------
int main() {
    // 1) Dummy input (replace with your image_data array if you have one)
    static float input_image[INPUT_CHANNELS][INPUT_HEIGHT][INPUT_WIDTH];
    
    memcpy(input_image, image_data, sizeof(input_image));

    // 2) Buffers for each layer
    static float conv0_out[64][INPUT_HEIGHT][INPUT_WIDTH];
    static float fire2_out[128][INPUT_HEIGHT][INPUT_WIDTH]; // actually 16→64+64=128
    static float fire3_out[128][INPUT_HEIGHT][INPUT_WIDTH];
    static float fire4_out[256][INPUT_HEIGHT][INPUT_WIDTH];
    static float fire5_out[256][INPUT_HEIGHT][INPUT_WIDTH];
    static float fire6_out[384][INPUT_HEIGHT][INPUT_WIDTH];
    static float fire7_out[384][INPUT_HEIGHT][INPUT_WIDTH];
    static float fire8_out[512][INPUT_HEIGHT][INPUT_WIDTH];
    static float fire9_out[512][INPUT_HEIGHT][INPUT_WIDTH];
    static float classifier_out[NUM_CLASSES][INPUT_HEIGHT][INPUT_WIDTH];
    float logits    [NUM_CLASSES];
    float probs     [NUM_CLASSES];

    // 3) Forward
    // 3.1 Initial conv
    conv3x3<INPUT_CHANNELS,64>(
      input_image,
      features_0_weight,
      features_0_bias,
      conv0_out
    );

    // 3.2 Fire modules (indices from PyTorch: 3,4,6,7,9,10,11,12)
    fire_module< 64, 16, 64, 64>(
      conv0_out,
      features_3_squeeze_weight, features_3_squeeze_bias,
      features_3_expand1x1_weight, features_3_expand1x1_bias,
      features_3_expand3x3_weight, features_3_expand3x3_bias,
      fire2_out
    );

    fire_module<128, 16, 64, 64>(
      fire2_out,
      features_4_squeeze_weight, features_4_squeeze_bias,
      features_4_expand1x1_weight, features_4_expand1x1_bias,
      features_4_expand3x3_weight, features_4_expand3x3_bias,
      fire3_out
    );

    fire_module<128, 32,128,128>(
      fire3_out,
      features_6_squeeze_weight, features_6_squeeze_bias,
      features_6_expand1x1_weight, features_6_expand1x1_bias,
      features_6_expand3x3_weight, features_6_expand3x3_bias,
      fire4_out
    );

    fire_module<256, 32,128,128>(
      fire4_out,
      features_7_squeeze_weight, features_7_squeeze_bias,
      features_7_expand1x1_weight, features_7_expand1x1_bias,
      features_7_expand3x3_weight, features_7_expand3x3_bias,
      fire5_out
    );

    fire_module<256, 48,192,192>(
      fire5_out,
      features_9_squeeze_weight, features_9_squeeze_bias,
      features_9_expand1x1_weight, features_9_expand1x1_bias,
      features_9_expand3x3_weight, features_9_expand3x3_bias,
      fire6_out
    );

    fire_module<384, 48,192,192>(
      fire6_out,
      features_10_squeeze_weight, features_10_squeeze_bias,
      features_10_expand1x1_weight, features_10_expand1x1_bias,
      features_10_expand3x3_weight, features_10_expand3x3_bias,
      fire7_out
    );

    fire_module<384, 64,256,256>(
      fire7_out,
      features_11_squeeze_weight, features_11_squeeze_bias,
      features_11_expand1x1_weight, features_11_expand1x1_bias,
      features_11_expand3x3_weight, features_11_expand3x3_bias,
      fire8_out
    );

    fire_module<512, 64,256,256>(
      fire8_out,
      features_12_squeeze_weight, features_12_squeeze_bias,
      features_12_expand1x1_weight, features_12_expand1x1_bias,
      features_12_expand3x3_weight, features_12_expand3x3_bias,
      fire9_out
    );

    // 3.3 Final classifier 1×1 conv
    conv1x1<512,NUM_CLASSES>(
      fire9_out,
      classifier_1_weight,
      classifier_1_bias,
      classifier_out
    );

    // 3.4 Global average pool → logits
    global_avg_pool<NUM_CLASSES>(classifier_out, logits);

    // 3.5 Softmax → probabilities
    std::copy(logits, logits + NUM_CLASSES, probs);
    softmax<NUM_CLASSES>(probs);

    // 4) Report
    int pred = argmax<NUM_CLASSES>(probs);
    std::cout << "Predicted class: " << pred << "\n";
    std::cout << "Probabilities:\n";
    for(int i=0; i<NUM_CLASSES; i++){
      std::cout << "  ["<<i<<"] = "<< probs[i] << "\n";
    }

    return 0;
}
