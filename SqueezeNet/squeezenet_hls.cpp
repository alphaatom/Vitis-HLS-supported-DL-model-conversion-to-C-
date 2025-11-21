// ============================
// squeezenet_hls.cpp (HLS Synthesizable Inference Code)
// ============================
#include "squeezenet_headers\squeezenet_config.h"
#include "squeezenet_headers\squeezenet_params.h"
#include <math.h>

// Helper: Softmax
void softmax(float x[NUM_CLASSES]) {
#pragma HLS INLINE
    float max_val = x[0];
    for (int i = 1; i < NUM_CLASSES; i++) {
#pragma HLS UNROLL
        if (x[i] > max_val) max_val = x[i];
    }

    float sum = 0.0f;
    for (int i = 0; i < NUM_CLASSES; i++) {
#pragma HLS UNROLL
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }

    for (int i = 0; i < NUM_CLASSES; i++) {
#pragma HLS UNROLL
        x[i] /= sum;
    }
}

// Helper: Global Average Pooling
void global_avg_pool(const float in[NUM_CLASSES][INPUT_HEIGHT][INPUT_WIDTH], float out[NUM_CLASSES]) {
#pragma HLS INLINE
    for (int c = 0; c < NUM_CLASSES; c++) {
#pragma HLS UNROLL
        float sum = 0.0f;
        for (int i = 0; i < INPUT_HEIGHT; i++) {
            for (int j = 0; j < INPUT_WIDTH; j++) {
#pragma HLS PIPELINE II=1
                sum += in[c][i][j];
            }
        }
        out[c] = sum / (INPUT_HEIGHT * INPUT_WIDTH);
    }
}

template<int IN_CH, int OUT_CH, int SIZE>
void conv3x3(float in[IN_CH][SIZE][SIZE],
             float weight[OUT_CH][IN_CH][3][3],
             float bias[OUT_CH],
             float out[OUT_CH][SIZE][SIZE]) {
#pragma HLS INLINE off
    for (int oc = 0; oc < OUT_CH; ++oc) {
        for (int i = 0; i < SIZE; ++i) {
            for (int j = 0; j < SIZE; ++j) {
#pragma HLS PIPELINE II=1
                float sum = bias[oc];
                for (int ic = 0; ic < IN_CH; ++ic) {
                    for (int ki = -1; ki <= 1; ++ki) {
                        for (int kj = -1; kj <= 1; ++kj) {
                            int ni = i + ki;
                            int nj = j + kj;
                            if (ni >= 0 && ni < SIZE && nj >= 0 && nj < SIZE)
                                sum += in[ic][ni][nj] * weight[oc][ic][ki + 1][kj + 1];
                        }
                    }
                }
                out[oc][i][j] = sum;
            }
        }
    }
}

template<int IN_CH, int OUT_CH, int SIZE>
void conv1x1(float in[IN_CH][SIZE][SIZE],
             float weight[OUT_CH][IN_CH][1][1],
             float bias[OUT_CH],
             float out[OUT_CH][SIZE][SIZE]) {
#pragma HLS INLINE off
    for (int oc = 0; oc < OUT_CH; ++oc) {
        for (int i = 0; i < SIZE; ++i) {
            for (int j = 0; j < SIZE; ++j) {
#pragma HLS PIPELINE II=1
                float sum = bias[oc];
                for (int ic = 0; ic < IN_CH; ++ic) {
                    sum += in[ic][i][j] * weight[oc][ic][0][0];
                }
                out[oc][i][j] = sum;
            }
        }
    }
}

template<int IN_CH, int S1_CH, int E1_CH, int E3_CH, int SIZE>
void fire_module(
    float in[IN_CH][SIZE][SIZE],
    float squeeze_w[S1_CH][IN_CH][1][1],
    float squeeze_b[S1_CH],
    float expand1x1_w[E1_CH][S1_CH][1][1],
    float expand1x1_b[E1_CH],
    float expand3x3_w[E3_CH][S1_CH][3][3],
    float expand3x3_b[E3_CH],
    float out[(E1_CH + E3_CH)][SIZE][SIZE]
) {
#pragma HLS INLINE off

    float squeeze_out[S1_CH][SIZE][SIZE];
#pragma HLS ARRAY_PARTITION variable=squeeze_out complete dim=1

    float expand1x1_out[E1_CH][SIZE][SIZE];
    float expand3x3_out[E3_CH][SIZE][SIZE];

    conv1x1<IN_CH, S1_CH, SIZE>(in, squeeze_w, squeeze_b, squeeze_out);
    conv1x1<S1_CH, E1_CH, SIZE>(squeeze_out, expand1x1_w, expand1x1_b, expand1x1_out);
    conv3x3<S1_CH, E3_CH, SIZE>(squeeze_out, expand3x3_w, expand3x3_b, expand3x3_out);

    // OUT_CH is replaced with E1_CH + E3_CH for clarity
    for (int oc = 0; oc < (E1_CH + E3_CH); ++oc) {
        for (int i = 0; i < SIZE; ++i) {
            for (int j = 0; j < SIZE; ++j) {
#pragma HLS PIPELINE II=1
                if (oc < E1_CH)
                    out[oc][i][j] = expand1x1_out[oc][i][j];
                else
                    out[oc][i][j] = expand3x3_out[oc - E1_CH][i][j];
            }
        }
    }
}


// Top-level function for HLS
void squeezenet_inference(
    float image[INPUT_CHANNELS][INPUT_HEIGHT][INPUT_WIDTH],
    float probs[NUM_CLASSES]) {

#pragma HLS INTERFACE m_axi port=image offset=slave bundle=gmem
#pragma HLS INTERFACE m_axi port=probs offset=slave bundle=gmem
#pragma HLS INTERFACE s_axilite port=return bundle=control

    // Buffers
    static float conv0_out[64][INPUT_HEIGHT][INPUT_WIDTH];
    static float fire2_out[128][INPUT_HEIGHT][INPUT_WIDTH];
    static float fire3_out[128][INPUT_HEIGHT][INPUT_WIDTH];
    static float fire4_out[256][INPUT_HEIGHT][INPUT_WIDTH];
    static float fire5_out[256][INPUT_HEIGHT][INPUT_WIDTH];
    static float fire6_out[384][INPUT_HEIGHT][INPUT_WIDTH];
    static float fire7_out[384][INPUT_HEIGHT][INPUT_WIDTH];
    static float fire8_out[512][INPUT_HEIGHT][INPUT_WIDTH];
    static float fire9_out[512][INPUT_HEIGHT][INPUT_WIDTH];
    static float classifier_out[NUM_CLASSES][INPUT_HEIGHT][INPUT_WIDTH];
    float logits[NUM_CLASSES];

#pragma HLS ARRAY_PARTITION variable=logits complete dim=1

    conv3x3<INPUT_CHANNELS,64>(image, features_0_weight, features_0_bias, conv0_out);
    fire_module< 64, 16, 64, 64>(conv0_out, features_3_squeeze_weight, features_3_squeeze_bias, features_3_expand1x1_weight, features_3_expand1x1_bias, features_3_expand3x3_weight, features_3_expand3x3_bias, fire2_out);
    fire_module<128, 16, 64, 64>(fire2_out, features_4_squeeze_weight, features_4_squeeze_bias, features_4_expand1x1_weight, features_4_expand1x1_bias, features_4_expand3x3_weight, features_4_expand3x3_bias, fire3_out);
    fire_module<128, 32,128,128>(fire3_out, features_6_squeeze_weight, features_6_squeeze_bias, features_6_expand1x1_weight, features_6_expand1x1_bias, features_6_expand3x3_weight, features_6_expand3x3_bias, fire4_out);
    fire_module<256, 32,128,128>(fire4_out, features_7_squeeze_weight, features_7_squeeze_bias, features_7_expand1x1_weight, features_7_expand1x1_bias, features_7_expand3x3_weight, features_7_expand3x3_bias, fire5_out);
    fire_module<256, 48,192,192>(fire5_out, features_9_squeeze_weight, features_9_squeeze_bias, features_9_expand1x1_weight, features_9_expand1x1_bias, features_9_expand3x3_weight, features_9_expand3x3_bias, fire6_out);
    fire_module<384, 48,192,192>(fire6_out, features_10_squeeze_weight, features_10_squeeze_bias, features_10_expand1x1_weight, features_10_expand1x1_bias, features_10_expand3x3_weight, features_10_expand3x3_bias, fire7_out);
    fire_module<384, 64,256,256>(fire7_out, features_11_squeeze_weight, features_11_squeeze_bias, features_11_expand1x1_weight, features_11_expand1x1_bias, features_11_expand3x3_weight, features_11_expand3x3_bias, fire8_out);
    fire_module<512, 64,256,256>(fire8_out, features_12_squeeze_weight, features_12_squeeze_bias, features_12_expand1x1_weight, features_12_expand1x1_bias, features_12_expand3x3_weight, features_12_expand3x3_bias, fire9_out);

    conv1x1<512, NUM_CLASSES>(fire9_out, classifier_1_weight, classifier_1_bias, classifier_out);
    global_avg_pool(classifier_out, logits);
    softmax(logits);

    for (int i = 0; i < NUM_CLASSES; i++) {
#pragma HLS UNROLL
        probs[i] = logits[i];
    }
}
