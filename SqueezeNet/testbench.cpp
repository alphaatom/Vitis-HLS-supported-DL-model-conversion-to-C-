#include "squeezenet_headers\squeezenet_params_impl.cpp"

extern void squeezenet_inference(float image[INPUT_CHANNELS][INPUT_HEIGHT][INPUT_WIDTH],
                                 float probs[NUM_CLASSES]);

int main() {
    static float input_image[INPUT_CHANNELS][INPUT_HEIGHT][INPUT_WIDTH];
    static float output_probs[NUM_CLASSES];

    // Example input: fill with a normalized dummy image
    for (int c = 0; c < INPUT_CHANNELS; c++) {
        for (int i = 0; i < INPUT_HEIGHT; i++) {
            for (int j = 0; j < INPUT_WIDTH; j++) {
                input_image[c][i][j] = 0.0f;  // Simulate a zeroed input image
            }
        }
    }

    squeezenet_inference(input_image, output_probs);

    return 0;
}
