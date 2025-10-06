#include "../qwen2c/model/model.h"

void test_model_loader() {

    const std::string model_path = "/u/bjb3az/qwen2.c/models/Qwen2.5-0.5B-Instruct-ggml.bin";
    auto model = load_model(model_path, 0);
    model->print();
}

void test_model_loader_cuda() {
    const std::string model_path = "/u/bjb3az/qwen2.c/models/Qwen2.5-0.5B-Instruct-ggml.bin";
    auto model = load_model(model_path, 1);
    model->print();
}

int main(int argc, const char ** argv) {
    test_model_loader_cuda();
}
