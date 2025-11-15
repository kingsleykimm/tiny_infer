#include <stdio.h>

#include "qwen2c/model/model.h"
int main(int argc, const char ** argv) {
    printf("Beginning inference testing");
    std::string model_path = (std::string) argv[0];
    int device = atoi(argv[1]);
    std::string data_path = (std::string)(argv[2]);
    // args: load in a model path + 

    // std::unique_ptr<Model> model = load_model(model_path, device);

    // load in the data using dataloader, and then we need some sort of batch


    
}
