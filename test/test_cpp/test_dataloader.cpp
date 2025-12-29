#include <stdio.h>
#include <tiny_infer/training/dataloader.h>

void test_dataloader(std::string data_path) {
    DataLoader loader;
    loader.load_file(data_path, 151643);
    printf("Number of sequences: %d", (int)loader.sequences.size());
    for (int i = 0; i < 2; i++) {
        printf("Sequence %d, %s", i, loader.sequences[i].to_string().c_str());
    }
}

int main() {
    test_dataloader("/u/bjb3az/qwen2.c/data/gsm8k-qwen/eval.bin");
    return 0;
}
