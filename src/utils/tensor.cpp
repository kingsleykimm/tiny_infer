#include <tiny_infer/utils/tensor.h>

namespace custom {

int Weight::device() const {
    if (!storage.defined()) {
        return -1;
    }
    return to_int_device(storage);
}

c10::ScalarType Weight::dtype() const {
    if (!storage.defined()) {
        return c10::ScalarType::Float;
    }
    return dtype_of(storage);
}

void Weight::to(int dev) {
    if (storage.defined()) {
        storage = storage.to(to_c10_device(dev));
    }
    if (scale_inv.has_value()) {
        scale_inv = scale_inv->to(to_c10_device(dev));
    }
}

void Weight::print() {
    printf("Weight name: %s\n", name.c_str());
    if (!storage.defined()) {
        printf("Weight storage: undefined\n");
        return;
    }
    printf("Weight shape: %s\n", c10::str(storage.sizes()).c_str());
    printf("Weight dtype: %s\n", type_to_string(dtype()).c_str());
}

}  // namespace custom
