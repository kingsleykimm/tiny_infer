#pragma once

#include "mlp.h"

struct SharedExpert : MLP {
    custom::Weight gate_weight;
};
