#include "../../utils/cublas_common.h"
/*
Quoted from Cutlass documentation: 
The Kernel API is the entry point for a grid of thread blocks that may or may not be organized in a cluster. 
It is the composition point for fusing back-to-back GEMMs, epilogues, and/or other operations.
*/