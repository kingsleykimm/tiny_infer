#pragma once
#include <driver_types.h>
#include <tiny_infer/utils/error.hpp>
#include <tiny_infer/jit/utils/common.hpp>
#include <cuda.h>


using KernelHandle = CUfunction;

using LaunchConfigHandle = CUlaunchConfig;
using LibraryHandle = CUmodule;

template<typename ...Args>
CUresult launch_kernel(KernelHandle& kernel, const LaunchConfigHandle& launch_config, Args&&... args) {
    // array of void pointers, args... expands the parameter pack, and takes per-addresses
    // const_cast needed because CUDA API takes void** but doesn't modify the data
    void* kernelParams[] = {const_cast<void*>(static_cast<const void*>(&args))...};
    return cuLaunchKernelEx(&launch_config, kernel, kernelParams, nullptr);
}

inline LaunchConfigHandle create_launch_config(
    KernelHandle& kernel,
    const int& smem_size,
    const dim3& blockDim, const dim3& gridDim,
    const uint32_t& num_multicast,
    cudaStream_t stream
) {
    if (smem_size > 0) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    }
    LaunchConfigHandle launch_handle;
    launch_handle.blockDimX = blockDim.x;
    launch_handle.blockDimY = blockDim.y;
    launch_handle.blockDimZ = blockDim.z;
    launch_handle.gridDimX = gridDim.x;
    launch_handle.gridDimY = gridDim.y;
    launch_handle.gridDimZ = gridDim.z;
    launch_handle.hStream= stream;
    launch_handle.sharedMemBytes = smem_size;
    if (num_multicast > 1) {
        launch_handle.numAttrs = 1;
        CUlaunchAttribute attr[1];
        attr[0].id = CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION;
        auto clusterValue = CUlaunchAttributeValue();
        clusterValue.clusterDim = {num_multicast, 1, 1};
        attr[0].value = clusterValue;
        launch_handle.attrs = attr;
    }   
    return launch_handle;
}