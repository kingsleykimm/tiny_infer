#pragma once
#include <driver_types.h>
#include <tiny_infer/utils/error.hpp>
#include <tiny_infer/jit/utils/common.hpp>
#include <tiny_infer/utils/device.hpp>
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
        CUDA_CHECK(cuFuncSetAttribute(kernel, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_size));
    }
    LaunchConfigHandle launch_handle;
    std::memset(&launch_handle, 0, sizeof(launch_handle));
    launch_handle.blockDimX = blockDim.x;
    launch_handle.blockDimY = blockDim.y;
    launch_handle.blockDimZ = blockDim.z;
    launch_handle.gridDimX = gridDim.x;
    launch_handle.gridDimY = gridDim.y;
    launch_handle.gridDimZ = gridDim.z;
    launch_handle.hStream= (CUstream)stream;
    launch_handle.sharedMemBytes = smem_size;
    static CUlaunchAttribute attr;
    if (num_multicast > 1) {
        attr.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
        attr.value.clusterDim = {num_multicast, 1, 1};
        launch_handle.attrs = &attr;
        launch_handle.numAttrs = 1;
    }
    return launch_handle;
}