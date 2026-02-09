/*
File to set up NVLink handles
*/
#pragma once
#include <tiny_infer/utils/error.hpp>
#include <cuda_runtime_api.h>
static void setup_p2p(int world_size) {
    int device;
    cudaGetDevice(&device);    
    for (int peer_device = 0; peer_device < world_size; peer_device++) {
        if (peer_device == device) {
            continue;
        }
        int can_access_peer;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, device, peer_device));
        if (can_access_peer) {
            CUDA_CHECK(cudaDeviceEnablePeerAccess(peer_device, 0));
        }
        else {
            HOST_ASSERT(false, "GPUs don't have peer access setup!");
        }
    }
}