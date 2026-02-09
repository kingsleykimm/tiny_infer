/*
Implementation file and entry point of All2ALl setup - the methods exposed here will be 
added into kernels_api.h
*/
#pragma once

/*
things to set up here - lazy init the context once on load,
and also set up the nvlink barriers and sync pointers

expose two methods, dispatch and combine - these will be put in kernels_api.h
*/

// device specific rank handles that contain routing info pointers
struct All2AllRankHandle {
    uint32_t * num_routed_ptr;
    uint32_t * recv_buffer_ptr;
};