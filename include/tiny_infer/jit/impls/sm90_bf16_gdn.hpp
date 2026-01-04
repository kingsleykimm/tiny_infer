
/*

some quick notes - remember that threads must be at least warpgroup-sized for tma loads and stores

remember that the minimum tma payload size is 128 bytes - this should be accounted for when loading any of the QKV
1d vectors which are small and may not fit that requirement - this also plays in tandem with the shared memory size
*/