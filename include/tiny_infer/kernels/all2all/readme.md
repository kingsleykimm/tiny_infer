The all2all kernels written here are based of the ones in the pplx garden, and follow the same structure of ensuring as much asynchronization between dispatch send and recv, and combine send and recv in the MoE.

We can overlap computation and communication, by initating the dispatch send kernel and then performing other local kernel computations, like the shared expert computation or attention. The buffer size and max tokens received per rank is fixed, so we can set up a mapping between sender ranks to allow a unique address on the destination rank.

Some notes to do in the source code:

- need to make num_routed tokens visible across all devices, similar to the worker.rs
- make sure that the send buffer initialization follows the logic in a2a_context.rs

Plan for 9/4/26:
- Understand what the functions of dp group and dp size
    - It is for the data parallelism, to reduce NVlink bandwidth when we copy, since same dp_ranks only need to exchange information between each other
    - Ranks in the same dp group don't need to exchange routing information
- Write skeleton of context + worker, needed for rest of kernels
- Start writing the dispatch_Recv kernel
- edit the dispatch-send kernel so that nvlink overflow tokens are written to the send buffer instead
    - < max_private_tokens will make it in through the kernel