.. _accelerated_ldpc_part2:

Part 2: CUDA Implementation
===========================

.. _fig_acceleration:
.. figure:: figs/inline_vs_lookaside.png
   :align: center
   :width: 500px
   :alt: Inline vs Lookaside Acceleration

   Inline and lookaside in the gNB DU processing pipeline. The figure is from [Kundu2023B]_. Note that the DGX Spark and Jetson AGX Thor platform use a unified memory architecture, which can be seen as a hybrid of the inline and lookaside memory management.

The second part of this tutorial focuses on the implementation of the LDPC decoder using CUDA and explains the common pitfalls when offloading compute-intensive functions to the GPU. We also show how the GPU-offloaded LDPC decoder is integrated into the OAI stack.

Function offloading to dedicated accelerators requires careful consideration of the data flow with respect to the underlying memory architecture. This is especially critical for wireless communications applications, where strict latency requirements in the receiver processing pipeline necessitate efficient memory management when utilizing dedicated signal processing accelerators.

As shown in :numref:`fig_acceleration`, one needs to distinguish between *inline* acceleration, where the entire processing pipeline runs on the hardware accelerator, and *lookaside* acceleration, where data moves between the CPU and the accelerator for individual functions. Strictly speaking, our decoder is a lookaside accelerator: the LLRs are copied in and the decoded bits are copied back for every code block. On DGX Spark and Jetson, CPU and GPU share the same physical memory, which makes these transfers cheap, but still requires a careful implementation to avoid performance degradation.

For further details on CUDA, we refer to the `NVIDIA CUDA Programming Guide <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html>`_ [CUDA2024]_ and for the Jetson platform to the `CUDA for Tegra Memory Model <https://docs.nvidia.com/cuda/cuda-for-tegra-appnote/index.html>`_ [Tegra2024]_.

Overview
--------

.. _fig_ldpc_kernel:
.. figure:: figs/tutorial_ldpc_kernel.png
   :align: center
   :width: 500px
   :alt: LDPC Acceleration Overview

   Overview of the fixed-point normalized min-sum LDPC decoder.

The CUDA implementation can be found in `plugins/ldpc_srk_cuda/src/runtime/ldpc_decoder.cu <https://github.com/NVlabs/sionna-rk/blob/main/plugins/ldpc_srk_cuda/src/runtime/ldpc_decoder.cu>`_. 
It implements fixed-point normalized min-sum, an approximation of belief propagation, using a flooding schedule: each iteration updates all check nodes (CNs) and then all variable nodes (VNs). 
The CN kernel forms extrinsic inputs by subtracting the previous CN-to-VN message from each VN's accumulated message. 
For further speedup, all code blocks of a transport block are decoded together as one batch. The decoder stops early for code blocks that are already decoded, and it only processes the part of the graph that is relevant for the given code rate.

The *pack_bits_kernel(.)* kernel maps the soft-values to hard-decided bits and packs them into a more compact byte-representation which is required for the OAI processing pipeline.


CUDA Integration in OAI
-----------------------

The LDPC decoder is implemented as a `shared library <https://github.com/OPENAIRINTERFACE/openairinterface5g/blob/develop/openair1/PHY/CODING/DOC/LDPCImplementation.md>`_ that can be loaded using the `OAI shared library loader <https://gitlab.eurecom.fr/oai/openairinterface5g/blob/develop/common/utils/DOC/loader.md>`_.
OAI calls the library once per slot with all transport blocks and their code blocks (``nrLDPC_coding_decoder``). The thread pool of the gNB first prepares the LLRs of every code block on the CPU (deinterleaving and rate recovery). The wrapper in ``plugins/ldpc_srk_cuda/src/nr_ldpc_cuda.c`` then decodes all code blocks of a transport block with one call to the GPU decoder.

The implementation is in ``plugins/ldpc_srk_cuda/src/runtime/ldpc_decoder.cu``. After modifying it, rebuild the Docker images:

.. code-block:: bash

   ./scripts/build-oai-images.sh ./ext/openairinterface5g


Running the Decoder
-------------------

The CUDA-based decoder can be used as a drop-in replacement for the existing decoder implementations. It can be loaded when running the gNB via the following ``GNB_EXTRA_OPTIONS`` in the ``.env`` file of the config folder.

.. code-block:: bash

   GNB_EXTRA_OPTIONS="--loader.ldpc.shlibversion _srk_cuda"

The PHY-layer thread pool is pinned to dedicated CPU cores via ``GNB_THREAD_POOL`` in the same ``.env`` file.

You can now start the gNB with the CUDA-based decoder by running

.. code-block:: bash

   scripts/start_system.sh rfsim # replace with b200 or other config folder

The GPU load can be monitored via

.. code-block:: bash

   nvidia-smi  # or jtop on Jetson devices

Check the gNB logs for the CUDA decoder:

.. code-block:: bash

   docker logs oai-gnb

You should see the CUDA decoder being used. The line is printed about once per 128 frames while uplink traffic, e.g., iperf3 from the UE, is running. It shows the average time per slot, the same time divided by the number of code blocks, and the part that the CPU needs to prepare the LLRs:

.. code-block:: bash

   > ...
   > [NR_PHY] I SRK CUDA LDPC decoder:     71.86 us / seg (max    187.68 us)
   > ...

Congratulations! You have now successfully accelerated the LDPC decoder using CUDA.

Implementation Aspects
----------------------

The following sections focus on various technical aspects of the CUDA implementation and the performance implications of different memory transfer patterns.

For debugging and profiling, please refer to the tutorial on :ref:`debugging`.

Memory Management
^^^^^^^^^^^^^^^^^

In order to offload compute-intensive processing to the GPU, data needs to be shared between the host (CPU) and the device (GPU). We can leverage the shared system memory architecture of DGX Spark and Jetson platforms to avoid the bottleneck of costly memory transfers on traditional split-memory platforms.

In fact, we can avoid the overhead of complex API calls and memory transitions by allocating page-locked memory on the host using ``cudaHostAlloc``. To make input LLRs visible to the GPU, we then use a simple ``memcpy()`` operation to copy inputs from the 5G stack over into such a page-locked buffer, where unified memory addressing allows direct reads and writes both on the host and the device. On DGX Spark, the buffers are allocated with ``cudaMallocManaged`` instead; the build selects this automatically. For output bits, we first synchronize the parallel CUDA command stream and then simply use ``memcpy()`` to copy packed bits from the shared page-locked buffer into the 5G stack output buffer.

This simplicity is enabled by the unified memory architecture. On DGX Spark (Grace Blackwell), hardware cache coherency via NVLink-C2C ensures efficient data sharing. On Jetson platforms, the cache semantics [Tegra2024]_ require host caches to be active while device memory caching is disabled on page-locked buffers. For optimal performance on both platforms, we ensure maximally coalesced read-once and write-once memory access patterns (addressing consecutive memory in consecutive threads).

Traditional memory transfer patterns designed for split-memory architectures can also be used on DGX Spark, but can lead to higher overheads depending on the exact architecture and generation. Explicit memory transfer calls such as ``cudaMemcpyAsync(inputs..., cudaMemcpyHostToDevice, stream)`` and ``cudaMemcpyAsync(outputs..., cudaMemcpyDeviceToHost, stream)`` incur additional API overheads and may depend on availability of additional copy engines; explicit transitions of managed memory with ``cudaStreamAttachMemAsync()`` may also require excessive API overhead for small buffer sizes. Therefore, we instead use the plain ``memcpy()`` pattern described above to optimize for shared system memory and low latency, particularly since input and output buffers are typically small in the real-time 5G stack.

For comparison, we show both variants side-by-side in the following code, where the latency-optimized code path is the one with ``USE_UNIFIED_MEMORY`` defined.
We copy the input LLRs from the host to the device memory in the *ldpc_decoder.cu* file:

.. literalinclude:: ldpc_decoder.cu
   :language: cpp
   :linenos:
   :start-after: START marker-copy-input
   :end-before: END marker-copy-input


After decoding, the output bits are packed on the device. With unified memory, we synchronize the CUDA stream right after packing, so that the host can read the bits while an optional syndrome check still runs on the device:

.. literalinclude:: ldpc_decoder.cu
   :language: cpp
   :linenos:
   :start-after: START marker-pack-output
   :end-before: END marker-pack-output

The packed bits are then copied into the output buffer of the 5G stack:

.. literalinclude:: ldpc_decoder.cu
   :language: cpp
   :linenos:
   :start-after: START marker-copy-output
   :end-before: END marker-copy-output

Kernel Optimization
^^^^^^^^^^^^^^^^^^^

The core idea of CUDA programming is to parallelize the execution of the kernel on the GPU. The kernel is executed by a grid of blocks, each containing a number of independent threads. This level of parallelism allows for significant speedups compared to the serial execution on the CPU.

For a detailed introduction to CUDA programming, we refer to the `CUDA Programming Guide <https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html>`_.
Conceptually, a CUDA kernel is defined as follows

.. code-block:: C

   // Kernel definition: __global__ indicates that the function is a CUDA kernel
   __global__ void my_kernel(float *data, int N) {
      // Each thread processes one element of the array

      // We calculate the global thread index from the block and thread indices
      // idx is unique for each thread
      int idx = threadIdx.x + blockIdx.x * blockDim.x;
      if (idx < N) {
         // process the idx-th element of the array
         data[idx] = ...;
      }
   }

This kernel can now be launched by specifying its grid and block dimensions via

.. code-block:: C

   // Launch the kernel
   // <<<1, 32>>> specifies the grid and block sizes
   my_kernel<<<1, 32>>>(d_data, N);

For the case of LDPC decoding, the decoder can be parallelized over the number of check node (CN) and variable node (VN) updates, respectively: every thread updates one node.
An overview of the CUDA implementation is given in :numref:`fig_ldpc_kernel`. The CN update kernel is given as

.. literalinclude:: ldpc_decoder.cu
   :language: cpp
   :linenos:
   :start-after: START marker-cnp-kernel
   :end-before: END marker-cnp-kernel

Following the same principles, the VN update kernel is given as

.. literalinclude:: ldpc_decoder.cu
   :language: cpp
   :linenos:
   :start-after: START marker-vnp-kernel
   :end-before: END marker-vnp-kernel

The decoder uses mostly *signed char* variables, which keeps the memory footprint low. The data types and their value ranges can be configured via the following macros

.. literalinclude:: ldpc_decoder.cu
   :language: cpp
   :linenos:
   :start-after: START marker-dtypes
   :end-before: END marker-dtypes

Note that the choice of the clipping values is critical for the performance of the decoder. Both the VN accumulator and the extrinsic messages are clipped:

.. literalinclude:: ldpc_decoder.cu
   :language: cpp
   :linenos:
   :start-at: add the channel LLRs
   :end-at: llr_accumulator_t(msg_sum);

.. literalinclude:: ldpc_decoder.cu
   :language: cpp
   :linenos:
   :start-at: clip msg magnitudes to MAX_LLR_MSG_VALUE
   :end-at: min_2 = min(max(min_2

For a given lifting factor ``Z`` and a number of rows ``num_rows`` and columns ``num_cols`` given from the BG selection, the kernels are launched with one thread per node. The second grid dimension is the number of codewords in the batch:

.. literalinclude:: ldpc_decoder.cu
   :language: cpp
   :linenos:
   :start-after: START marker-batch-launch
   :end-before: END marker-batch-launch

.. literalinclude:: ldpc_decoder.cu
   :language: cpp
   :linenos:
   :start-after: START marker-grid-blocks-util
   :end-before: END marker-grid-blocks-util

Grid and block dimensions are architecture dependent and should be tuned for the specific GPU.

After decoding, the output is hard-decided and packed into a byte-array.

.. literalinclude:: ldpc_decoder.cu
   :language: cpp
   :linenos:
   :start-after: START marker-pack-bits
   :end-before: END marker-pack-bits

.. note::

   A successful decode returns the zero-based index of the last configured iteration (``num_iter - 1``). A failed syndrome check returns ``num_iter + 1``; the OAI wrapper maps this to its decoder-failure convention.

Finally, the buffers and the CUDA stream of the decoder are kept in a context per calling thread.
This way, several threads can use the decoder in parallel without interference.

.. literalinclude:: ldpc_decoder.cu
   :language: cpp
   :linenos:
   :start-after: START marker-thread-context
   :end-before: END marker-thread-context


.. _ldpc_latency:

Reducing the Latency
--------------------

A single decoder call is a chain of kernel launches: two per iteration and one to pack the bits. 
Each launch has a fixed cost of a few microseconds, no matter how little it computes. For a single codeword, this fixed cost dominates. 
The following optimization steps make better use of each launch, or avoid work altogether.

Batch Decoding
^^^^^^^^^^^^^^

All code blocks of a transport block use the same base graph and lifting factor. They can therefore share the kernel launches. Every codeword of a batch owns a fixed-size slot in each buffer:

.. literalinclude:: ldpc_decoder.cu
   :language: cpp
   :linenos:
   :start-after: START marker-batch-slots
   :end-before: END marker-batch-slots

The kernels are the same as for a single codeword. They only move their buffer pointers to the slot of the codeword that ``blockIdx.y`` selects, which are the first lines of the kernels shown above.

Early Termination
^^^^^^^^^^^^^^^^^

A codeword is decoded as soon as all its check nodes are satisfied. The CN kernel reads all values that are needed for this test anyway, so every block reports as a by-product whether one of its check nodes is not satisfied:

.. literalinclude:: ldpc_decoder.cu
   :language: cpp
   :linenos:
   :start-at: early stop: one report per block.
   :end-at: unsat_next[blockIdx.x] = first_iter ? 1 : block_unsat;

All later kernel launches return immediately for a codeword without such a report:

.. literalinclude:: ldpc_decoder.cu
   :language: cpp
   :linenos:
   :start-at: early stop: nothing to do if all check nodes of this codeword were satisfied before
   :end-at: uint32_t parity = 0;

The decision is taken on the GPU, so the host does not need to wait for intermediate results, and every codeword of a batch stops on its own. The flags of two consecutive iterations are kept apart, as the blocks of a kernel launch run concurrently:

.. literalinclude:: ldpc_decoder.cu
   :language: cpp
   :linenos:
   :start-after: START marker-early-stop-flags
   :end-before: END marker-early-stop-flags

Decoding at High Code Rates
^^^^^^^^^^^^^^^^^^^^^^^^^^^

At a high code rate, most parity bits of the 5G NR LDPC code are not transmitted, and their LLRs are zero. A row of the base graph whose own parity bits were not transmitted only sends zero messages. The decoder drops these rows and their columns before it launches the kernels:

.. literalinclude:: ldpc_decoder.cu
   :language: cpp
   :linenos:
   :start-after: START marker-used-rows
   :end-before: END marker-used-rows

At MCS 28 and 106 PRBs, for example, only 4 of the 46 rows of base graph 1 remain.

Results
^^^^^^^

The following table shows the time for one decoder call with 10 codewords of 8448 bits (lifting factor 384) and at most 8 iterations on a DGX Spark. *Clean* is a channel with little noise, *near threshold* a channel at which a part of the codewords cannot be decoded anymore.

.. list-table::
   :header-rows: 1
   :widths: 14 22 21 21 22

   * - Code rate
     - Channel
     - Full graph, 8 iterations
     - Reduced graph
     - Reduced graph and early termination
   * - 0.92
     - clean
     - 279 µs
     - 145 µs
     - 96 µs
   * - 0.92
     - near threshold
     - 278 µs
     - 145 µs
     - 110 µs
   * - 2/3
     - clean
     - 279 µs
     - 183 µs
     - 102 µs
   * - 2/3
     - near threshold
     - 278 µs
     - 183 µs
     - 196 µs
   * - 1/3
     - clean
     - 279 µs
     - 279 µs
     - 139 µs
   * - 1/3
     - near threshold
     - 279 µs
     - 279 µs
     - 291 µs

For comparison, a single codeword takes about 110 µs with the full graph and 8 iterations. Decoding the 10 codewords one after the other would thus take more than one millisecond.

Testing
-------

Unit tests use `nanobind <https://nanobind.readthedocs.io/>`_ to test the CUDA decoder against Sionna. They decode error-free codewords for both base graphs (BG1 and BG2) with several lifting factors, check the block error rate on a noisy channel, and reinitialize the decoder at runtime. Further tests verify that a batch gives the same bits as one call per codeword, and that neither early termination nor the reduced graph changes the decoded bits.

The NumPy teaching decoder in ``numpy_decoder.py`` intentionally keeps wider intermediate values and uses unnormalized min-sum (normalization factor 1.0) for comparison with Sionna. The CUDA implementation uses signed 8-bit messages, explicit clipping, and a normalization factor of 0.75. Their algorithmic steps match, but intermediate values need not be numerically identical.

.. code-block:: bash

   cd plugins/ldpc_srk_cuda
   pytest tests/unit/

The integration test runs the full 5G stack with the CUDA decoder and verifies end-to-end operation via iperf3 traffic.

.. code-block:: bash

   cd plugins/ldpc_srk_cuda/tests/integration
   ./run_integration.sh

See ``plugins/ldpc_srk_cuda/tests/`` for the full test suite.

The checked-in CUDA base-graph tables contain both base graphs and all eight lifting-set indices (16 layouts). They are generated in row-major runtime order from Sionna's 3GPP base graphs:

.. code-block:: bash

   cd plugins/ldpc_srk_cuda
   python src/python/numpy_decoder.py src/runtime/ldpc_tables_bg1.h 1
   python src/python/numpy_decoder.py src/runtime/ldpc_tables_bg2.h 2


Outlook - Weighted Belief Propagation
-------------------------------------

An extension of *classical* belief propagation is the *weighted* belief propagation [Nachmani2016]_ using gradient descent to optimize trainable parameters during message passing. An example implementation can be found in the Sionna tutorial on `Weighted Belief Propagation <https://nvlabs.github.io/sionna/phy/tutorials/notebooks/Weighted_BP_Algorithm.html>`_.


The current normalized min-sum CN update scales each outgoing message magnitude by 3/4. This is a normalization factor, not temporal damping, because it does not combine messages from different iterations [Pretti2005]_.

.. literalinclude:: ldpc_decoder.cu
   :language: cpp
   :linenos:
   :start-after: START marker-normalization-factor
   :end-before: END marker-normalization-factor

.. literalinclude:: ldpc_decoder.cu
   :language: cpp
   :linenos:
   :start-at: normalized min-sum: scale outgoing
   :end-at: min_2 = APPLY_NORMALIZATION_INT(min_2);

One could implement a weighted CN update by replacing the fixed normalization factor with a trainable parameter from the weighted BP tutorial.

We hope you enjoyed this tutorial. You are now well equipped to accelerate other compute intensive parts of the 5G stack as well by following the same principles.
