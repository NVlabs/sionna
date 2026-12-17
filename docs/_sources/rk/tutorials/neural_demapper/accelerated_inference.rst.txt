.. _accelerated_inference:

Part 2: GPU-Accelerated inference
=================================

.. figure:: figs/tutorial_nn_demapper_overview.png
   :align: center
   :width: 600px
   :alt: Neural Demapper Overview

We now discuss how to integrate the TensorRT (TRT) engine for inference into the OAI stack. To keep the inference latency as low as possible [Gadiyar2023]_, [Kundu2023]_, we use CUDA graphs [Gray2019]_ to launch the TensorRT inference engine.

You will learn about:

* How to accelerate the neural demapper using TensorRT
* How to pre- and post-process input and output data using CUDA
* How to use CUDA graphs for latency reductions

For details on efficient memory management when offloading compute-intensive functions to the GPU, we refer to the :ref:`accelerated_ldpc` tutorial.


Demapper Implementation Overview
--------------------------------

The neural demapper is implemented in PyTorch and exported to TensorRT, the source code of the inference logic can be found in `plugins/neural_demapper/src/runtime/trt_demapper.cpp <https://github.com/NVlabs/sionna-rk/blob/main/plugins/neural_demapper/src/runtime/trt_demapper.cpp>`_. The implementation will be explained in the following sections.

The TensorRT demapper receives noisy input symbols from the OpenAirInterface stack via the function ``trt_demapper_decode()``, which chunks a given array of symbols into batches of maximum size ``MAX_BLOCK_LEN`` and then calls ``trt_demapper_decode_block()`` to carry out the actual inference on each batch. To leverage data-parallel execution on the GPU, inference is performed for batches of symbols and multiple threads in parallel. The output of the neural demapper is passed back in the form of ``num_bits_per_symbol`` LLRs per input symbol.

To run the TensorRT inference engine on the given ``int16_t``-quantized data, we dequantize input symbols to half-precision floating-point format on the GPU using a data-parallel CUDA kernel (see ``norm_int16_symbols_to_float16()``), and re-quantize output LLRs using another CUDA kernel (see ``float16_llrs_to_int16()``).

.. note::

   The full implementation can be found in `plugins/neural_demapper/src/runtime/data_processing.cu <https://github.com/NVlabs/sionna-rk/blob/main/plugins/neural_demapper/src/runtime/data_processing.cu>`_ and `plugins/neural_demapper/src/runtime/trt_demapper.cpp <https://github.com/NVlabs/sionna-rk/blob/main/plugins/neural_demapper/src/runtime/trt_demapper.cpp>`_.

Setting up the TensorRT Inference Engine
----------------------------------------

To be compatible with the multi-threaded OpenAirInterface implementation, we load the neural demapper network into a TensorRT ``ICudaEngine`` once and share the inference engine between multiple ``IExecutionContext`` objects which are created per worker thread. The engine and the runtime are global, and the state per thread is stored as follows:

.. literalinclude:: trt_demapper.cpp
   :language: cpp
   :linenos:
   :start-after: START marker-trt-context
   :end-before: END marker-trt-context

The following global initialization routine loads the engine when the plugin is initialized:

.. literalinclude:: trt_demapper.cpp
   :language: cpp
   :linenos:
   :start-after: START marker-trt-init
   :end-before: END marker-trt-init

Each thread creates its own context on its first call of the demapper:

.. literalinclude:: trt_demapper.cpp
   :language: cpp
   :linenos:
   :start-after: START marker-init-context
   :end-before: END marker-init-context


Running Batched Inference
-------------------------

If decoder symbols are already available in half-precision floating-point format, running the TensorRT inference engine is as simple as performing one call to enqueue the corresponding inference commands on the asynchronous CUDA command stream of the calling thread's context:

.. literalinclude:: trt_demapper.cpp
   :language: cpp
   :linenos:
   :start-after: START marker-trt-run
   :end-before: END marker-trt-run


Converting Data Types between Host and Device
---------------------------------------------

In the OAI 5G stack, received symbols come in from the host side in quantized ``int16_t`` format, together with a channel magnitude estimate.
In order to convert inputs to half-precision floating-point format, we first copy the symbols to a pinned memory buffer ``mapped_symbols`` that resides in unified addressable memory, and then run a CUDA kernel for dequantization and normalization on the GPU.
After inference, the conversion back to quantized LLRs follows the same pattern, first a CUDA kernel quantizes the half-precision floating-point inference outputs, then the quantized data written by the GPU is read by the CPU using the unified addressable memory buffer ``mapped_outputs``. Note that the CUDA command stream runs asynchronously, therefore it needs to be synchronized with the calling thread before accessing the output data.

These three steps are the core of the function ``trt_demapper_decode_block()``:

.. literalinclude:: trt_demapper.cpp
   :language: cpp
   :linenos:
   :start-at: size_t num_in_components;
   :end-at: mapped_outputs, num_bits_per_symbol);

The CUDA kernel for normalization runs in a straight-forward 1D CUDA grid, reading the tuples of ``int16_t``-quantized components that make up each complex value in a coalesced (consecutive) way, as one ``int32_t`` value each. Then, the symbol values are normalized with respect to the magnitude values and again written in a coalesced way, fusing each complex symbol into one ``__half2`` value:

.. literalinclude:: data_processing.cu
   :language: cpp
   :linenos:
   :start-after: START marker-normalize-symbols
   :end-before: END marker-normalize-symbols

.. literalinclude:: data_processing.cu
   :language: cpp
   :linenos:
   :start-at: inline __host__ __device__ uint32_t blocks_for
   :end-at: }

The CUDA kernel for re-quantization of output LLRs works analogously, converting half-precision floating-point LLR tuples to quantized ``int16_t`` values by fixed-point scaling and rounding:

.. literalinclude:: data_processing.cu
   :language: cpp
   :linenos:
   :start-after: START marker-quantize-llrs
   :end-before: END marker-quantize-llrs


Demapper Integration in OAI
---------------------------

.. note::

   Ensure that you have built the TRT engine in the first part of the tutorial.


The base configuration mounts the repository's ``plugins`` directory at
``/opt/oai-gnb/plugins``, so no additional volume override is required. The
runtime reads:

* ``/opt/oai-gnb/plugins/neural_demapper/config/demapper_trt.config``
* ``/opt/oai-gnb/plugins/neural_demapper/models/neural_demapper.2xfloat16.plan``

Pre-trained models are available in `plugins/neural_demapper/models <https://github.com/NVlabs/sionna-rk/blob/main/plugins/neural_demapper/models>`_.

The TRT config file format has the following schema:

.. code-block::

   <trt_engine_file:string> # file name of the TensorRT engine
   <trt_normalized_inputs:int> # 1: two inputs per symbol, 0: four inputs per symbol

With the flag set to 1, the runtime divides the symbols by the channel magnitude and feeds the two resulting values per symbol to the network. With 0, it passes the symbols and the channel magnitudes as four values per symbol. For example, the following config file uses the TensorRT engine ``plugins/neural_demapper/models/neural_demapper.2xfloat16.plan`` with two inputs:

.. code-block::

   plugins/neural_demapper/models/neural_demapper.2xfloat16.plan
   1


Running the Demapper
--------------------

The neural demapper is implemented as a shared library (see :ref:`data_acquisition`) which can be loaded using the OAI shared library loader. The demapper can now be used as a drop-in replacement for the default 16-QAM implementation. The demapper can be loaded when running the gNB via the following ``GNB_EXTRA_OPTIONS`` in the ``config/<config_name>/.env`` file of the config folder.

.. code-block:: bash

   GNB_EXTRA_OPTIONS="--loader.demapper.shlibversion _trt --MACRLCs.[0].dl_max_mcs 10 --MACRLCs.[0].ul_max_mcs 10"

We limit the MCS indices to 10 in order to stay within the 16-QAM modulation order. The neural demapper only handles 16-QAM; for QPSK and higher modulation orders, the default OAI demapper computes the LLRs.

Congratulations! You have now successfully implemented demapping using a neural network.

You can track the GPU load via

.. code-block:: bash

   # on DGX Spark
   $ nvidia-smi

   # on Jetson
   $ jtop


Implementation Aspects
----------------------

In the following section, we focus on various technical aspects of the CUDA implementation and the performance implications of different memory transfer patterns and command scheduling optimization.


Memory Management
^^^^^^^^^^^^^^^^^

Similar to the :ref:`accelerated_ldpc` tutorial, we use the shared system memory architecture to avoid the bottleneck of costly memory transfers on traditional split-memory platforms.

As previously covered in the :ref:`accelerated_ldpc` tutorial, optimizing memory operations is essential for real-time performance. For the neural demapper implementation, we use the same efficient approach of page-locked memory (via ``cudaHostAlloc()``) to enable direct GPU-CPU memory sharing. This allows for simple ``memcpy()`` operations instead of complex memory management calls. The input buffers are only written by the CPU and are therefore allocated write-combined, i.e., without host caching; the output buffer is host-cached, as it is read by the CPU. This approach is particularly well-suited for the small buffer sizes used in neural demapping, avoiding the overhead of traditional GPU memory management methods like ``cudaMemcpyAsync()`` or ``cudaMallocManaged()``.

For comparison, the function ``trt_demapper_decode_block()`` contains both variants, where the latency-optimized code path is the one with ``USE_UNIFIED_MEMORY`` defined. The inputs are copied as follows:

.. literalinclude:: trt_demapper.cpp
   :language: cpp
   :linenos:
   :start-after: START marker-copy-inputs
   :end-before: END marker-copy-inputs

After inference, the outputs are copied back. Note that the asynchronous command stream needs to be synchronized before the host accesses the outputs:

.. literalinclude:: trt_demapper.cpp
   :language: cpp
   :linenos:
   :start-after: START marker-copy-outputs
   :end-before: END marker-copy-outputs


CUDA Graph Optimization
^^^^^^^^^^^^^^^^^^^^^^^

CUDA command graph APIs [Gray2019]_ were introduced to frontload the overhead of scheduling repetitive sequences of compute kernels on the GPU, allowing pre-recorded, pre-optimized command sequences, such as in our case neural network inference, to be scheduled by a single API call. Thus, latency can be reduced further, focussing runtime spending on the actual computations rather than on dynamic command scheduling. We pre-record CUDA graphs including demapper inference, data pre-processing, and post-processing, for two different batch sizes, one for common small batches and one for the maximum expected parallel batch size.

Command graphs are pre-recorded per thread due to the individual intermediate storage buffers used. We run the recording at the end of thread context initialization as introduced above, for each batch size running one *size-0* inference to trigger any kind of lazy runtime allocations, and another inference on dummy inputs for the actual recording:

.. literalinclude:: trt_demapper.cpp
   :language: cpp
   :linenos:
   :start-after: START marker-record-graph
   :end-before: END marker-record-graph

In the function ``trt_demapper_decode_block()``, the commands are recorded once and replayed afterwards when ``USE_GRAPHS`` is defined:

.. literalinclude:: trt_demapper.cpp
   :language: cpp
   :linenos:
   :start-after: START marker-graph-capture
   :end-before: END marker-graph-capture


.. note::

    Note that CUDA graphs are currently only enabled on DGX Spark.

Unit tests
----------

We have implemented unit tests using ``pytest`` to allow testing individual parts of the implementation outside of the full 5G stack.
The unit tests can be found in `plugins/neural_demapper/tests/ <https://github.com/NVlabs/sionna-rk/blob/main/plugins/neural_demapper/tests/>`_.
The unit tests use ``nanobind`` to call the TensorRT and CUDA modules from Python and to test against Python-based reference implementations. For more details on how to use nanobind, please refer to the `nanobind documentation <https://nanobind.readthedocs.io/en/latest/>`_.


Outlook
-------

This was a first tutorial on accelerating neural network inference using TensorRT and CUDA graphs. The neural demapper itself is a simple network and the focus was on the integration rather than the actual error rate performance.

You are now able to deploy your own neural networks using this tutorial as a blueprint. 

An interesting starting point could be the :ref:`neural_receiver` tutorial, which provides a 5G compliant implementation of a neural receiver and already provides a TensorRT export of the trained network.
