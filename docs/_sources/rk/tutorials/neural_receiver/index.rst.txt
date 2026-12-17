.. _neural_receiver:

5G NR PUSCH Neural Receiver
===========================

.. figure:: figs/tutorial_nrx_overview.png
   :align: center
   :width: 600px
   :alt: Neural Receiver Overview

   Schematic overview of the Neural Receiver replacing the conventional receiver chain.

This tutorial demonstrates the integration of a neural receiver [Wiesmayr2025]_ for the 5G NR Physical Uplink Shared Channel (PUSCH) into the Sionna Research Kit (see also [Cammerer2023]_ for related work on neural receivers for multi-user MIMO). The core idea is to replace the conventional physical layer receiver signal processing (channel estimation, equalization, and demapping) with a single neural network. Unlike *classical* receivers, this architecture operates on an entire 5G NR slot, jointly processing the full OFDM time-frequency resource grid to reconstruct the transmitted bits. For a comprehensive background on neural receivers, please refer to the `Sionna Neural Receiver Tutorial <https://nvlabs.github.io/sionna/phy/tutorials/notebooks/Neural_Receiver.html>`_.

The architecture is designed to be robust and universal, capable of handling a wide range of channel conditions without overfitting to specific realizations. A key focus is real-time inference capability, targeting sub-1 ms inference latency (see [Wiesmayr2025]_ for details).

The source code of the neural receiver is `available online <https://github.com/NVlabs/neural_rx>`_ and included as the ``ext/neural_rx`` submodule. It is implemented in PyTorch. You can find more details on the NRX model architecture and training process in the `Jumpstart Notebook <https://github.com/NVlabs/neural_rx/blob/main/notebooks/jumpstart_tutorial.ipynb>`_.

Implementation Details
----------------------

The integration into the OAI stack follows similar concepts as the :ref:`neural_demapper` tutorial. Please refer to that tutorial for an introduction to TensorRT integration and memory management. The main difference here is that we replace more substantial parts of the PUSCH pipeline, which adds complexity to the implementation.

The neural receiver is integrated into the OpenAirInterface (OAI) stack via the `OAI Shared Library Loader <https://github.com/OPENAIRINTERFACE/openairinterface5g/blob/develop/common/utils/DOC/loader.md>`_. The core logic resides in `plugins/neural_receiver/src/runtime/trt_receiver.cpp <https://github.com/NVlabs/sionna-rk/blob/main/plugins/neural_receiver/src/runtime/trt_receiver.cpp>`_.

We use TensorRT as the real-time inference engine. The TensorRT engine is built from the ONNX model ``ext/neural_rx/onnx_models/nrx_oai.onnx`` by ``plugins/neural_receiver/scripts/build-trt-plans.sh``. The `Real-Time Receiver Notebook <https://github.com/NVlabs/neural_rx/blob/main/notebooks/real_time_nrx.ipynb>`_ explains the export and TensorRT deployment in more detail.

The following list summarizes the key implementation aspects:

*   **Slot-Based Processing**: Unlike the default OAI PUSCH processing which operates per OFDM symbol, the neural receiver overrides this behavior to process an entire slot at once. This mechanism is implemented in ``openair1/PHY/NR_TRANSPORT/nr_ulsch_demodulation.c`` of the OAI gNB (see `patches/openairinterface5g.patch <https://github.com/NVlabs/sionna-rk/blob/main/patches/openairinterface5g.patch>`_).
*   **Fixed Input Dimensions**: To avoid the latency penalties associated with dynamic shape reallocation in TensorRT, the neural receiver operates on blocks of 24 Physical Resource Blocks (PRBs). Allocations smaller than 24 PRBs are padded to one block. For more than 24 PRBs, the allocation is split into blocks of 24 PRBs, which are processed as one batched inference; the last block is aligned to the end of the allocation and may overlap its predecessor. The TensorRT plan has static optimization profiles for the block counts of the provided 24, 51 and 106 PRB configurations and a dynamic profile for all other widths.
*   **Unified Memory**: Data is exchanged between the CPU (OAI stack) and the GPU (Neural Receiver) via pinned memory that both can access. This avoids explicit host-to-device transfers, which is important for low-latency inference.
*   **CUDA Acceleration**: Custom CUDA kernels handle data pre-processing and post-processing to further minimize latency (e.g., converting input symbols to float16 and output LLRs to int16).
*   **Single-User Processing**: Though the neural receiver is designed to support multi-user MIMO, we limit this tutorial to single-user processing with a single receive antenna.

The ONNX model uses the Aerial-compatible interface of the neural receiver repository: separate real and imaginary tensors for the received slot (``received_real``, ``received_imag``) and for the least-squares channel estimates at the DMRS positions (``ls_channel_real``, ``ls_channel_imag``), the active users, and the DMRS symbol and subcarrier indices. The output ``llrs`` follows the OAI convention :math:`\log(P(b=0)/P(b=1))`.

.. note::
   The pre-exported ONNX model is included in the ``ext/neural_rx`` submodule. TensorRT plan files are stored in ``plugins/neural_receiver/models/``.

   Re-export is only needed if you retrain the model or change the block size of 24 PRBs. It requires Python 3.11 or newer and runs in the Sionna Research Kit environment:

   .. code-block:: bash

      pip install -e ext/neural_rx
      neural-rx export --profile aerial --n-size-bwp 24 \
          --config ext/neural_rx/config/nrx_oai.cfg \
          --checkpoint ext/neural_rx/weights/pretrained/nrx_oai.safetensors \
          --output ext/neural_rx/onnx_models/nrx_oai.onnx


Running the Neural Receiver
---------------------------

To enable the neural receiver in the gNB, configure the shared library loader to use the ``_trt`` version of the receiver plugin by updating the ``GNB_EXTRA_OPTIONS`` in the corresponding ``.env`` file:

.. code-block:: bash

    GNB_EXTRA_OPTIONS="--loader.receiver.shlibversion _neural_rx --MACRLCs.[0].ul_max_mcs 10"

Our receiver implementation is limited to single-layer 16-QAM, so we cap the uplink MCS at 10 to exclude higher modulation orders. Slots with another modulation order, more than one layer, or without exactly three DMRS symbols, fall back to the OAI receiver. An extension to other modulations is possible but requires careful interfacing with the OAI stack.

When the gNB starts, it will now automatically load ``libreceiver_trt.so`` which runs the TensorRT engine.

.. note::
    The receiver processes 24 PRBs in one block, 51 PRBs in three blocks
    and 106 PRBs in five blocks. A single block has the lowest inference
    latency. At 106 PRBs, inference may not keep up with real time.

On Orin, keep the installer default of 24 PRBs. On other platforms, start
with 51 PRBs. Wait for the gNB to start.

.. code-block:: bash

    # Orin
    SRK_PRBS=24 ./scripts/start_system.sh rfsim
    # Other platforms: SRK_PRBS=51 ./scripts/start_system.sh rfsim

In the gNB log, you can now see the NRX statistics, e.g. the number of inferences per second, the number of PRBs processed per second, and the latency of the inference. Note that this requires traffic to be scheduled on the PUSCH, i.e., an uplink iperf3 session (see :ref:`run_tutorials`).

You are now ready to design, train, and deploy your own neural receiver!

References
----------

.. [Wiesmayr2025] R. Wiesmayr, S. Cammerer, F. Aït Aoudia, J. Hoydis, J. Zakrzewski, and A. Keller, `"Design of a Standard-Compliant Real-Time Neural Receiver for 5G NR" <https://arxiv.org/abs/2409.02912>`_
      in *Proc. IEEE International Conference on Machine Learning for Communication and Networking (ICMLCN)*, pp. 1-6, 2025.

.. [Cammerer2023] S. Cammerer et al., "A Neural Receiver for 5G NR Multi-user MIMO",
      IEEE GC Wkshps, 2023.

