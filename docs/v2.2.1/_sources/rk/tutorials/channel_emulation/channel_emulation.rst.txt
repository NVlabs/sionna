.. _channel_emulation:

Real-time Channel Emulator
==========================

.. figure:: figs/gtc_demo_overview.png
   :align: center
   :width: 600px
   :alt: Channel Emulator Demo Overview

   Digital twinning via real-time channel emulation: a UE connected to the gNB with live UE statistics. This demo was presented at `GTC DC 2025 <https://developer.nvidia.com/blog/powering-ai-native-6g-research-with-the-nvidia-sionna-research-kit/>`_.

Testing AI/ML algorithms under realistic channel conditions is essential for evaluating site-specific performance.
The CUDA channel emulator applies channel impulse responses (CIRs) to IQ samples in real time, simulating signal propagation as if the user were located in a specific digital twin environment.
As shown in :numref:`fig:chemu_overview`, this works with both USRP hardware -- using the O-RAN split 8 option -- and rfsim mode, providing consistent conditions between fully simulated and real RF setups.

.. figure:: figs/chemu_overview.png
    :align: center
    :name: fig:chemu_overview
    :width: 600px
    :alt: Channel Emulator Technical Overview

    Overview of the CUDA channel emulator integrated into the OAI gNB stack.

The channel emulation plugin supports two modes:

- **File-based**: Load pre-computed CIRs from disk, e.g., pre-computed and exported from the `SionnaRT GUI <https://github.com/NVlabs/sionna-rt-gui>`_.
- **ZMQ-based**: Receive CIRs at runtime via ZeroMQ streaming from the SionnaRT GUI or custom applications. This mode is well suited for live demos and closed-loop control scenarios. For higher UE velocities, ray tracing update rates may become a bottleneck; in such cases the file-based mode is recommended.

The :ref:`ric_xapps` stats server can be used to visualize UE statistics (MCS, BLER) alongside the channel emulation. This is also integrated into the SionnaRT GUI.

.. note::

   The channel emulator works best with the `SionnaRT GUI <https://github.com/NVlabs/sionna-rt-gui>`_ to generate and export CIRs. It is installed with ``pip install -r requirements.txt`` and can be started via:

   .. code-block:: bash

      sionna-rt-gui --priority --config <config.yaml>

   When the GUI runs on the same machine as the gNB, we recommend NVIDIA MPS to limit the GPU share of the GUI (see :ref:`nvidia_mps`).


.. note::

   Only SISO channel emulation is currently supported. The channel is normalized and the noise power is scaled accordingly, acting as implicit perfect gain control. The noise level is capped to prevent UE disconnections. While this is a good approximation for many scenarios, it does not exactly match real-world behavior.

Running the GTC DC 2025 Demo
----------------------------

The channel emulation demo shown at `GTC DC 2025 <https://developer.nvidia.com/blog/powering-ai-native-6g-research-with-the-nvidia-sionna-research-kit/>`_ can be reproduced using the provided demo script. It starts the full 5G network in rfsim mode with the ZMQ-based channel emulator, connects the UE, launches iperf3 traffic, and optionally starts the SionnaRT GUI:

.. code-block:: bash

   ./scripts/start_system.sh rfsim --channel-emulation --gui-config spark_quectel.yaml

The script activates the :ref:`ric_xapps` stats server (``monitor_xapp``), which streams MAC-layer statistics (MCS, BLER, PRB usage) via ZMQ to the SionnaRT GUI for live visualization.

To observe meaningful UE statistics, iperf3 traffic must be running on the UE. The demo script starts a continuous downlink iperf3 session automatically. With real RF hardware and a commercial UE, start the traffic manually on the UE host:

.. code-block:: bash

   # In the UE
   # add routing if needed
   sudo ip route add 192.168.72.135 via 12.1.1.2 dev wwan0

   # start iperf3
   iperf3 -t 86400 -i 1 -B 12.1.1.2 -c 192.168.72.135 -R

Example configuration files such as ``spark_quectel.yaml`` are shipped with the SionnaRT GUI and are located in the ``<venv>/lib/python3.12/site-packages/sionna_rt_gui/data/configs/sionna_rt_gui/`` directory. You can copy one to your local directory and edit it as needed.

.. note::

   The SionnaRT GUI requires RT cores for real-time ray tracing and is designed for DGX Spark. On Jetson platforms, the GUI can run on a separate CUDA-enabled host machine; just forward ports 5555 (stats ZMQ) and 5556 (CIR ZMQ) to the Jetson via ssh port forwarding.

DGX Spark with a B210 and a physical UE
---------------------------------------

Follow the :ref:`OAI` setup to build the images from this checkout. The default
build uses OAI ``2026.w49`` and tags the gNB and FlexRIC images ``latest``.
The CUDA channel emulator is compiled into the gNB image, so rebuild after
updating its source. No separate emulator image is needed.

From a logged-in desktop session, run as the desktop user:

.. code-block:: bash

   # Preview the selected PRBs, CPU assignments and MPS settings
   ./scripts/start_system.sh b200 --channel-emulation --rf-lab --dry-run
   ./scripts/start_system.sh b200 --channel-emulation --rf-lab
   # Follow the GUI log
   journalctl --user -fu srk-raytracer
   # Stop the GUI, RF Lab, network and private MPS server
   ./scripts/stop_system.sh

Omit ``--rf-lab`` to run without the estimator service. Use ``--no-gui``
for a remote ray tracer.

For a custom build tag, set both ``GNB_TAG`` and ``FLEXRIC_TAG`` to that tag.
Set ``USRP_SERIAL`` if more than one B210 is attached. Start traffic on the physical UE.
The launcher uses the installed Sionna RT GUI and Polyscope packages in
the active virtual environment, or ``env``. No custom renderer build is required.

* ``spark_quectel.yaml`` is a preset shipped with the Sionna RT GUI. It selects
  the Barcelona scene, a 100 ms minimum path update delay and both DL and UL
  plots. It caps the display at 20 FPS and sets the plot limits to 106 PRBs
  and 65 Mbit/s. To use another preset, pass its name or the path of your
  own file with ``--gui-config``.
* ``config/b200/docker-compose.shared-mps.yaml`` sets ``SRK_MAC_REPORT_EVERY``
  to 100 for the monitoring xApp. This produces fresh statistics about every
  100 ms instead of 500 ms, without changing the ZMQ publish interval.

Set Spark CPU assignments in ``config/common/platforms/DGX Spark.sh``. Exported variables override
these defaults and are shown at startup. See :doc:`../../scripts/start-system`.
The launcher uses a private, same-user MPS server for the gNB and GUI, and verifies
both client PIDs. The GUI runs on CPUs 10–14 with a 30% MPS active-thread limit.
The radio uses the release L1/RU assignments and the configured
``SRK_THREAD_POOL`` (default ``5,6,7,8,9``). The gNB runs the B210 USB thread
on CPU 4 (``SRK_USB_CPU``), shared with the first RU pool worker.

When enabled, RF Lab listens on ``127.0.0.1:8000/mcp``.

Configuration
-------------

The channel emulator is configured via the ``GNB_EXTRA_OPTIONS`` environment variable in your ``.env`` file (e.g., ``config/b200/.env`` or ``config/rfsim/.env``).

**Option 1: File-based CIR**

.. code-block:: bash

   GNB_EXTRA_OPTIONS="--cir-folder /opt/oai-gnb/plugins/channel_emulation/data/pass_through_cir"

**Option 2: ZMQ-based CIR (interactive)**

.. code-block:: bash

   GNB_EXTRA_OPTIONS="--cir-zmq-num-taps 48"

These options are set in the ``.env`` file for your configuration (e.g., ``config/b200/.env`` or ``config/rfsim/.env``). The relevant command-line options are:

- ``--cir-folder``: Folder containing ``config.json`` and ``cirs.bin`` (file mode only).
- ``--cir-zmq-num-taps``: Number of CIR taps (ZMQ mode only).

Without one of these options, the channel emulator is disabled. The pass-through CIR folder (``plugins/channel_emulation/data/pass_through_cir``) applies no distortion to the signal and is useful for verifying the setup.


.. _nvidia_mps:

NVIDIA MPS
----------

The launcher manages `NVIDIA Multi-Process Service (MPS) <https://docs.nvidia.com/deploy/mps/index.html>`_
for a local GUI. In ``rfsim`` it starts the gNB first, then MPS for the
GUI only (40% active threads). The 106-PRB DGX Spark B210 profile starts
MPS first so the gNB and GUI share one server. Set ``SRK_GUI_MPS_PERCENT``
to override the GUI limit. ``stop_system.sh`` stops the managed services.


File-Based CIR Source
---------------------

CIR data can be exported directly from the `SionnaRT GUI <https://github.com/NVlabs/sionna-rt-gui>`_ into a folder below ``plugins/channel_emulation/`` for use with the file loader. The GUI currently names the two exported files ``cir_export.json`` and ``cir_export.bin``; rename them to ``config.json`` and ``cirs.bin``.

The file loader (``plugins/channel_emulation/file_loader/``) reads pre-computed CIRs from a folder containing two files:

- ``config.json``: Metadata about the CIR data.
- ``cirs.bin``: Packed binary CIR entries.

**config.json format:**

.. code-block:: json

   {
       "channel_emulation": {
           "num_taps": 16,
           "num_cirs": 140,
           "sigma_scaling": 100.0,
           "sigma_max": 200.0
       }
   }

- ``num_taps``: Number of taps per CIR.
- ``num_cirs``: Total number of CIR entries in the binary file. At least one complete slot is required; trailing entries that do not form a complete slot are ignored.
- ``sigma_scaling``: Scaling factor :math:`\sigma_{\text{scaling}}` for noise computation (see :eq:`eq:channel_emulation_noise_std`).
- ``sigma_max``: Maximum noise standard deviation :math:`\sigma_{\max}` (see :eq:`eq:channel_emulation_noise_std`).

**Binary data format (cirs.bin):**

Each entry corresponds to one OFDM symbol and has the following packed layout:

.. code-block:: c

   struct cir_entry {
       float norm;                        // Channel norm ||h_s||
       float taps[num_taps * 2];          // Complex taps [Re, Im, Re, Im, ...]
       uint16_t tap_indices[num_taps];    // Tap delay indices
   };

CIRs are organized into slots of ``num_symbols_per_slot`` entries each. The scene is played at one slot of CIRs per slot of the gNB, for uplink and downlink alike. When the end of the file is reached, playback wraps around to the beginning.

**Pass-through CIR.** A pass-through CIR is provided in ``plugins/channel_emulation/data/pass_through_cir/`` for testing and debugging. It applies no distortion (:math:`y[n] = x[n]`), configured with a single unity-gain tap and zero noise.

To generate a custom pass-through CIR:

.. code-block:: bash

   python plugins/channel_emulation/data/pass_through_cir/create_pass_through_cir.py \
       -o /tmp/pass_through -s 14 -n 10

where ``-o`` specifies the output folder, ``-s`` the number of symbols per slot (default 14), and ``-n`` the number of slots (default 1).


ZMQ-Based CIR Source
--------------------

The ZMQ mode is activated by setting the number of CIR taps via the parameter ``--cir-zmq-num-taps`` (see `Configuration`_).

The ZMQ CIR source (``plugins/channel_emulation/zmq_loader/``) exposes a ZeroMQ REP socket on container port 5555 that accepts JSON messages to update CIRs at runtime. The protocol is unauthenticated, so Docker publishes it only on host loopback as port 5556; do not expose it directly to an untrusted network.
If the GUI runs on a different machine, use SSH port forwarding for host ports 5555 and 5556.

Supported message types are:

- ``config_req``: Query the current emulator configuration (FFT size, subcarrier spacing, carrier frequency, number of taps).
- ``cir``: Push new CIR taps and noise parameters.

The ZMQ source initializes with sensible defaults (pass-through channel) and updates CIRs as messages arrive.
This is the recommended mode for interactive use with the SionnaRT GUI, which streams CIRs based on the simulated scene. The GUI can run on the same machine (e.g., DGX Spark) or on a remote machine connected over Ethernet.

Technical Background
--------------------

The CUDA channel emulator applies channel impulse responses (CIRs) to IQ samples to simulate signal distortion caused by the channel as shown in :numref:`fig:chemu_overview`. It supports a different CIR and noise standard deviation for each OFDM symbol, enabling the modeling of time-varying channels. The channel emulator computes:

.. math::
    :label: eq:channel_emulation

    y[n] = \sum_{\ell=0}^{L-1} h_s[\ell] x[n-\ell] + \sigma_s w[n]

Here, :math:`y[n]` is the :math:`n`-th output sample, :math:`h_s[\ell]` is the tap coefficient at delay :math:`\ell` for OFDM symbol :math:`s`, :math:`x[n-\ell]` is the corresponding input sample, :math:`\sigma_s` is the noise standard deviation for OFDM symbol :math:`s`, :math:`w[n]` is a complex Gaussian noise sample with unit variance, and :math:`L` is the number of taps in the CIR.

.. figure:: figs/ofdm_symbols.png
    :name: fig:ofdm_symbols
    :scale: 25 %
    :align: center

    Illustration of the OFDM symbols and corresponding time-varying CIRs.

**Channel normalization.** To prevent numerical issues, the CIR is normalized and the noise standard deviation is scaled:

.. math::
    :label: eq:channel_emulation_normalized

    \bar{y}[n] = \sum_{\ell=0}^{L-1} \bar{h}_s[\ell]\, x\left[n-\tau_s[\ell]\right] + \bar{\sigma}_s\, w[n]

where :math:`\bar{h}_s[\ell] = h_s[\ell] / \lVert h_s \rVert` is the normalized tap coefficient and

.. math::
    :label: eq:channel_emulation_noise_std

    \bar{\sigma}_s = \min\!\left(\frac{\sigma_{\text{scaling}}}{\lVert h_s \rVert},\; \sigma_{\max}\right)

When :math:`\sigma_{\text{scaling}} / \lVert h_s \rVert \leq \sigma_{\max}`, this yields the same SNR as the original equation :eq:`eq:channel_emulation`.

The noise standard deviation is given in units of the 16-bit IQ samples of the gNB, so the resulting SNR depends on the signal level. In the RF simulator, for example, the pass-through CIR with a ``sigma_scaling`` of 40 and 100 results in an uplink SNR of about 19 dB and 11 dB, respectively.

**Tap reordering.** The taps can be applied in any order using explicit delay indices :math:`\tau_s[\ell]`, enabling processing by decreasing amplitude. This allows reducing the effective number of taps :math:`L` while still capturing most of the channel energy.


Integration into OAI
--------------------

Like other plugins, the CUDA channel emulator is provided as a shared library, loaded via the OAI shared library loader. Its implementation resides in ``plugins/channel_emulation/cuda_emulator/``.

The radio unit (RU) invokes the channel emulator to apply CIRs to data samples immediately after reading them from the RF frontend (uplink), and just before writing them to the RF frontend (downlink).

.. figure:: figs/oai_flow_ul.png
    :name: fig:oai_flow_ul
    :scale: 25 %
    :align: center

    Uplink processing flow with CUDA channel emulator.

.. figure:: figs/oai_flow_dl.png
    :name: fig:oai_flow_dl
    :scale: 25 %
    :align: center

    Downlink processing flow with CUDA channel emulator.

In both directions, a slot of IQ samples is stored in a circular buffer. The channel emulator applies the CIRs in place before the samples are forwarded. This process is repeated for each slot sequentially.

**CUDA implementation.** Each CUDA thread computes the convolution for a single output sample. On DGX Spark and Jetson platforms, the shared memory architecture avoids costly host-device memory transfers typical of split-memory systems.

**Slot latency.** With channel emulation configured, start the gNB with
``SRK_CHN_EMU_PROFILE=1 ./scripts/start_system.sh b200`` to enable timing.
After the startup bypass, ``chn_emu_profile`` lines in the gNB log report
p50, p99, p99.9 and maximum latency in microseconds for RX and TX separately.
``gpu_us`` measures the CUDA event interval around the kernel. ``submit_wait_us``
is the remaining host time from submission through synchronization, including
queueing and wakeup. ``total_us`` also includes input staging and output copying.
Profiling is off by default because CUDA events add overhead.


Testing
-------

Unit tests verify correctness of each component against a reference implementation. They can be run individually:

.. code-block:: bash

   # CUDA channel emulator
   cd plugins/channel_emulation && pytest cuda_emulator/tests/unit -v

   # File loader
   cd plugins/channel_emulation && pytest file_loader/tests/unit -v

   # ZMQ loader
   cd plugins/channel_emulation && pytest zmq_loader/tests/unit -v

Alternatively, all channel emulation tests can be run via the test framework:

.. code-block:: bash

   plugins/testing/run_all_tests.sh --tutorial channel_emulation


Limitations
-----------

The following limitations currently apply:

- **SISO only**: Only single-input single-output channel emulation is supported.
- **Symbol-static CIR**: The CIR is assumed to be constant during each OFDM symbol.
- **Tap delay limit**: The maximum supported tap delay :math:`\tau[\cdot]` is 256 samples. This constant is defined in the implementation and can be increased if needed.
