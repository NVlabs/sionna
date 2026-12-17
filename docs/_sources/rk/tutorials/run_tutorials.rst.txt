.. _run_tutorials:

Running the Tutorials
=====================

This is a quick reference guide to run the precompiled tutorials. For in-depth explanations, see the individual :ref:`tutorials` pages.

Tutorials are implemented as plugins which can be enabled in the
``config/<setup-type>/.env`` file. The ``GNB_EXTRA_OPTIONS`` snippets below are
lines to place in that file, not commands to run in a terminal. Keep only the
line for the tutorial you want to run uncommented.

The following sections assume that the system is started in the ``rfsim``
configuration without connected hardware.

Every tutorial follows the same four steps:

.. code-block:: bash

    # 1. Set GNB_EXTRA_OPTIONS in config/rfsim/.env (see the sections below)

    # 2. (Re)start the system
    ./scripts/stop_system.sh
    ./scripts/start_system.sh rfsim

    # 3. Check that the containers are running and view the gNB logs
    docker ps
    docker logs -f oai-gnb

    # 4. Generate traffic: most plugins only run when data is scheduled
    docker exec -ti oai-nr-ue iperf3 -t 30 -B 12.1.1.2 -c 192.168.72.135      # uplink
    docker exec -ti oai-nr-ue iperf3 -t 30 -B 12.1.1.2 -c 192.168.72.135 -R   # downlink

Here, ``12.1.1.2`` is the IP address of the UE (see :ref:`ue_emulator`). Each section below lists the option to set and the lines to look for in the gNB logs. If a plugin cannot be loaded, the gNB logs contain a line starting with ``[LOADER] library ... is not loaded``.

Plugins & Data Acquisition
--------------------------

See :ref:`data_acquisition`. The capture plugin writes the demapper inputs (IQ symbols) and outputs (LLRs) to two files, which must exist and be writable by the container:

.. code-block:: bash

    mkdir -p plugins/data_acquisition/logs
    touch plugins/data_acquisition/logs/{demapper_in,demapper_out}.txt
    chmod 666 plugins/data_acquisition/logs/{demapper_in,demapper_out}.txt

Set in ``config/rfsim/.env``:

.. code-block:: bash

    GNB_EXTRA_OPTIONS="--loader.demapper.shlibversion _capture"

The capture plugin prints no message of its own. The two files fill up as soon as uplink traffic is scheduled:

.. code-block:: bash

    head plugins/data_acquisition/logs/demapper_in.txt
    # Output: timestamps, modulation, IQ values...

    head plugins/data_acquisition/logs/demapper_out.txt
    # Output: timestamps, modulation, LLR values...

GPU-Accelerated LDPC Decoding
-----------------------------

See :ref:`accelerated_ldpc`. Set in ``config/rfsim/.env``:

.. code-block:: bash

    GNB_EXTRA_OPTIONS="--loader.ldpc.shlibversion _srk_cuda"

Lines to look for in the gNB logs:

.. code-block:: text

    Initializing LDPC runtime 20
    Initialized SRK CUDA LDPC decoder

Neural Demapper
---------------

See :ref:`neural_demapper`. The TensorRT engine is built automatically during installation of the Sionna Research Kit. To rebuild it, for example after changing the model, run ``make build-plugins``, which calls ``plugins/neural_demapper/scripts/build-trt-plans.sh`` on the host and in the build container.

.. note::

   The build script auto-detects the installed TensorRT version. On TensorRT 10 and earlier it builds the engine directly with ``trtexec --fp16``. On TensorRT 11+, where strongly-typed networks are the default and the ``--fp16`` build flag was removed, the script first converts the ONNX model to FP16 with `NVIDIA ModelOpt <https://github.com/NVIDIA/TensorRT-Model-Optimizer>`_ (``python3 -m modelopt.onnx.autocast``) and then builds the engine from the FP16 ONNX. ModelOpt is installed via ``nvidia-modelopt[onnx]`` in ``requirements.txt`` (set up by ``scripts/configure-system.dgx-spark.sh``); the build script activates the ``env`` virtual environment automatically. Only the host needs ModelOpt: the build container reuses the FP16 ONNX written by the host build.

Set in ``config/rfsim/.env``:

.. code-block:: bash

    # we limit the MCS indices to 10 in order to stay within the 16-QAM modulation order
    GNB_EXTRA_OPTIONS="--loader.demapper.shlibversion _trt --MACRLCs.[0].dl_max_mcs 10 --MACRLCs.[0].ul_max_mcs 10"

The plugin loads the TensorRT engine as defined in ``plugins/neural_demapper/config/demapper_trt.config``.

Lines to look for in the gNB logs:

.. code-block:: text

    Initializing TRT demapper (TID 20)
    Initializing TRT runtime 20
    Initialized TRT demapper

Neural Receiver
---------------

See :ref:`neural_receiver`. The TensorRT engine is built automatically during installation of the Sionna Research Kit. To rebuild it, run ``make build-plugins``.

.. note::

   As with the neural demapper, the build script auto-detects the TensorRT version and, on TensorRT 11+, converts the ONNX model to FP16 with NVIDIA ModelOpt before building the engine.

Set in ``config/rfsim/.env``:

.. code-block:: bash

    # we limit the uplink MCS index to 10 to exclude modulation orders above 16-QAM
    GNB_EXTRA_OPTIONS="--loader.receiver.shlibversion _neural_rx --MACRLCs.[0].ul_max_mcs 10"

Lines to look for in the gNB logs:

.. code-block:: text

    Initializing TRT receiver (TID 20)
    Initializing TRT runtime 20
    Initialized TRT receiver

With uplink traffic, the gNB logs also show the live statistics of the receiver.

Link Adaptation
---------------

See :ref:`link_adaptation` for all available variants and configuration details. The plugin replaces the default MCS selection algorithm in the MAC scheduler. Set in ``config/rfsim/.env``:

.. code-block:: bash

    # Simple OLLA
    GNB_EXTRA_OPTIONS="--loader.link_adaptation.shlibversion _olla"

    # Advanced OLLA with MCS history
    GNB_EXTRA_OPTIONS="--loader.link_adaptation.shlibversion _mcs_hist_olla"

Line to look for in the gNB logs (the same for both variants):

.. code-block:: text

    Initializing SNR-based OLLA link adaptation module

Channel Emulation
-----------------

See :ref:`channel_emulation`. Use the file-based mode for pre-computed CIRs or the ZMQ mode for interactive use with the SionnaRT GUI. Set in ``config/rfsim/.env``:

.. code-block:: bash

    # File-based CIR (pass-through, no distortion)
    GNB_EXTRA_OPTIONS="--cir-folder /opt/oai-gnb/plugins/channel_emulation/data/pass_through_cir"

    # ZMQ-based CIR (interactive, use with SionnaRT GUI)
    GNB_EXTRA_OPTIONS="--cir-zmq-num-taps 48"

Lines to look for in the gNB logs (here for the file-based mode):

.. code-block:: text

    Channel emulation enabled: CIR source=cir_file, folder=/opt/oai-gnb/plugins/channel_emulation/data/pass_through_cir, num_taps=1
    Channel Emulator initialized

The :ref:`ric_xapps` stats server can be used to visualize UE statistics (MCS, BLER) alongside the channel emulation. It is automatically started and available on port 5555. It is also integrated into the SionnaRT GUI.

The channel emulator works best with the `SionnaRT GUI <https://github.com/NVlabs/sionna-rt-gui>`_ to generate and export CIRs. It is automatically installed when you install the requirements.txt file, and can be started via:

.. code-block:: bash

    sionna-rt-gui --priority --config spark_quectel.yaml

To start the local GUI with the network and automatic :ref:`MPS management <nvidia_mps>`,
use ``./scripts/start_system.sh rfsim --channel-emulation --gui-config spark_quectel.yaml``
or ``./scripts/start_system.sh b200 --channel-emulation``. Add ``--rf-lab``
to include RF Lab. Stop the demo with ``./scripts/stop_system.sh``.

Agentic RF Lab
--------------

See :doc:`Agentic RF Lab <agentic_rf_lab/Agentic_RF_Lab>`. The hot-swappable channel estimator is loaded as a plugin and evaluated with the file-based channel emulator, so set in ``config/rfsim/.env``:

.. code-block:: bash

    GNB_EXTRA_OPTIONS="--loader.chest.shlibversion _hotswap --cir-folder /opt/oai-gnb/plugins/channel_emulation/data/pass_through_cir"

Line to look for in the gNB logs:

.. code-block:: text

    [chest] following /opt/oai-gnb/plugins/rf_lab/hotswap/active

Start uplink traffic (step 4 above), then start the MCP server on the machine that runs the gNB:

.. code-block:: bash

    export RFLAB_CIR_FOLDER=plugins/channel_emulation/data/pass_through_cir
    python plugins/rf_lab/rflab/server.py --port 8000

The notebook of the tutorial, or any AI agent that supports MCP, can now connect to ``http://<testbed-address>:8000/mcp``.
