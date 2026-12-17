.. _data_acquisition:

Plugins & Data Acquisition
==========================

.. figure:: figs/tutorial_capture_overview.png
   :align: center
   :width: 600px
   :alt: Data capture overview

   Schematic overview of the data capture plugin for the 5G NR PHY layer. MIMO aspects omitted for simplicity.

The Sionna Research Kit uses the OpenAirInterface (OAI) plugin system [OAILib]_ to integrate custom code. This tutorial shows how to capture real-world 5G signals (IQ samples) using a plugin that replaces the demapper function. The captured dataset can be used for training in the :ref:`neural_demapper` tutorial.


Quick Start: Data Capture Plugin
--------------------------------

Let's start with how to use the data capture plugin.
The next section will then explain the technical background and how to create your own plugin.

Create log files:

.. code-block:: bash

    mkdir -p plugins/data_acquisition/logs
    touch plugins/data_acquisition/logs/{demapper_in,demapper_out}.txt
    chmod 666 plugins/data_acquisition/logs/{demapper_in,demapper_out}.txt

The plugin folder is automatically mounted to the gNB container.
This allows you to read/write the log files from the host system and can also be used to pass configuration files or models to the plugin (see :ref:`neural_demapper` tutorial).

Enable the plugin by setting the following line in the ``.env`` file of your
configuration, for example ``config/rfsim/.env`` or ``config/b200/.env``:

.. code-block:: bash

    GNB_EXTRA_OPTIONS="--loader.demapper.shlibversion _capture"

.. note::
   The plugin writes text files in the receive path, which adds latency. With a USRP, the 24 PRB configuration (``SRK_PRBS=24``) is usually the better choice for capturing; at 106 PRB, the gNB may not keep up with real time and the UE does not connect.

This loads the ``libdemapper_capture.so`` shared library when the gNB starts. The main benefit is that plugins are selected at startup without recompiling the gNB, which allows for a flexible integration of custom code in the OAI stack. For example, you can now also load the :ref:`neural_demapper` plugin as an alternative demapper.

Start the gNB.

.. code-block:: bash

    ./scripts/start_system.sh rfsim

The plugin is loaded and captures the data as soon as uplink traffic is scheduled (see :ref:`run_tutorials` for the iperf3 command).
You should then see entries in the log files ``demapper_in.txt`` and ``demapper_out.txt``.

.. note::

   Both files are overwritten whenever the gNB starts, and they grow quickly: a few minutes of traffic can produce several hundred megabytes.

Data Format
-----------

Both files use a simple text format. The first line is the resolution of the clock. Then follows one block per call of the demapper, i.e., per OFDM symbol of a PUSCH transmission:

.. code-block:: text

    0.000000001         # Clock resolution (only once, at the start of the file)
    1373853.185968662   # Timestamp of the block
    QPSK                # Modulation: QPSK, QAM16, QAM64 or QAM256
    96                  # Number of symbols in the block
    177 -179            # One row per symbol
    -179 176
    ...

- ``demapper_in.txt``: Each row contains the real and imaginary part of an IQ sample, followed by the channel-magnitude thresholds used for higher-order QAM (none for QPSK, one pair for QAM16, two for QAM64 and three for QAM256). This gives 2, 4, 6, or 8 values per symbol.
- ``demapper_out.txt``: Each row contains the output LLRs, with one value per modulation bit.

The neural demapper tutorial currently consumes only the 16-QAM records.

The following snippet reads the captured 16-QAM symbols and plots them, normalized by the channel magnitude:

.. code-block:: python

    import numpy as np
    import matplotlib.pyplot as plt

    def read_capture(filename, modulation="QAM16", max_blocks=200):
        """Rows of the first `max_blocks` blocks with the given modulation."""
        blocks = []
        with open(filename) as f:
            next(f)                                           # clock resolution
            while len(blocks) < max_blocks and f.readline():  # timestamp
                name = f.readline().strip()
                num = int(f.readline())
                rows = [f.readline() for _ in range(num)]
                if name == modulation:
                    blocks.append(np.loadtxt(rows, ndmin=2))
        return np.concatenate(blocks)

    x = read_capture("plugins/data_acquisition/logs/demapper_in.txt")
    y = (x[:, 0] + 1j * x[:, 1]) / x[:, 2]  # normalize by the channel magnitude
    plt.scatter(y.real, y.imag, s=1)
    plt.xlabel("In-phase")
    plt.ylabel("Quadrature")

.. figure:: figs/tutorial_capture_constellation.png
   :align: center
   :width: 350px
   :alt: Captured 16-QAM constellation

   Captured 16-QAM symbols at the input of the demapper.

See the :ref:`neural_demapper` tutorial for an example of loading this data in Python.


Writing Your Own Plugin
-----------------------

The following section explains the technical details on how to create your own plugin and integrate it into the OAI stack.


Step 1: Define the Plugin Interface
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each plugin type needs an interface definition. The demapper interface is shared by all demapper plugins and is defined in `plugins/neural_demapper/src/nr_demapper_extern.h <https://github.com/NVlabs/sionna-rk/blob/main/plugins/neural_demapper/src/nr_demapper_extern.h>`_:

.. literalinclude:: nr_demapper_extern.h
   :language: c
   :start-after: START marker-plugin-extern
   :end-before: END marker-plugin-extern

The interface contains function pointers for:

- ``init``: Called once at startup
- ``init_thread``: Called for each worker thread in the thread pool (optional)
- ``shutdown``: Called at cleanup
- ``compute_llr``: The main function that replaces the original OAI demapper function


Step 2: Implement the Plugin Functions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Your plugin must export functions matching the above interface. The simplest example is the pass-through plugin in `plugins/data_acquisition/src/nr_demapper_orig.c <https://github.com/NVlabs/sionna-rk/blob/main/plugins/data_acquisition/src/nr_demapper_orig.c>`_:

.. literalinclude:: nr_demapper_orig.c
   :language: c
   :start-after: START marker-plugin-orig
   :end-before: END marker-plugin-orig

The return value of ``compute_llr`` is the contract with the gNB: 1 means that the plugin has computed the LLRs, 0 means that the gNB falls back to OAI's own demapper.

The capture plugin follows the same structure. Here are its initialization and shutdown functions from `plugins/data_acquisition/src/nr_demapper_capture.c <https://github.com/NVlabs/sionna-rk/blob/main/plugins/data_acquisition/src/nr_demapper_capture.c>`_:

.. literalinclude:: nr_demapper_capture.c
   :language: c
   :start-after: START marker-capture-init
   :end-before: END marker-capture-init

.. literalinclude:: nr_demapper_capture.c
   :language: c
   :start-after: START marker-capture-shutdown
   :end-before: END marker-capture-shutdown

The main processing function is implemented in `plugins/data_acquisition/src/nr_demapper_capture.c <https://github.com/NVlabs/sionna-rk/blob/main/plugins/data_acquisition/src/nr_demapper_capture.c>`_:


.. literalinclude:: nr_demapper_capture.c
   :language: c
   :start-after: START marker-capture-compute-llr
   :end-before: END marker-capture-compute-llr

The switch delegates each supported modulation order to OAI's reference
demapper and then records the matching inputs and LLRs.


Step 3: Create the Plugin Loader
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In order to load the plugin, we need to create a loader function that maps function names to symbols in your shared library. This is done in `plugins/neural_demapper/src/nr_demapper_load.c <https://github.com/NVlabs/sionna-rk/blob/main/plugins/neural_demapper/src/nr_demapper_load.c>`_, which is again shared by all demapper plugins:

.. literalinclude:: nr_demapper_load.c
   :language: c
   :start-after: START marker-capture-load
   :end-before: END marker-capture-load


Step 4: Register the Plugin
^^^^^^^^^^^^^^^^^^^^^^^^^^^


Add your plugin to the central plugin system in ``plugins/common/src/plugins.c``:

.. literalinclude:: plugins.c
   :language: c
   :start-after: START marker-plugins
   :end-before: END marker-plugins

The file registers all physical layer plugins of the Sionna Research Kit; the demapper only needs the lines that refer to ``demapper_interface``. Note that the :ref:`accelerated_ldpc` tutorial is not registered here as it is a separate OAI plugin that uses the existing OAI loader independently of the Sionna Research Kit. The :ref:`link_adaptation` plugins are part of the MAC layer and are registered in ``plugins/common/src/mac_plugins.c``.

Step 5: Hook into OAI Code
^^^^^^^^^^^^^^^^^^^^^^^^^^

Finally, the OAI code must call your plugin instead of the original function. We patch the PUSCH receiver in ``openair1/PHY/NR_TRANSPORT/nr_ulsch_demodulation.c`` of the OpenAirInterface codebase to add this hook around the call to the default demapper ``nr_compute_llr``:

.. code-block:: c

   // a demapper plugin returns 0 for the cases it does not handle, these use the default demapper
   c16_t *rxdataF_comp = &pusch_vars->rxdataF_comp[aatx][symbol * buffer_length];
   int handled = 0;
   if (demapper_interface.compute_llr)
     handled = demapper_interface.compute_llr(rxdataF_comp,
                                              rxF_ch_maga[aatx],
                                              rxF_ch_magb[aatx],
                                              rxF_ch_magc[aatx],
                                              llr[aatx],
                                              pusch_vars->ul_valid_re_per_slot[symbol],
                                              symbol,
                                              rel15_ul->qam_mod_order);
   if (!handled)
     nr_compute_llr(rxdataF_comp,
                    rxF_ch_maga[aatx],
                    rxF_ch_magb[aatx],
                    rxF_ch_magc[aatx],
                    llr[aatx],
                    pusch_vars->ul_valid_re_per_slot[symbol],
                    symbol,
                    rel15_ul->qam_mod_order);

The original implementation is used when no demapper plugin is configured, i.e., the ``--loader.demapper.shlibversion`` parameter is not set, or when the plugin returns 0. The hook is used for PUSCH on the gNB, except for two-layer PUSCH, which uses the joint MMSE demapper of OAI.


Step 6: Add CMake Build Rules
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each plugin needs a ``CMakeLists.txt`` that registers the loader with the build system, builds the plugin as a shared library, and adds it as a dependency of the gNB target. The following is the file of this tutorial, which builds the pass-through and the capture plugin:

.. literalinclude:: CMakeLists.txt
   :language: cmake
   :start-at: set(CMAKE_LIBRARY_OUTPUT_DIRECTORY

Then add your subdirectory to `plugins/CMakeLists.txt <https://github.com/NVlabs/sionna-rk/blob/main/plugins/CMakeLists.txt>`_:

.. code-block:: cmake

    add_subdirectory(data_acquisition)


Summary
-------

Rebuild the gNB images with

.. code-block:: bash

    make build-gnb

You can now use the plugin by setting the ``--loader.demapper.shlibversion`` parameter to ``_capture``.

Though plugins add implementation overhead, the advantage is that they are selected at startup: you can switch between implementations without recompiling the gNB, which makes it easy to compare them.

The :ref:`accelerated_ldpc`, :ref:`neural_demapper`, :ref:`neural_receiver`, :ref:`link_adaptation`, :ref:`channel_emulation` and :doc:`Agentic RF Lab <../agentic_rf_lab/Agentic_RF_Lab>` tutorials are implemented as plugins and can be used as a drop-in replacement for the original OAI functions.

References
----------

.. [OAILib] `OAI Shared Library Loader <https://github.com/OPENAIRINTERFACE/openairinterface5g/blob/develop/common/utils/DOC/loader.md>`_
