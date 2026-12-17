.. _ue_emulator:

Software-defined End-to-End 5G Network
======================================

This tutorial shows how to run the entire end-to-end 5G network with a software-defined user equipment (UE). As both ends of the link are then under your control, you can evaluate novel --- non-standard compliant --- algorithms and protocols.
Examples are two-sided network functions such as AI/ML-based CSI feedback compression or custom constellations for `pilotless communications <https://arxiv.org/pdf/2009.05261>`_.

Ensure that you have already built the UE image ``oai-nr-ue-cuda`` (see :ref:`OAI`). It runs as the container ``oai-nr-ue``.

.. note:: For end-to-end RF experiments, this tutorial requires a
    second device with another USRP connected to it. Alternatively, you can connect two USRPs to the same device. Without any radio hardware, you can use OAI's `rfsimulator mode <https://gitlab.eurecom.fr/oai/openairinterface5g/-/blob/develop/radio/rfsimulator/README.md>`_.
    In this mode, the UE is connected to the gNB via a simulated RF interface.

Run the gNB
-----------

Start the gNB first, so that the UE can connect to it.

.. code-block::

    # start the gNB with USRP connected
    ./scripts/start_system.sh b200

    # or start the gNB in rfsimulator mode
    ./scripts/start_system.sh rfsim

Check that the gNB is running correctly:

.. code-block::

    docker logs -f oai-gnb

During initialization, the gNB prints the parameters that the UE needs:

.. code-block::

    136387.122571 [PHY] A (nr_common_signal_proced:92) Command line parameters for OAI UE: -C 3604800000 -r 106 --numerology 1 --ssb 516

Here, ``-C`` is the carrier frequency in Hz, ``-r`` the number of PRBs, ``--numerology 1`` selects 30 kHz subcarrier spacing, and ``--ssb`` is the position of the SSB. They depend on the configuration file of the gNB and must match on both sides.

Run the UE
-----------

The ``.env`` files in ``config/rfsim`` and ``config/b200`` already pass these parameters to the UE via ``UE_EXTRA_OPTIONS``. The values are derived from the number of PRBs (``SRK_PRBS``), so there is nothing to edit. Only if you use your own gNB configuration file, replace them with the values that your gNB prints.

In ``config/b200/.env``, set ``USRP_SERIAL_UE`` to the serial number of the USRP connected to the UE. For cable-based experiments, the two USRPs must be connected as shown in :numref:`figure_system_setup2`.

Instead of a real SIM card, the UE is configured via the file
``config/common/nrue.uicc.conf``. If you modify the IMSI, ensure that it is registered in ``config/common/oai_db.sql``. Otherwise, the UE will not be recognized by the 5G core network.

In rfsimulator mode, the ``start_system.sh`` script starts the UE automatically. For B200 deployments, start the UE separately:

.. code-block:: bash

   # load environment variables
   source scripts/prb_options.sh
   set -a
   source config/b200/.env
   set +a

   # start the UE container
   cd config/common/
   docker compose up -d oai-nr-ue

   # and shut down the UE
   docker compose stop oai-nr-ue

With two devices, run these commands on the device of the UE.

Verify that the UE is running correctly:

.. code-block::

    docker logs -f oai-nr-ue

You should now see the UE connected to the gNB.


Test Performance
----------------

Verify that an IP address was assigned:

.. code-block::

    docker exec -ti oai-nr-ue ifconfig

This should show a network interface with IP address ``12.1.1.2``.

Ping an external network:

.. code-block::

    docker exec -ti oai-nr-ue ping -I oaitun_ue1 google.com

You can access the current UE statistics via

.. code-block::

    docker exec -ti oai-nr-ue cat nrL1_UE_stats-0.log

Or run an end-to-end speed test. The iperf3 server already runs in the data network container ``oai-ext-dn`` behind the core network:

.. code-block::

    # uplink test (UE to data network)
    docker exec -ti oai-nr-ue iperf3 -u -t 10 -i 1 -b 5M -B 12.1.1.2 -c 192.168.72.135

    # downlink test (data network to UE)
    docker exec -ti oai-nr-ue iperf3 -u -t 10 -i 1 -b 5M -B 12.1.1.2 -c 192.168.72.135 -R

To simulate a multi-user scenario, you can run multiple UEs by adding more instances of ``oai-nr-ue`` to the file ``config/common/docker-compose.yaml``.

Testing in RF Simulator Mode
----------------------------

The OpenAirInterface (OAI) RF simulator enables testing without physical radio hardware. This section summarizes its basic usage. For further details, see the following resources:

* `OAI RF-Simulator Guide <https://gitlab.eurecom.fr/oai/openairinterface5g/-/blob/develop/radio/rfsimulator/README.md>`_
* `Channel Modeling Guide <https://github.com/OPENAIRINTERFACE/openairinterface5g/blob/develop/openair1/SIMULATION/TOOLS/DOC/channel_simulation.md>`_
* `Telnet Usage Guide <https://github.com/OPENAIRINTERFACE/openairinterface5g/blob/develop/common/utils/telnetsrv/DOC/telnetusage.md>`_

Basic Configuration
^^^^^^^^^^^^^^^^^^^

The RF simulator is configured in ``config/rfsim/.env``. To enable channel modeling, extend the gNB radio options:

.. code-block:: text

   GNB_RF_OPTIONS="--rfsim --rfsimulator.[0].options chanmod"

and the UE radio options:

.. code-block:: text

   UE_RF_OPTIONS="--rfsim --telnetsrv --rfsimulator.[0].options chanmod --rfsimulator.[0].serveraddr 192.168.71.140"

The channel models themselves are defined in the ``channelmod`` block of the gNB configuration file (``config/common/gnb.sa.band78.<N>prbs.conf``) and of the UE configuration file (``config/common/nrue.uicc.conf``).

Dynamic Reconfiguration
^^^^^^^^^^^^^^^^^^^^^^^

The channel models can be changed at runtime through Telnet.
See the `Telnet Usage Guide <https://github.com/OPENAIRINTERFACE/openairinterface5g/blob/develop/common/utils/telnetsrv/DOC/telnetusage.md>`_ for details.

The downlink channel is controlled on the UE:

.. code-block:: bash

   # Connect to UE
   telnet 192.168.71.150 9090

   # View current settings
   channelmod show current

   # View available profiles
   channelmod show predef

   # Set noise power
   channelmod modify 0 noise_power_dB -10

The uplink channel is controlled on the gNB:

.. code-block:: bash

   # Connect to gNB
   telnet 192.168.71.140 9090

   # Set noise power
   channelmod modify 1 noise_power_dB -10

.. note::
   Changes take effect immediately. No restart is required.
