.. _quickstart:

Quickstart
==========

By following this guide, you can set up your private software-defined 5G network in an afternoon using the Sionna Research Kit. The system allows you to connect commercial off-the-shelf (COTS) user equipment (UE), either via cable or over-the-air.

.. warning::
    Ensure compliance with local RF spectrum regulations before conducting over-the-air experiments.

.. note::
   On a freshly flashed AGX Orin or Orin Nano Super, follow the
   :ref:`JetPack 6.2.1 setup <orin_setup>` from installation through
   the first RF simulation. For DGX Spark (DGX OS 7.3 or later) or
   :ref:`jetson_thor`, the short path for experienced OAI users is:

   .. code-block:: bash

      # Checkout the GitHub repository
      git clone --recurse-submodules https://github.com/NVlabs/sionna-rk.git
      cd sionna-rk

      # Prepare system
      make prepare-system

      # Reboot
      sudo reboot

      # Build Sionna RK images and config
      make sionna-rk

      # You can now start the end-to-end system in the rf-simulator mode
      ./scripts/start_system.sh rfsim

      # Or connect your USRP and run real transmissions.
      # Note that you need to modify the .env file in the
      # config/b200/ directory to set your USRP serial number
      ./scripts/start_system.sh b200

What follows is a more detailed sequence of steps, including hardware configuration details.

Hardware Requirements
---------------------

.. _figure_system_setup:

.. figure:: figs/system_setup_diagram.png
   :align: center
   :alt: Overview of the deployed setup.
   :width: 520px
   :name: system_overview

   Overview of the deployed setup. See `Ettus OAI reference architecture <https://kb.ettus.com/OAI_Reference_Architecture_for_5G_and_6G_Research_with_USRP>`_ for details.

:numref:`figure_system_setup` shows the setup of the Sionna Research Kit consisting of a USRP, a Quectel modem, and a DGX Spark. In the following, we will guide you through the steps to setup the system. The following components are required to run the Sionna Research Kit. Please refer to the :ref:`bom` for detailed specifications:

* `NVIDIA DGX Spark <https://www.nvidia.com/en-us/products/workstations/dgx-spark/>`_
* `Ettus USRP B210/B206mini <https://www.ettus.com/product-categories/usrp-bus-series/>`_
* `Quectel RM520N-GLAA module <https://www.quectel.com/product/5g-rm520n-series/>`_ connected to a host PC
* `Programmable SIM, USIM, or ISIM card <https://sysmocom.de/products/sim/sysmoisim-sja5/index.html>`_
* PC/SC-compatible smart-card reader
* RF cables, splitters/combiners, attenuators, and/or antennas

Connect the components as shown in :numref:`figure_system_setup`.
This means that the DGX Spark is connected to the USRP and the Quectel modem is connected to the host machine. Connect the UE and the USRP via RF cables and corresponding splitters/combiners. Note that an attenuator in-between the USRP and the UE is strongly recommended to protect the USRP from high power levels.


Step 1: DGX Spark Setup
-----------------------

For DGX Spark, you need to install the latest DGX OS (7.3 or later).

If you want to run the Research Kit on the Jetson platform, please refer to the :ref:`jetson_orin` or :ref:`jetson_thor` setup guide.


Install the prerequisites:

.. code-block:: bash

   sudo apt update
   sudo apt install -y git git-lfs

Clone the repository:

.. code-block:: bash

   git clone --recurse-submodules https://github.com/NVlabs/sionna-rk.git
   cd sionna-rk

.. note::
   The automated setup path is:

   .. code-block:: bash

      make prepare-system

   This command performs the system configuration below, creates the Python
   environment and installs UHD. On Jetson, it also installs the custom
   kernel. After it completes, reboot and continue with the USRP
   verification in Step 2.

Alternatively, perform the setup manually:

.. code-block:: bash

   ./scripts/configure-system.sh
   sudo reboot


The installer creates a Python virtual environment in ``env`` with the
packages for your platform. Activate it for testing and development:

.. code-block:: bash

   source env/bin/activate

Step 2: USRP Setup
------------------

If you used ``make prepare-system``, UHD is already installed. Otherwise,
install it manually:

.. code-block:: bash

   ./scripts/install-usrp.sh

Connect the USRP and verify that it is detected:

.. code-block:: bash

   uhd_find_devices
   uhd_usrp_probe

.. note::
    Make note of your USRP's serial number - you'll need it later for configuration.

.. note::
   Sometimes OAI gets confused if the USRP firmware is not loaded. In that case, run one of the uhd utilities to load the default firmware in the device, and retry.

Step 3: UE Setup
----------------

Program the SIM with pySim and a PC/SC-compatible reader by following :ref:`sim-pysim`. Ensure that the IMSI is registered in ``config/common/oai_db.sql`` and that the authentication parameters match the core-network configuration.

Insert SIM card into the Quectel modem and configure the modem on the host machine (see :ref:`quectel`):

.. code-block:: bash

   sudo mmcli -m 0 --enable
   sudo nmcli c add type gsm ifname cdc-wdm0 con-name oai apn oai connection.autoconnect yes

Step 4: Deploy 5G Stack
-----------------------

.. _figure_5g_stack:

.. figure:: figs/5g_stack.png
   :align: center
   :alt: 5G Stack Overview

   Overview of the deployed 5G end-to-end stack with IP addresses and interfaces of each container. Figure from `OpenAirInterface <https://gitlab.eurecom.fr/oai/openairinterface5g/-/blob/develop/ci-scripts/yaml_files/5g_rfsimulator/README.md#2-deploy-containers>`_.

:numref:`figure_5g_stack` shows the block diagram of the complete system (see `OpenAirInterface5G guide <https://gitlab.eurecom.fr/oai/openairinterface5g/-/blob/develop/ci-scripts/yaml_files/5g_rfsimulator/README.md#2-deploy-containers>`_ for more details). The 5G stack is deployed via Docker containers. The following steps build and deploy the core network components and the RAN components:

.. note::
   The following steps can also be executed via:

   .. code-block:: bash

      make sionna-rk

.. code-block:: bash

   # Pull, patch and build OAI containers
   ./scripts/quickstart-oai.sh

   # Or build from an existing OAI checkout
   ./scripts/quickstart-oai.sh --use-existing --dest ./ext/openairinterface5g

   # Generate config files
   ./scripts/generate-configs.sh

   # Build plugins specific components (e.g., TRT engines)
   ./plugins/common/build_all_plugins.sh --host
   ./plugins/common/build_all_plugins.sh --container

The system can be configured via environment variables. You can configure the system by editing the environment variables in the `.env` file in the `config/b200/` or `config/rfsim/` directory, respectively.

Edit `config/b200/.env` and set the following parameters:

* Set your USRP serial number

The number of PRBs and the CPU assignments of each platform are set in
``config/common/platforms/``: 24 PRBs on AGX Orin and Orin Nano Super, 51 on
AGX Thor and 106 on DGX Spark. Set ``SRK_PRBS`` to 24, 51 or 106 to select
another bandwidth. ``start_system.sh`` adjusts the soft-UE options and enables
three-quarter sampling on the USRP at 106 PRBs. Add ``--dry-run`` to preview
the settings.

And finally, you can start the system:

.. code-block:: bash

   # For real hardware setup using the USRP
   ./scripts/start_system.sh b200

   # Or for RF simulations without using real hardware
   ./scripts/start_system.sh rfsim


Monitor the system:

.. code-block:: bash

   # Show running containers
   docker ps -a

   # View gNB logs
   docker logs -f oai-gnb

The docker containers should be all in a "healthy" state and the gNB log should
indicate that the UE is successfully connected (``in-sync``).

Have Your First Call
--------------------

Congratulations, your system is now running and ready for your own experiments!

Verify connectivity on the host machine (using the Quectel modem):

.. code-block:: bash

   # Check connection status
   nmcli connection show

   # Check that ip address is assigned to wwan0
   ip addr show wwan0

   # Test internet connectivity through the 5G tunnel
   ping -I wwan0 google.com

This has been successfully tested on Raspberry Pi OS, for other distributions the Quectel QConnectManager might need to be installed manually.

Monitor system load:

.. code-block:: bash

   # On DGX Spark
   nvtop

   # On Jetson
   jtop


And run performance tests:

.. code-block:: bash

   # If not already running, start iperf3 server in Docker container
   docker exec -d oai-ext-dn iperf3 -s

   # On the client (UE); you need to install iperf3 on the host machine
   # Downlink test
   iperf3 -u -t 1000 -i 1 -b 1M -B 12.1.1.2 -c 192.168.72.135 -R

   # Uplink test
   iperf3 -u -t 1000 -i 1 -b 1M -B 12.1.1.2 -c 192.168.72.135

   # Change 1M to the desired throughput in Mbit/s

You can now have your first call over your private 5G network!

We hope that you have enjoyed this quickstart guide! For inspiration and as blueprint for your own experiments, you can now try the following precompiled tutorials:

* Explore the :ref:`accelerated_ldpc` tutorial and learn about accelerated RAN
* Learn about :ref:`data_acquisition` to generate training data for your own AI models
* Discover the toolchain from training in Sionna to the :ref:`neural_demapper` in a real 5G network
* Run a :ref:`ue_emulator`
* Replace classical receiver signal processing with a neural network in the :ref:`neural_receiver` tutorial

Check the :ref:`tutorials` page for more info.

For detailed configuration and troubleshooting, see the :ref:`setup` guide, visit the `Sionna Discussions <https://github.com/NVLabs/sionna/discussions>`_, or report Sionna RK-specific problems in the `Sionna RK GitHub Issues <https://github.com/NVlabs/sionna-rk/issues>`_.
