5G System Configuration
=======================

This section explains how to configure the bandwidth, carrier frequency, and other key parameters of your 5G network.

The 5G network parameters are configured through the ``gnb.XXX.conf`` files. We provide several pre-configured files for common setups, but you can customize them for your needs.

The configuration files are located in the ``sionna-rk/config`` directory.
Most configurations are shared between different setups, these can be found in the ``sionna-rk/config/common`` directory:

* ``gnb.***.conf``: gNB configuration file
* ``sys_config.yaml``: OAI CN configuration file
* ``nrue.uicc.conf``: NRUE UICC configuration file (relevant for software-defined UEs)
* ``docker-compose.override.yaml``: Custom overrides for the Docker Compose file (e.g. to enable debugging tools)
* ``oai_db.sql``: database with all registered UEs

See `OpenAirInterface5G documentation <https://openairinterface-docs-5b3d70.eurecom.io/>`_ for further details about the configuration files.

A detailed explanation of the MAC parameters can be found in the `OAI MAC documentation <https://github.com/OPENAIRINTERFACE/openairinterface5g/blob/develop/doc/MAC/mac-usage.md>`_.

Generating Configuration Files
------------------------------

Create configuration files from OAI templates:

.. code-block:: bash

   ./scripts/generate-configs.sh

Configuration files are written to ``config/`` with subdirectories for each setup (e.g., ``rfsim``, ``b200``).

Environment Variables
---------------------

Environment variables can be used to customize the 5G network configuration, e.g., to load plugins or to set the thread pool size.
These variables are stored in the ``.env`` file and include the following variables:

* ``USRP_SERIAL``: Serial number of the USRP device
* ``USRP_SERIAL_UE``: Serial number of the USRP device for the UE (only for software-defined UE)
* ``GNB_CONFIG``: Path to the gNB configuration file, selected by ``SRK_PRBS`` (24, 51 or 106)
* ``GNB_EXTRA_OPTIONS``: Extra options for the gNB, e.g., library loader
* ``GNB_THREAD_POOL``: Thread pool assignment for the gNB
* ``UE_EXTRA_OPTIONS``: Extra options for the UE (only for software-defined UE), e.g., library loader
* ``USE_B2XX``: If True, USRP is used (otherwise RF simulator is used)
* ``GNB_RF_OPTIONS``: gNB RF options for USRP or rfsim
* ``UE_RF_OPTIONS``: UE RF options for USRP or rfsim
* ``<XXX>_TAG``: Which docker images to use

The provided configurations pin the OAI AMF, SMF, and UPF images to ``v2.2.2``. The traffic-generator image uses its fixed ``noble`` tag because that repository does not publish semantic version tags. Update these pins deliberately and test the complete core-network stack together.

Note that the variables must be set before starting the Docker containers.

Additional Resources
--------------------

The carrier frequency is defined using the Absolute Radio Frequency Channel Number (ARFCN). You can use the `online ARFCN calculator <https://5g-tools.com/5g-nr-arfcn-calculator/>`_ to convert between frequency and ARFCN values.

The following could be useful for setting up the 5G network:

* `Practical Guide to 5G RAN Configuration <https://hal.science/hal-04502404v1/document>`_
* `gNB Frequency Setup Guide <https://gitlab.eurecom.fr/oai/openairinterface5g/-/blob/develop/doc/gNB_frequency_setup.md>`_
* `OAI Core Network Configuration <https://gitlab.eurecom.fr/oai/cn5g/oai-cn5g-fed/-/blob/master/docs/CONFIGURATION.md>`_


