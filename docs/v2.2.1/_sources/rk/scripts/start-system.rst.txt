======================
start_system.sh
======================

SYNOPSIS
========

.. program:: start_system.sh

.. code-block:: bash

    start_system.sh [config-name] [--channel-emulation] [--gui-config FILE | --no-gui] [--rf-lab] [--dry-run]

DESCRIPTION
===========

Start a set of Docker containers using the configuration files defined in [config-name], from the config/ directory. The script starts the 5G core network components (MySQL, AMF, SMF, UPF, ext-DN), the nearRT-RIC, and then the gNB. If the configuration name contains "rfsim", it also starts the software UE. Finally, it starts the monitor xApp.

OPTIONS
=======

.. option:: config-name

    Use the files in the directory config/<config-name> to start and configure the Docker containers. Default is ``rfsim``.

.. option:: --channel-emulation

    Enable the live ZMQ channel emulator (48 taps by default). In ``rfsim``,
    restart the network and start downlink iperf3 on the software UE. In
    ``b200``, use the physical UE and launch the Quectel GUI preset. Start
    traffic separately on the UE host. Neither mode edits the ``.env`` file.

.. option:: --gui-config FILE

    Start a local Sionna RT GUI with ``--channel-emulation``. ``FILE`` is a
    YAML file or the name of a preset shipped with the GUI, such as
    ``spark_quectel.yaml``.
    In ``rfsim``, omit this option to supply CIRs from another process.
    A local GUI requires a logged-in desktop session.

.. option:: --no-gui

    Skip the local GUI and MPS server, e.g. for a remote ray tracer.

.. option:: --rf-lab

    Load the hot-swappable channel estimator and start the RF Lab MCP
    server on ``127.0.0.1:8000``. Can be used independently of the GUI.

.. option:: --dry-run

    Render the Compose settings and show the launch configuration without
    starting or stopping anything. This does not check hardware availability.

PRBs and CPU placement
======================

Each platform has one file in ``config/common/platforms/`` with its default
number of PRBs and CPU assignments. Edit it for persistent launcher
defaults. For a single run, prefix the command with an environment variable.
The preview lists inherited settings, including those exported in
``~/.profile`` by older installers. Remove or unset those exports to use
the repository defaults.

* ``SRK_PRBS`` selects 24, 51 or 106 PRBs.

* ``SRK_THREAD_POOL`` and ``SRK_UE_THREAD_POOL`` select the gNB and software
  UE workers. A direct ``GNB_THREAD_POOL`` override replaces the entire
  gNB pool option; avoid setting both.
* ``SRK_USB_CPU`` pins the USB thread of a B2xx USRP to one core (4 on DGX
  Spark). The gNB applies it when it opens the device.
* On DGX Spark, ``SRK_GUI_CPUS`` and ``SRK_RF_LAB_CPUS`` select the CPUs of
  the GUI and RF Lab.
* L1 and RU thread assignments come from the displayed OAI configuration.
  ``SRK_RADIO_CORES`` can override individual settings without editing
  every bandwidth configuration.

EXAMPLES
========

.. code-block:: bash

    ./scripts/start_system.sh
    ./scripts/start_system.sh rfsim
    ./scripts/start_system.sh b200
    ./scripts/start_system.sh b200 --channel-emulation --rf-lab
    SRK_GUI_CPUS=12-15 ./scripts/start_system.sh b200 --channel-emulation --dry-run
    ./scripts/start_system.sh rfsim --channel-emulation --gui-config spark_quectel.yaml

SEE ALSO
========

:doc:`stop_system.sh <stop-system>`
