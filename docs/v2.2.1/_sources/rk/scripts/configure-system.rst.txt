======================
configure-system.sh
======================

SYNOPSIS
========

.. program:: configure-system.sh

.. code-block:: bash

    configure-system.sh
        [-h|--help]
        [--force-platform <platform>]
        [--ci]
        [--verbose]
        [--dry-run]

DESCRIPTION
===========

Performs several configuration steps required for the proper operation of the system. The script auto-detects the platform and runs the appropriate platform-specific configuration script.

Supported platforms:

* ``agx-orin`` - NVIDIA Jetson AGX Orin Developer Kit
* ``agx-thor`` - NVIDIA Jetson AGX Thor Developer Kit
* ``orin-nano`` - NVIDIA Jetson Orin Nano Super Developer Kit
* ``dgx-spark`` - NVIDIA DGX Spark

The script installs software dependencies, configures Docker, and sets power modes as described in the platform setup guides.

This script requires elevated privileges for certain operations. You need to log out and log back in for Docker group changes to take effect.

OPTIONS
=======

.. option:: --force-platform <platform>

    Override auto-detection and force configuration for a specific platform. Valid values: ``agx-orin``, ``agx-thor``, ``orin-nano``, ``dgx-spark``.

.. option:: --ci

    Skip host-only steps that are not available in CI containers: JetPack/L4T packages, Docker daemon restart, power mode, CPU governor and udev rules.

.. option:: --verbose

    Print the platform script before running it.

.. option:: --dry-run

    Print the platform script that would run, without running it.

.. option:: -h, --help

    Display help message and exit.

EXAMPLES
========

.. code-block:: bash

    ./scripts/configure-system.sh
    ./scripts/configure-system.sh --force-platform dgx-spark
    ./scripts/configure-system.sh --dry-run --verbose
