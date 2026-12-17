.. _scripts_reference:

Documentation of Scripts
========================

This guide provides a reference for the scripts available in the `scripts` directory.

Setup Scripts
-------------

.. toctree::
   :maxdepth: 1

   ../scripts/quickstart-oai
   ../scripts/quickstart-cn5g
   ../scripts/configure-system
   ../scripts/install-usrp

Linux Kernel Customization
--------------------------

.. toctree::
   :maxdepth: 1

   ../scripts/build-custom-kernel
   ../scripts/install-custom-kernel

Configuration Files
-------------------

.. toctree::
   :maxdepth: 1

   ../scripts/start-system
   ../scripts/stop-system
   ../scripts/generate-configs

Helpers
-------

* ``detect_host.sh`` prints the platform name (e.g., ``DGX Spark``).
* ``prb_options.sh`` is sourced by ``start_system.sh`` to load the platform
  defaults from ``config/common/platforms/``.

Building Docker Images
----------------------

.. toctree::
   :maxdepth: 1

   ../scripts/build-cn5g-images
   ../scripts/build-oai-images

Development / Patch tracking
----------------------------

.. toctree::
   :maxdepth: 1

   ../scripts/get-config-changes
   ../scripts/get-oai-changed-files
   ../scripts/get-oai-cn5g-commit-versions
   ../scripts/get-oai-commit-versions
