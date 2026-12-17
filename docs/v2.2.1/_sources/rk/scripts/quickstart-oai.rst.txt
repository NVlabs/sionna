======================
quickstart-oai.sh
======================

SYNOPSIS
========

.. program:: quickstart-oai.sh

.. code-block:: bash

    quickstart-oai.sh
        [-h|--help]
        [--clean]
        [--use-existing]
        [--debug]
        [--no-build]
        [--skip-flexric-patch]
        [--tag <tagname>]
        [--oai-version <version>]
        [--ci]
        [--source <kit-rootdir>]
        [--dest <openairinterface5g_dir>]

DESCRIPTION
===========

Perform the steps needed to end with a set of working Docker images for OpenAirInterface. The images can then be started using one of the provided configurations using the start-system script.

By default, the script clones the OpenAirInterface repository at the specified version, applies patches from the Sionna Research Kit to OpenAirInterface and FlexRIC, and calls Docker to build the images. It can instead build from an existing OpenAirInterface checkout.

OPTIONS
=======

.. option:: --source <kit-rootdir>

    Specify the root directory of Sionna Research Kit. This will be used to locate the required patches for OpenAirInterface. The default is the repository root inferred from the script location.

.. option:: --dest <openairinterface5g_dir>

    Specify the destination directory for the OpenAirInterface code. Code will be cloned and patched here. Default is ``ext/openairinterface5g``.

.. option:: --use-existing

    Use the existing OpenAirInterface checkout at ``--dest`` instead of cloning and patching a repository. The destination must be a valid OpenAirInterface Git checkout. This option cannot be used with ``--clean``. The ``--oai-version`` option does not apply when using an existing checkout. The OpenAirInterface patch is not applied, but the FlexRIC patch is, unless ``--skip-flexric-patch`` is given.

.. option:: --oai-version <version>

    Specify the OAI version/branch to checkout. Default is ``2026.w49``.

.. option:: --tag <tagname>

    Use <tagname> for the created Docker images. Default is ``latest``.

.. option:: --clean

    Remove the OpenAirInterface directory before proceeding, then clone and patch a fresh checkout. This option cannot be used with ``--use-existing``. If the directory exists and neither option is specified, the script will abort.

.. option:: --no-build

    Skip the build step of the Docker images.

.. option:: --skip-flexric-patch

    Don't apply the Sionna Research Kit patch to the FlexRIC submodule. By default, the patch is applied after the submodules are initialized, unless it is already applied; if ``patches/flexric.patch`` doesn't exist, this step is skipped. Without it, the Python xApp SDK of the FlexRIC version in OpenAirInterface 2026.w49 can't be loaded, so the RIC xApps don't work.

.. option:: --debug

    Enable debug output during the build process.

.. option:: --ci

    Enable CI mode for automated builds.

.. option:: -h, --help

    Display help message and exit.

EXAMPLES
========

.. code-block:: bash

    ./scripts/quickstart-oai.sh
    ./scripts/quickstart-oai.sh --clean
    ./scripts/quickstart-oai.sh --clean --tag experimental
    ./scripts/quickstart-oai.sh --oai-version 2026.w49 --no-build
    ./scripts/quickstart-oai.sh --use-existing --dest ./ext/openairinterface5g

SEE ALSO
========

:doc:`start_system.sh <start-system>`, :doc:`build-oai-images.sh <build-oai-images>`
