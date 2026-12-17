.. _quickstart-cn5g:

======================
quickstart-cn5g.sh
======================

SYNOPSIS
========

.. program:: quickstart-cn5g.sh

.. code-block:: bash

    quickstart-cn5g.sh
        [-h|--help]
        [--branch <branchname>]
        [--clean]
        [--debug]
        [--no-build]
        [--tag <tagname>]
        [--source <kit-rootdir>]
        [--dest <oai-cn5g-fed_dir>]

DESCRIPTION
===========

Start from scratch and perform the steps needed to end with a set of working Docker images for the 5G Core Network. The images can then be started using one of the provided configurations using the start-system script.

The script clones the OpenAirInterface Core Network Federated repository, synchronizes its components, and calls Docker to build the images directly from the upstream sources.

OPTIONS
=======

.. option:: --source <kit-rootdir>

    Specify the root directory of Sionna Research Kit. This is used to locate the Core Network image build script. The default is the repository root inferred from the script location.

.. option:: --dest <oai-cn5g-fed_dir>

    Specify the destination directory for the Core Network code. Code will be cloned here. Default is ``ext/oai-cn5g-fed``.

.. option:: --branch <branchname>

    Specify the branch/version to checkout. Default is ``v2.2.2``.

.. option:: --tag <tagname>

    Use <tagname> for the core network function images. Default is the selected source branch, currently ``v2.2.2``. The traffic-generator image uses ``noble``.

.. option:: --clean

    Remove the Core Network directory before proceeding. If the directory exists and the flag is not specified, the script will abort.

.. option:: --no-build

    Skip the build step of the Docker images. Only clone and synchronize the repository.

.. option:: --debug

    Enable debug output during the build process.

.. option:: -h, --help

    Display help message and exit.

EXAMPLES
========

.. code-block:: bash

    ./scripts/quickstart-cn5g.sh
    ./scripts/quickstart-cn5g.sh --clean
    ./scripts/quickstart-cn5g.sh --branch v2.2.2 --tag v2.2.2

SEE ALSO
========

:doc:`start_system.sh <start-system>`, :doc:`build-cn5g-images.sh <build-cn5g-images>`
