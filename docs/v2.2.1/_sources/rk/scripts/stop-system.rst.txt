======================
stop_system.sh
======================

SYNOPSIS
========

.. program:: stop_system.sh

.. code-block:: bash

    stop_system.sh

DESCRIPTION
===========

Stop the launcher-managed ray tracer and RF Lab, bring down the 5G Compose
stack, then stop its MPS server. Traffic started separately on a physical
UE is managed on that host.

EXAMPLES
========

.. code-block:: bash

    ./scripts/stop_system.sh

SEE ALSO
========

:doc:`start_system.sh <start-system>`
