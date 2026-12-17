.. _debugging:

Debugging & Troubleshooting
===========================

This guide provides a collection of tips and tricks for debugging and troubleshooting the Sionna Research Kit.


First Checks
------------

Most problems show up in the logs. Before you start a debugger, check the following:

.. code-block:: bash

   # are all containers running and healthy?
   docker ps

   # what does the gNB report?
   docker logs oai-gnb

   # was a plugin not loaded?
   docker logs oai-gnb 2>&1 | grep LOADER

If a plugin cannot be loaded, the gNB logs contain a line starting with ``[LOADER] library ... is not loaded``. 
Ensure the plugin has been built successfully (``make build-plugins``). The log lines that each tutorial prints when it is active are listed in :ref:`run_tutorials`.


Attaching a Debugger (``gdb`` and VS Code)
------------------------------------------

.. note::
   Comment out the ``e2_agent`` block in the gNB configuration file
   (``config/common/gnb.sa.band78.<N>prbs.conf``) before debugging. Otherwise,
   the E2 agent aborts the gNB as soon as a debugger stops it.

To run a ``gdbserver`` inside the gNB container to which debuggers can attach, we override the command line of the container.
The file ``config/common/docker-compose.override.yaml`` is merged automatically with ``docker-compose.yaml`` and already contains the lines used in this guide; you only need to uncomment them.

.. code-block:: yaml
   :caption: docker-compose.override.yaml

   services:
     oai-gnb:
       command: ["gdbserver",":7777","/opt/oai-gnb/bin/nr-softmodem"]

This prepends ``gdbserver :7777`` to the default command of the ``oai-gnb`` container, which can be obtained as follows:

.. code-block:: bash

   $ docker inspect --format='{{json .Config.Cmd}}' oai-gnb
   ["/opt/oai-gnb/bin/nr-softmodem"]

The entrypoint script of the container appends the configuration file and all options from the ``.env`` file.

After starting the system with ``./scripts/start_system.sh``, the gNB waits for a debugger. The gNB container always has the IP address ``192.168.71.140``. We can attach using ``gdb`` as follows:

.. code-block:: bash

   $ gdb
   > target remote 192.168.71.140:7777

.. note::
   On the DGX Spark, ``gdbserver`` 15.1 (Ubuntu 24.04) aborts with an internal
   error as soon as the program continues.
   This is a known ``gdbserver`` bug on CPUs with 128-bit SVE vectors and is
   fixed in version 16. Until then, run ``gdb`` inside the container as
   described in the next section.

To debug from VS Code, no ``gdbserver`` is needed. The following example ``launch.json`` runs the ``gdb`` of the gNB container via ``docker exec`` and attaches to the running gNB. When asked for the process, select the first ``nr-softmodem`` entry. If you work on a different machine than the container host, connect VS Code to the host first (e.g., with the Remote - SSH extension).

.. code-block:: json

   {
     "version": "0.2.0",
     "configurations": [
       {
         "name": "Attach to gNB",
         "type": "cppdbg",
         "request": "attach",
         "program": "/opt/oai-gnb/bin/nr-softmodem",
         "processId": "${command:pickRemoteProcess}",
         "pipeTransport": {
           "pipeCwd": "${workspaceRoot}",
           "pipeProgram": "docker",
           "pipeArgs": ["exec", "-i", "--privileged", "oai-gnb", "sh", "-c"],
           "debuggerPath": "/usr/bin/gdb"
         },
         "sourceFileMap": {
           "/oai-ran": "${workspaceRoot}/ext/openairinterface5g"
         },
         "MIMode": "gdb",
         "setupCommands": [
           {
             "description": "Enable pretty-printing for gdb",
             "text": "-enable-pretty-printing",
             "ignoreFailures": true
           }
         ]
       }
     ]
   }

Debugging Interactively Inside a Container
------------------------------------------

Instead of starting the gNB automatically, the container can start an interactive shell. Add the following to the ``docker-compose.override.yaml`` file:

.. code-block:: yaml
   :caption: docker-compose.override.yaml

   services:
     oai-gnb:
       stdin_open: true # docker run -i
       tty: true        # docker run -t
       entrypoint: /bin/bash

After running ``./scripts/start_system.sh``, the gNB container is up, but the gNB itself is not running. Attach to the container and start the gNB manually via the entrypoint script, which adds the configuration file and the options from the ``.env`` file. For example, to start a debug session, run

.. code-block:: bash

   $ docker container attach oai-gnb
   $ /opt/oai-gnb/bin/entrypoint.sh gdb --args ./bin/nr-softmodem

Running Memcheck
----------------

The ``compute-sanitizer`` tool from the NVIDIA CUDA Toolkit runs a GPU memcheck. Start it in an interactive container session as above:

.. code-block:: bash

   $ docker container attach oai-gnb
   $ /opt/oai-gnb/bin/entrypoint.sh compute-sanitizer --require-cuda-init=no --tool memcheck ./bin/nr-softmodem


Profiling with NVIDIA Nsight Systems
------------------------------------

To profile inside a container, we can mount the `Nsight Systems CLI tools <https://docs.nvidia.com/nsight-systems/UserGuide/index.html>`_ installed on the host. Add the following to the ``docker-compose.override.yaml`` file:

.. code-block:: yaml
   :caption: docker-compose.override.yaml

   services:
     oai-gnb:
       stdin_open: true # docker run -i
       tty: true        # docker run -t
       entrypoint: /bin/bash
       cap_add:
        - SYS_ADMIN
       volumes:
        - /opt/nvidia/nsight-systems/:/opt/nvidia/nsight-systems

The installed versions are listed by ``ls /opt/nvidia/nsight-systems``. To collect a profile, run ``nsys`` inside the gNB container as follows:

.. code-block:: bash

   $ docker container attach oai-gnb
   $ /opt/oai-gnb/bin/entrypoint.sh /opt/nvidia/nsight-systems/<version>/bin/nsys profile -t cuda,nvtx,osrt --duration 30 -o /tmp/sysprofile ./bin/nr-softmodem

Afterwards, copy the profile to the host and open it in the Nsight Systems GUI:

.. code-block:: bash

   $ docker cp oai-gnb:/tmp/sysprofile.nsys-rep .
