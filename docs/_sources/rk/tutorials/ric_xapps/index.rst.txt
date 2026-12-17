.. _ric_xapps:

RAN Intelligent Controller (RIC) & xApps
=========================================

.. figure:: figs/5g_stack.png
   :align: center
   :alt: 5G Stack Overview

   Overview of the deployed 5G end-to-end stack with IP addresses and interfaces of each container. The ``monitor_xapp`` container (192.168.73.155) is not shown. Figure adapted from `OpenAirInterface <https://gitlab.eurecom.fr/oai/openairinterface5g/-/blob/develop/ci-scripts/yaml_files/5g_rfsimulator/README.md#2-deploy-containers>`_.

This tutorial demonstrates how to monitor your 5G network using the near-real-time RAN Intelligent Controller (RIC) and xApps as specified in the O-RAN architecture [O-RAN]_.

In this architecture, the gNB connects to the RIC via the E2 interface and offers its measurements through *service models*, e.g., for the MAC layer. xApps are applications on top of the RIC that subscribe to these service models, without modifying the RAN code itself.

We leverage OpenAirInterface's FlexRIC [FlexRIC]_, an open-source near-real-time RIC. The matching E2 agent is already integrated into the OpenAirInterface gNB. As a simple example, we will develop an xApp that reads MCS and BLER values from the gNB using the Python API.

System Preparation
------------------

The FlexRIC container is built automatically with the ``make sionna-rk`` command (see :ref:`quickstart`). When building the FlexRIC container manually, ensure the FlexRIC container version matches your gNB container version.

Start the RIC and gNB containers with E2 interface enabled (default config):

.. code-block:: bash

   ./scripts/start_system.sh rfsim

Verify the RIC is running via

.. code-block:: bash

   docker ps

You should see the ``nearRT-RIC`` container running.

Verify the E2 connection in the gNB logs:

.. code-block:: bash

   docker logs -f oai-gnb

.. code-block:: text

    [E2 NODE]: mcc = 262 mnc = 99 mnc_digit = 2 nb_id = 3584
    [E2 NODE]: Args 192.168.73.154 /usr/local/lib/flexric/
    [E2 AGENT]: nearRT-RIC IP Address = 192.168.73.154, PORT = 36421, RAN type = ngran_gNB, nb_id = 3584
    [E2 AGENT]: Initializing ...
    ...
    [E2-AGENT]: E2 SETUP-REQUEST tx

This confirms that the gNB transmitted an E2 setup request. Verify that the RIC
accepted the connection and that the default xApp subscribed successfully. By default, the ``monitor_xapp`` container runs the ZeroMQ stats server described below, which logs (abbreviated):

.. code-block:: bash

   docker logs monitor_xapp

.. code-block:: text

   Connected to RIC
   Found 1 E2 node(s)
   Subscribed to MAC service model

The number of E2 nodes may differ when multiple gNBs are connected. The E2
network is defined in ``config/common/docker-compose.yaml``, and the address of the RIC in the ``e2_agent`` section of the gNB configuration file.

Example: MCS Monitor xApp
-------------------------

This xApp monitors the Modulation and Coding Scheme (MCS) and Block Error Rate (BLER) values from the gNB. See `FlexRIC documentation <https://gitlab.eurecom.fr/mosaic5g/flexric>`_ and the `OAI interface documentation <https://gitlab.eurecom.fr/oai/openairinterface5g/-/blob/develop/openair2/E2AP/README.md>`_ for a detailed description of the Service Models and the xApp SDK.

The complete implementation can be found in ``plugins/ric_xapps/src/monitor_mcs.py``. It consists of three parts.

An xApp receives the reports of a service model in a callback. The indication message ``ind`` contains the statistics of all UEs of the node; we print the MCS and the BLER of downlink and uplink at most once every two seconds:

.. literalinclude:: monitor_mcs.py
   :language: python
   :start-at: class MCSMonitorCallback(ric.mac_cb):
   :end-before: def main():

The main loop initializes the xApp SDK, asks the RIC for the connected E2 nodes, and subscribes to the MAC service model of each new node with one report per second:

.. literalinclude:: monitor_mcs.py
   :language: python
   :start-at: def main():
   :end-before: [DOC_END]

When the xApp is stopped, it removes its subscriptions again:

.. literalinclude:: monitor_mcs.py
   :language: python
   :start-at: def signal_handler(sig, frame):
   :end-before: # Define a callback class


Running the xApp
----------------

xApps can connect to multiple gNBs. The xApp runs in its own container (``monitor_xapp``), built from the FlexRIC image that ships the xApp SDK. It could equally run on another machine that can reach the RIC, or in the same container as the RIC by modifying the ``docker-compose.yaml`` file.

After starting the system, monitor the xApp logs:

.. code-block:: bash

   docker logs -f monitor_xapp

By default, this container runs the ZeroMQ stats server explained below. To run the
example above instead, add this line to the ``.env`` file for your configuration
before starting the system:

.. code-block:: bash

   XAPP_SCRIPT=../../plugins/ric_xapps/src/monitor_mcs.py

Note that this requires ``iperf3`` traffic (see :ref:`run_tutorials`). Without traffic, the UE is not scheduled and an MCS of zero is reported.

ZeroMQ Integration
------------------

In a more advanced example, we integrate a ZeroMQ server to stream MAC statistics to an external application such as the SionnaRT GUI.
By default, we use port 5555 for the ZeroMQ server.

You can find the ZeroMQ server example in ``plugins/ric_xapps/src/zmq_stats_server.py`` and the client in ``plugins/ric_xapps/src/zmq_stats_client.py``.

After starting the system, start the ZeroMQ client to subscribe to the MAC statistics:

.. code-block:: bash

   python3 plugins/ric_xapps/src/zmq_stats_client.py

Example output:

.. code-block:: text

    --- UE Stats #49 (TS: 1764678434707) ---
    UE 0, RNTI 64233 (0xfae9): MCS ↑28/↓13, BLER ↑0.000/↓0.000, PRBs ↑106/↓10
    ---

Note that the pre-installed SionnaRT GUI automatically subscribes to the MAC statistics and displays the MCS and BLER values in the GUI. If the GUI runs on a different machine, please use port forwarding to forward the ZeroMQ server port to the GUI machine.

You can now develop your own custom xApps to implement additional monitoring logic for your 5G network. Controlling the network would additionally require a control service model, which is not covered in this tutorial.

References
----------

.. [FlexRIC] Robert Schmidt, Mikel Irazabal, and Navid Nikaein, "FlexRIC: An SDK for next-generation SD-RANs," *Proceedings of the 17th International Conference on emerging Networking EXperiments and Technologies (CoNEXT '21)*, pp. 411-425, 2021.

.. [O-RAN] https://www.o-ran.org/specifications
