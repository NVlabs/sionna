.. _first_call:

Your First Call
===============

You can now run your first data transmission. Please ensure that your system is wired as shown in :numref:`figure_system_setup2`.

We now verify that the system is working as expected and a connection can be established. For this, we use the `iperf3` tool to test the performance of the 5G connection. Further, the system load is monitored using `nvtop` (DGX Spark) or `jtop` (Jetson).

Run the following commands to verify the connectivity:

.. code-block:: bash

   # Check connection status
   nmcli connection show

   # Check that ip address is assigned to wwan0
   ip addr show wwan0

   # Test internet connectivity through the 5G tunnel
   ping -I wwan0 google.com

And to monitor the system:

.. code-block:: bash

   # View gNB logs
   docker logs -f oai-gnb

   # Monitor performance on DGX Spark
   nvtop

   # Monitor performance on Jetson
   jtop

The following commands test the performance of the 5G connection:

.. code-block:: bash

   # if not already running, start iperf3 server in EXT-DN Docker container
   docker exec -d oai-ext-dn iperf3 -s

   # On the client (UE)
   # Downlink test
   iperf3 -u -t 10 -i 1 -b 1M -B 12.1.1.2 -c 192.168.72.135 -R

   # Uplink test
   iperf3 -u -t 10 -i 1 -b 1M -B 12.1.1.2 -c 192.168.72.135

   # change 1M to the desired throughput in Mbit/s

The above commands assume that the UE has assigned the IP address 12.1.1.2 and the ext-dn is at 192.168.72.135 as shown in :numref:`fig_5g_stack`. The IP addresses can be changed to your own configuration.

Congratulations - your system is now ready! You can now have your first call over your private 5G network.

For inspiration and as blueprint for your own experiments, you can try the following tutorials:

* Explore the :ref:`accelerated_ldpc` tutorial and learn about the accelerated RAN
* Learn about :ref:`data_acquisition` to generate training data for your own AI/ML models
* Discover the toolchain from training in Sionna to the :ref:`neural_demapper` in a real 5G network
* Run a :ref:`ue_emulator`
* Replace classical receiver signal processing with a neural network in the :ref:`neural_receiver` tutorial
