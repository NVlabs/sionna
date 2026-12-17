.. _software_configuration:

Software Configuration
======================

The Sionna Research Kit is built on the `OpenAirInterface 5G stack <https://openairinterface.org/>`_ and provides patches to ensure compatibility with the DGX Spark platform. OpenAirInterface is now developed as `Duranta <https://lfnetworking.org/projects/duranta/>`_, a project of the Linux Foundation; this documentation keeps the name OpenAirInterface (OAI). If you plan to deploy your own custom algorithms, you need to rebuild the containers from source which requires a few careful changes to ensure compatibility with the arm64 platform.

The following steps are required to setup the software components:

.. toctree::
   :maxdepth: 1

   OAI
   5g_config
   sionna
