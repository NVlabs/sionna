.. _usage:

Configuration and Usage
=======================

The link adaptation plugins are compiled automatically as part of the gNB Docker image build (``make build-gnb``). No additional build steps are required.

Selecting a Link Adaptation Variant
------------------------------------

A plugin variant is loaded by setting ``GNB_EXTRA_OPTIONS`` in the ``.env`` file for your configuration (e.g., ``config/rfsim/.env`` or ``config/b200/.env``):

.. code-block:: bash

   # OAI's original link adaptation algorithm (default, no plugin needed)
   # (leave GNB_EXTRA_OPTIONS unset or comment it out)

   # Simple OLLA — scheduling statistics-based adaptation
   GNB_EXTRA_OPTIONS="--loader.link_adaptation.shlibversion _olla"

   # Advanced OLLA with HARQ feedback history (recommended)
   GNB_EXTRA_OPTIONS="--loader.link_adaptation.shlibversion _mcs_hist_olla"

   # Basic logging — OAI-LA with CSV data collection
   GNB_EXTRA_OPTIONS="--loader.link_adaptation.shlibversion _log"

   # Advanced logging — OAI-LA with HARQ history and CSV data collection
   GNB_EXTRA_OPTIONS="--loader.link_adaptation.shlibversion _mcs_hist_log"

The OLLA variants rely on pre-computed data bundled in ``plugins/link_adaptation/data/AWGN_results/``: simple OLLA reads raw BLER-vs-SNR tables (one ``mcs*_awgn_5G.csv`` per MCS), while advanced OLLA reads sigmoid-fit parameters from ``bler_sigma_fit.csv``. Both are mounted automatically via the ``plugins`` volume — no manual configuration is needed.

.. note::

   Advanced OLLA currently supports PDSCH MCS tables 1 and 2. MCS table 3 is intentionally unsupported; if configured, the plugin logs an error and retains the UE's current MCS rather than applying thresholds from a different table.

Start the system and verify the plugin loaded:

.. code-block:: bash

   ./scripts/start_system.sh rfsim   # or b200 for over-the-air
   docker logs oai-gnb 2>&1 | grep "link adaptation"

For the OLLA variants, you should see ``Initializing SNR-based OLLA link adaptation module``.

Data Collection
---------------

The logging and OLLA variants write CSV statistics files to ``/opt/oai-gnb/plugins/link_adaptation/`` inside the container, which maps to ``plugins/link_adaptation/`` on the host via the ``plugins`` bind mount.
All variants write ``link_adaptation_stats_out.csv`` with one row per MCS decision: timestamp, frame, maximum, old and new MCS, and the average BLER.
The ``_log`` and ``_olla`` variants add the scheduling counters (``num_dl_sched``, ``num_dl_retx``) and write a second file ``link_adaptation_stats_in.csv`` with the inputs of the decision.
The ``_mcs_hist_*`` variants add the ACK/NACK counts instead (``num_acks``, ``num_nacks``, ``ack_tb``). The OLLA variants additionally record the reported and the effective SNR and include an RNTI column. The files are overwritten whenever the gNB starts.

Evaluation
----------

To evaluate and compare link adaptation algorithms under realistic channel conditions, the :ref:`channel_emulation` tutorial can be used. It allows controlled, reproducible experiments with site-specific channel models and provides live MCS and BLER visualization via the RIC stats server.
