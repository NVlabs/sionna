.. _jetson_thor:

Jetson AGX Thor Setup
=====================

This guide covers the required steps to set up an `NVIDIA Jetson AGX Thor <https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-thor/>`_. The Jetson runs NVIDIA Jetson Linux, an Ubuntu-based distribution with drivers and utilities optimized for the Jetson hardware.

For a new installation, start with `JetPack 7.2.2 <https://developer.nvidia.com/embedded/jetpack/downloads/archive-7.2.2>`_
(Jetson Linux 39.2.2, Ubuntu 24.04, CUDA 13.2.2, TensorRT 11.4.1).
The setup script installs dependencies from the configured Jetson repositories.
It does not flash the board or upgrade Jetson Linux.


Post-Installation Setup
-----------------------

.. note::
   The following steps can also be executed via:

   .. code-block:: bash

      ./scripts/configure-system.agx-thor.sh

The manual commands below target JetPack 7.2.2. On older R38 installations,
use the setup script to retain the host's existing CUDA and TensorRT versions.

.. code-block:: bash

   sudo apt update
   sudo apt install -y apt-utils coreutils git-core git git-lfs cmake build-essential \
       bc libssl-dev python3 python3-pip python3-venv python3-yaml ninja-build \
       ca-certificates curl gpg pandoc cpufrequtils

Configure CUDA paths:

.. code-block:: bash

   echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
   echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}' >> ~/.bashrc
   source ~/.bashrc

Download the Sionna Research Kit:

.. code-block:: bash

   cd ~ # We assume sionna-rk is cloned in the home directory
   git clone --recurse-submodules https://github.com/NVlabs/sionna-rk.git


Docker Installation
^^^^^^^^^^^^^^^^^^^

Install Docker from the official Docker repository:

.. code-block:: bash

   # Add Docker's official GPG key
   sudo install -m 0755 -d /etc/apt/keyrings
   sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
   sudo chmod a+r /etc/apt/keyrings/docker.asc

   # Add the repository to Apt sources
   echo \
     "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu \
     $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}") stable" | \
     sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

   # Install Docker and plugins
   sudo apt update
   sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

   # Add user to docker group
   sudo usermod -aG docker $USER
   # Log out and log in again for changes to take effect


NVIDIA Container Toolkit
^^^^^^^^^^^^^^^^^^^^^^^^

Use the NVIDIA Container Toolkit supplied by JetPack 7.2.2. Do not add a
second Container Toolkit repository on this release.

.. code-block:: bash

   # Install the toolkit
   sudo apt update
   sudo apt install -y --no-remove --no-upgrade libnvidia-container-tools libnvidia-container1 \
       nvidia-container-toolkit nvidia-container-toolkit-base

   # Configure Docker runtime
   sudo nvidia-ctk runtime configure --runtime=docker

Configure Docker service for Thor:

.. code-block:: bash

   # Use a separate drop-in to preserve existing Docker overrides
   sudo mkdir -p /etc/systemd/system/docker.service.d
   if ! grep -Fqs 'DOCKER_INSECURE_NO_IPTABLES_RAW=1' /etc/systemd/system/docker.service.d/*.conf; then
     sudo tee -a /etc/systemd/system/docker.service.d/90-sionna-rk.conf <<EOF

   [Service]
   Environment="DOCKER_INSECURE_NO_IPTABLES_RAW=1"
   EOF
   fi

   # Restart Docker
   sudo systemctl daemon-reload
   sudo systemctl restart docker

Set the platform for the build tools:

.. code-block:: bash

   echo 'export SRK_PLATFORM="AGX Thor"' >> ~/.profile

The launcher reads the Thor defaults from
``config/common/platforms/AGX Thor.sh``: 51 PRBs, gNB workers on cores 9–13
and software UE workers on cores 4 and 5. Exported ``SRK_PRBS``,
``SRK_THREAD_POOL`` and ``SRK_UE_THREAD_POOL`` take precedence. Remove such
exports from ``~/.profile`` if an earlier installation added them.

The B200 profile uses continuous TX. At 51 PRBs the USRP runs at 30.72 MS/s,
reducing USB load compared with 46.08 MS/s at 106 PRBs.

With a USRP and an external UE, ``./scripts/start_system.sh b200`` uses the
same Thor layout for 24, 51 and 106 PRBs: L1 RX/TX on cores 1 and 2, the RU
on core 3, RU workers on 4–7 and gNB workers on 9–13. Cores 0 and 8 are not
reserved. The shared profiles in ``config/common/`` define the core IDs.
An explicit ``GNB_CONFIG`` or ``SRK_RADIO_CORES`` overrides the default
RU worker count, and ``SRK_THREAD_POOL`` selects the gNB workers.

TensorRT Installation
^^^^^^^^^^^^^^^^^^^^^

Install the matching packages from the kit root. The ``+cuda13.4`` suffix
is NVIDIA's package label for TensorRT 11.4.1 on JetPack 7.2.2. It does not
require replacing the host CUDA 13.2 toolkit.

.. code-block:: bash

   sudo apt install -y --no-remove "cuda-toolkit-13-2=13.2.2-1" \
       "tensorrt=11.4.1.31-1+cuda13.4" "python3-libnvinfer=11.4.1.31-1+cuda13.4"
   export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}/usr/lib/python3.12/dist-packages"
   trtexec --version

The setup script verifies that the tutorial virtual environment can import
TensorRT. When setting up manually, run ``python -c 'import tensorrt; print(tensorrt.__version__)'``
in the activated environment.

CUDA in the radio images
^^^^^^^^^^^^^^^^^^^^^^^^

Thor uses the standard OAI CUDA images. They search the Jetson driver
directory first, so the driver takes precedence over the CUDA compatibility
library.

Local builds check both images for compute capability 11.0 and allocate
and free 4 KiB of GPU memory.
This catches driver mismatches (CUDA error 803) even when ``nvidia-smi``
works. The check does not start the 5G network and is skipped with ``--ci``.

TensorRT plans for the neural receiver and demapper
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The JetPack package versions apply only to the host. The host prepares
the FP16 ONNX files using ModelOpt. The container build creates the engines
inside the selected gNB image using its own TensorRT version. Host plans
(``*.host.plan``) are separate and must not be copied over the container plans.

The standard ``make sionna-rk`` workflow builds both sets of plans. If you
built the images separately, or changed image tags, regenerate the container
plans before starting the gNB. For example, with a custom image tag:

.. code-block:: bash

   source env/bin/activate
   export GNB_TAG=my-tag UE_TAG=my-tag FLEXRIC_TAG=my-tag
   CONFIG_NAME=rfsim ./plugins/common/build_all_plugins.sh --container

Use the same tag variables when launching the network. Omit them for the
default ``latest`` images.


Quectel Modem Compatibility
^^^^^^^^^^^^^^^^^^^^^^^^^^^

If you want to connect a Quectel modem via USB to the Jetson AGX Thor, you need to build a custom kernel with the ``qmi_wwan`` kernel module. Note that this is only needed if the Thor acts as user equipment (UE).

This can be automatically done by running the following command:

.. code-block:: bash

   ./scripts/build-custom-kernel.sh
   ./scripts/install-custom-kernel.sh

This will build and install the custom kernel (see :ref:`kernel` for details). Reboot the system for the changes to take effect.


Version Information
-------------------

Check OS version:

.. code-block:: bash

   cat /etc/lsb-release
   DISTRIB_ID=Ubuntu
   DISTRIB_RELEASE=24.04
   DISTRIB_CODENAME=noble
   DISTRIB_DESCRIPTION="Ubuntu 24.04.3 LTS"

Check Jetson Linux & JetPack version:

.. code-block:: bash

   cat /etc/nv_tegra_release
   # R39 (release), REVISION: 2.2, ...
   dpkg-query -W nvidia-l4t-core cuda-toolkit-13-2 tensorrt
