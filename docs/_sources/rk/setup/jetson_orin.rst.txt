.. _jetson_orin:

Jetson AGX Orin Setup
=====================

This guide covers the required steps to set up an `NVIDIA Jetson AGX Orin <https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/>`_. The Jetson runs NVIDIA Jetson Linux, an Ubuntu-based distribution with drivers and utilities optimized for the Jetson hardware.

The installation guide aims to be self-contained. However, the following resources are generally useful for developers working with the NVIDIA Jetson Orin platform:

* `Getting Started Guide <https://developer.nvidia.com/embedded/learn/get-started-jetson-agx-orin-devkit>`_
* `User Guide <https://developer.nvidia.com/embedded/learn/jetson-agx-orin-devkit-user-guide/index.html>`_
* `Developer Guide <https://docs.nvidia.com/jetson/archives/r36.4.4/DeveloperGuide/index.html>`_

OS Installation
---------------

Start with `JetPack 6.2.1 <https://developer.nvidia.com/embedded/jetpack-sdk-621>`_
(Jetson Linux R36.4.4, Ubuntu 22.04) on the AGX Orin or Orin Nano Super
developer kit. If the board is already flashed, skip to :ref:`orin_setup`.
The flashing commands below are for AGX Orin. For Nano Super, select the
matching board in SDK Manager.

1. Pre-built Image (Recommended)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. note::
   Requires a host system with Ubuntu 20.04 or 22.04. Will not work on other systems or virtual machines. Ubuntu 24.04 is not supported.


The following code snippet downloads the pre-built image and extracts the packages. **It needs to be run on a host system with Ubuntu 20.04 or 22.04.**

Export environment variables:

.. code-block:: bash

   # Set values for r36.4.4 and the AGX Orin development kit 64gb
   export L4T_RELEASE_PACKAGE=jetson_linux_r36.4.4_aarch64.tbz2
   export SAMPLE_FS_PACKAGE=tegra_linux_sample-root-filesystem_r36.4.4_aarch64.tbz2
   export BOARD=jetson-agx-orin-devkit


.. code-block:: bash

   # Download files (may need to authenticate)
   wget https://developer.nvidia.com/downloads/embedded/l4t/r36_release_v4.4/release/jetson_linux_r36.4.4_aarch64.tbz2
   wget https://developer.nvidia.com/downloads/embedded/l4t/r36_release_v4.4/release/tegra_linux_sample-root-filesystem_r36.4.4_aarch64.tbz2


   # Prepare files
   mkdir jetson-flash && cd jetson-flash
   tar xf ../${L4T_RELEASE_PACKAGE}
   sudo tar xpf ../${SAMPLE_FS_PACKAGE} -C Linux_for_Tegra/rootfs/
   cd Linux_for_Tegra/
   sudo ./tools/l4t_flash_prerequisites.sh
   sudo ./apply_binaries.sh

   # Set Jetson in recovery mode.
   # For the AGX:
   # 1. Ensure that the developer kit is powered off.
   # 2. Press and hold down the Force Recovery button.
   # 3. Press, then release the Power button.
   # 4. Release the Force Recovery button.

   # Connect Jetson to host machine via USB-C cable

   # Flash to eMMC
   sudo ./flash.sh jetson-agx-orin-devkit internal

   # Flash to NVMe
   sudo ./tools/kernel_flash/l4t_initrd_flash.sh --external-device nvme0n1p1 \
   -c tools/kernel_flash/flash_l4t_t234_nvme.xml \
   --showlogs --network usb0 jetson-agx-orin-devkit external

   # Flash to SD card
   sudo ./tools/kernel_flash/l4t_initrd_flash.sh --external-device mmcblk0p1 \
   -c tools/kernel_flash/flash_l4t_t234_nvme.xml \
   --showlogs --network usb0 jetson-agx-orin-devkit external

2. SDK Manager
^^^^^^^^^^^^^^

Download and install the `SDK Manager <https://developer.nvidia.com/sdk-manager>`_ and follow the `SDK Manager Documentation <https://docs.nvidia.com/sdk-manager/install-with-sdkm-jetson/index.html>`_.

.. note::
   These instructions require an Ubuntu Host 20.04 or 22.04, or a CentOS/RedHat system. They will not work on other systems or virtual machines unless you do not use USB connections or tunnel them properly to the VM. The software disconnects multiple times during flashing, which can cause issues on many VMs.



3. SDK Manager Docker Container
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For advanced users, the SDK Manager is also available as a Docker container. See the `Container Documentation <https://docs.nvidia.com/sdk-manager/docker-containers/index.html>`_ for details.

.. _orin_setup:

Post-Installation Setup
-----------------------

Run these commands on the Jetson as your normal user with sudo access.
Start outside any Python virtual environment. Use a drive with enough
space for the kernel sources, Docker images and build cache.

.. code-block:: bash

   sudo apt update
   sudo apt install -y git git-lfs make
   git lfs install
   cd ~
   git clone --recurse-submodules https://github.com/NVlabs/sionna-rk.git
   cd sionna-rk
   make prepare-system
   sudo reboot

``make prepare-system`` installs CUDA 12.6, TensorRT 10.3, NVIDIA's
PyTorch wheel, Docker with the NVIDIA runtime and UHD. It creates
``env`` and checks GPU access. It also builds and installs the
:ref:`custom kernel <kernel>` for SCTP, which the 5G core needs even
in RF simulation. The ``qmi_wwan`` driver is only needed on a machine
hosting a USB modem.

The installer does not upgrade Jetson Linux. Stock R36.3 with TensorRT
8.6 cannot build the release neural receiver. On R36.3 the installer
requires CUDA 12.6 and TensorRT 10.3 to be installed separately first.

After reboot, verify the installation and start the simulator:

.. code-block:: bash

   cd ~/sionna-rk
   source env/bin/activate
   python -c 'import torch, tensorrt; print(torch.cuda.is_available(), tensorrt.__version__)'
   docker compose version
   modinfo sctp
   echo "$SRK_PLATFORM"
   make sionna-rk
   ./scripts/start_system.sh rfsim

If your checkout already includes the OAI submodule and ``config/``,
replace ``make sionna-rk`` with ``./scripts/quickstart-oai.sh --use-existing``
followed by ``make build-plugins``. This uses the pinned OAI revision.

Expect ``True 10.3.0``. Both Orin boards default to 24 PRBs for RF
simulation and B200, see ``config/common/platforms/``. For a physical radio,
follow :ref:`quickstart` to set the USRP serial number. Rebuild the
TensorRT plans whenever the runtime changes.


Orin Nano
---------

The Jetson Orin Nano can also be used with the Sionna Research Kit. The setup is similar to the AGX Orin, but with different configuration values due to its 6-core CPU (vs 12 on AGX Orin).

``make prepare-system`` selects the Nano Super configuration automatically:

* **Power mode**: Uses mode 2 (25W) instead of mode 0 (unlimited)
* **Thread pools**: the gNB and the software UE both use cores 2–5
  (``config/common/platforms/Orin Nano Super.sh``)
* **PRBs**: 24, as on AGX Orin.


Version Information
-------------------

Check OS version:

.. code-block:: bash

   cat /etc/lsb-release
   DISTRIB_ID=Ubuntu
   DISTRIB_RELEASE=22.04
   DISTRIB_CODENAME=jammy
   DISTRIB_DESCRIPTION="Ubuntu 22.04.4 LTS"

Check Jetson Linux & JetPack version:

.. code-block:: bash

   dpkg-query -W nvidia-l4t-core cuda-toolkit-12-6 libnvinfer10
   # Reference versions: L4T 36.4.4, CUDA 12.6, TensorRT 10.3
