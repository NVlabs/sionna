.. _sionna:

Sionna Installation
===================

Sionna is only required for development purposes. It is not required to run the OpenAirInterface stack.

.. note::
   The Sionna Research Kit uses Sionna 2.1 or newer, which is based on PyTorch. Sionna declares Python 3.11 or newer; on Jetson Orin, its PHY package is installed on the Python 3.10 of JetPack 6. See the platform-specific sections below.


Virtual Environment
-------------------

``./scripts/configure-system.sh`` creates a virtual environment in ``env``
in the project root and installs the requirements of your platform. On Orin,
follow :ref:`orin_setup` first. Activate the environment with:

.. code-block:: bash

   source env/bin/activate

For a manual installation, create the environment first and continue with
the section for your platform:

.. code-block:: bash

   python3 -m venv env
   source env/bin/activate


DGX Spark
---------

On DGX Spark, install all requirements (including PyTorch and Sionna):

.. code-block:: bash

   pip install -r requirements.txt


Jetson Thor
-----------

On Jetson Thor, install all requirements:

.. code-block:: bash

   pip install -r requirements_thor.txt


Jetson AGX Orin & Orin Nano
---------------------------

Use the CUDA 12.6 and TensorRT 10.3 stack described in :ref:`jetson_orin`.
``./scripts/configure-system.sh`` creates ``env`` if no virtual environment
is active and checks GPU access. For a manual installation from the project
root, use Python 3.10 with access to JetPack's system packages:

.. code-block:: bash

   sudo apt install -y python3-venv libopenblas-dev libsimde-dev
   source scripts/orin-jetpack.sh
   install_orin_python "$PWD" 0
   source env/bin/activate

.. note::
   The Orin requirements select NVIDIA's ARM64 PyTorch 2.5 preview wheel
   for CUDA 12.6, not the generic PyPI wheel. The helper also links
   cuSPARSELt into the wheel's library search path and installs
   ``sionna-no-rt==2.2.1`` without dependency resolution. Keep NumPy at 1.26.4 for
   binary compatibility. This is a PHY-only workaround outside Sionna's
   declared Python, PyTorch, NumPy and h5py requirements. ``pip check``
   reports the three package version conflicts. Use a dedicated environment.


TensorRT Python Bindings
------------------------

To access system TensorRT bindings in the virtual environment:

On AGX Orin and Orin Nano, use a virtual environment created with
``--system-site-packages`` or expose the Ubuntu bindings explicitly:

.. code-block:: bash

   export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}/usr/lib/python3.10/dist-packages"

On AGX Thor:

.. code-block:: bash

   echo 'export PYTHONPATH=$PYTHONPATH:/usr/lib/python3.12/dist-packages' >> ~/.profile
   echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.profile
   source ~/.profile

Verification
------------

Verify that PyTorch detects the GPU:

.. code-block:: python

   import torch
   print(torch.__version__)
   print(torch.cuda.is_available())
   print(torch.cuda.get_device_name(0))

Expected output (version string, CUDA availability, device name):

.. code-block:: text

   2.x.x
   True
   NVIDIA <device name>
