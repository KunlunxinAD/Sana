# SPDX-License-Identifier: Apache-2.0

"""Select eager PyTorch kernels when CUDA Triton binaries cannot run."""

import os

USE_TRITON = os.getenv("SANA_ROBOT_DISABLE_TRITON", "0") != "1"
