# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute 3D Hessian of scalar field

import numpy as np
from TF import TF
from ITF import ITF

def hessian3D(p,Grid):

   dim = np.shape(p)
   Fp = TF(p)

   H = np.zeros(tuple(dim[0:3])+(6,))

   # Hessian component notation : 11 22 33 12 13 23
   H[:,:,:,0] = ITF(-(Grid.K1*Grid.K1)*Fp)
   H[:,:,:,1] = ITF(-(Grid.K2*Grid.K2)*Fp)
   H[:,:,:,2] = ITF(-(Grid.K3*Grid.K3)*Fp)
   H[:,:,:,3] = ITF(-(Grid.K1*Grid.K2)*Fp)
   H[:,:,:,4] = ITF(-(Grid.K1*Grid.K3)*Fp)
   H[:,:,:,5] = ITF(-(Grid.K2*Grid.K3)*Fp)
   return H
