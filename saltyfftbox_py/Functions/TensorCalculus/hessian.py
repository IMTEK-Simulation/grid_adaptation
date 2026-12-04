# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute 2D Hessian of scalar field

import numpy as np
from TF import TF
from ITF import ITF

def hessian(p,Grid):

   dim=np.shape(p)
   if len(dim)==2: p = np.reshape(p,tuple(dim)+(1,)) # (Matlab: a N1xN2 array is also N1xN2x1)
   Fp=TF(p)

   if len(dim)==2:
      H = np.zeros(tuple(dim[0:2])+(1,3))
   else:
      H = np.zeros(tuple(dim[0:3])+(3,))

   # Hessian component notation : 11 22 12 (X and Y derivatives only, i.e. 2D)
   H[:,:,:,0] = ITF(-(Grid.K1*Grid.K1)*Fp)
   H[:,:,:,1] = ITF(-(Grid.K2*Grid.K2)*Fp)
   H[:,:,:,2] = ITF(-(Grid.K1*Grid.K2)*Fp)

   return H
