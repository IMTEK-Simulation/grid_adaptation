# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Inverse Fourier Transform for tensors. # TODO: generalize usage of this

import numpy as np
from ITF import ITF

def ITF_mult(Fu):

   dim = np.shape(Fu)

   if len(dim) > 3: # Find tensor order
      dimex = dim[3:]
   else:
      dimex = (1,) # Scalar field

   dimex1 = int(np.prod(dimex)) # Flatten extra dimensions

   Fuflat = np.reshape(Fu,tuple(dim[0:3])+(dimex1,),order='F')
   u = np.zeros(tuple(dim[0:3])+(dimex1,))

   for i in range(dimex[0]):
      u[:,:,:,i] = ITF(Fuflat[:,:,:,i])

   u = np.reshape(u,dim,order='F') # Back to initial format
   return u
