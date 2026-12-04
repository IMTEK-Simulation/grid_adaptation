# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Fourier Transform for tensors. # TODO: generalize usage of this

import numpy as np
from TF import TF

def TF_mult(u):

   dim = np.shape(u)

   if len(dim) < 3: # Just a matrix
      dim = tuple(dim)+(1,)

   if len(dim) > 3: # Find tensor order
      dimex = dim[3:]
   else:
      dimex = (1,) # Scalar field

   dimex1 = int(np.prod(dimex)) # Flatten extra dimensions

   uflat = np.reshape(u,tuple(dim[0:3])+(dimex1,),order='F')
   Fu = np.zeros(tuple(dim[0:3])+(dimex1,),dtype=complex)

   for i in range(dimex[0]):
      Fu[:,:,:,i] = TF(uflat[:,:,:,i])

   Fu = np.reshape(Fu,dim,order='F') # Back to initial format
   return Fu
