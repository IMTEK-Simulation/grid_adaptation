# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute gradient operator (non-symmetric part in the elastic case)

import numpy as np
from TF import TF
from ITF import ITF

def grad_nonsym(u,Grid):

   dim = np.shape(u)
   if len(dim)==2: u = np.reshape(u,tuple(dim)+(1,)) # (Matlab: a N1xN2 array is also N1xN2x1)

   if (len(dim)==2)or(len(dim)==3): # Conductivity case

      if len(dim)==2:
         e = np.zeros(tuple(dim[0:2])+(1,3))
      else:
         e = np.zeros(tuple(dim[0:3])+(3,))

      Fu = TF(u)
      e[:,:,:,0] = ITF(1j*Grid.K1*Fu)
      e[:,:,:,1] = ITF(1j*Grid.K2*Fu)
      e[:,:,:,2] = ITF(1j*Grid.K3*Fu)

   else: # Elasticity case: non-symmetric gradient

      e = np.zeros(tuple(dim[0:3])+(3,3))
      Fu1 = TF(u[:,:,:,0]); Fu2 = TF(u[:,:,:,1]); Fu3 = TF(u[:,:,:,2])

      e[:,:,:,0,0] = ITF(1j*Grid.K1*Fu1); e[:,:,:,0,1] = ITF(1j*Grid.K2*Fu1); e[:,:,:,0,2] = ITF(1j*Grid.K3*Fu1)
      e[:,:,:,1,0] = ITF(1j*Grid.K1*Fu2); e[:,:,:,1,1] = ITF(1j*Grid.K2*Fu2); e[:,:,:,1,2] = ITF(1j*Grid.K3*Fu2)
      e[:,:,:,2,0] = ITF(1j*Grid.K1*Fu3); e[:,:,:,2,1] = ITF(1j*Grid.K2*Fu3); e[:,:,:,2,2] = ITF(1j*Grid.K3*Fu3)

   return e
