# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute gradient operator (symmetric part in the elastic case)

import numpy as np
from TF import TF
from ITF import ITF

def grad(u,Grid):

   dim = np.shape(u)
   if len(dim)==2: u = np.reshape(u,tuple(dim)+(1,)) # (Matlab: a N1xN2 array is also N1xN2x1)

   if (len(dim)==2)or(len(dim)==3): # Conductivity case

      if len(dim)==2:
         e=np.zeros(tuple(dim[0:2])+(1,3))
      else:
         e=np.zeros(tuple(dim[0:3])+(3,))

      Fu = TF(u)
      e[:,:,:,0] = ITF(1j*Grid.K1*Fu)
      e[:,:,:,1] = ITF(1j*Grid.K2*Fu)
      e[:,:,:,2] = ITF(1j*Grid.K3*Fu)

   elif dim[3]==3: # Elasticity case: symmetric gradient

      e = np.zeros(tuple(dim[0:3])+(6,))
      Fu1 = TF(u[:,:,:,0]); Fu2=TF(u[:,:,:,1]); Fu3=TF(u[:,:,:,2])

      e[:,:,:,0] = ITF(1j*Grid.K1*Fu1)
      e[:,:,:,1] = ITF(1j*Grid.K2*Fu2)
      e[:,:,:,2] = ITF(1j*Grid.K3*Fu3)
      e[:,:,:,3] = ITF(1j*(Grid.K1*Fu2+Grid.K2*Fu1)/2)
      e[:,:,:,4] = ITF(1j*(Grid.K1*Fu3+Grid.K3*Fu1)/2)
      e[:,:,:,5] = ITF(1j*(Grid.K3*Fu2+Grid.K2*Fu3)/2)

   return e
