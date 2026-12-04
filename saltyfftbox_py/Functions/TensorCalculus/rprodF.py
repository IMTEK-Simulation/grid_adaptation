# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Right product of a tensor, 3x3 locally, with F (symmetric tensor in Voigt format)

import numpy as np

def rprodF(S,F):

   tens = np.zeros(np.shape(S))

   if np.shape(F)[3] == 3: # 2D

      # tens is not necessarily symmetric
      # tens=[11 12 13 ; 21 22 23 ; 31 32 33 ]
      # F=[11 22 12] but we must add the contribution of F33=1 ! ! !
      # Here specific to 2D case: the terms 13, 23 and 33 are zero as F does not
      # depend on 3rd component

      # Virtual fields
      tens[:,:,:,0,0] = S[:,:,:,0,0]*F[:,:,:,0]+S[:,:,:,0,1]*F[:,:,:,2]
      tens[:,:,:,0,1] = S[:,:,:,0,0]*F[:,:,:,2]+S[:,:,:,0,1]*F[:,:,:,1]
      tens[:,:,:,0,2] = S[:,:,:,0,2]
      tens[:,:,:,1,0] = S[:,:,:,1,0]*F[:,:,:,0]+S[:,:,:,1,1]*F[:,:,:,2]
      tens[:,:,:,1,1] = S[:,:,:,1,0]*F[:,:,:,2]+S[:,:,:,1,1]*F[:,:,:,1]
      tens[:,:,:,1,2] = S[:,:,:,1,2]
      tens[:,:,:,2,0] = S[:,:,:,2,0]*F[:,:,:,0]+S[:,:,:,2,1]*F[:,:,:,2]
      tens[:,:,:,2,1] = S[:,:,:,2,0]*F[:,:,:,2]+S[:,:,:,2,1]*F[:,:,:,1]
      tens[:,:,:,2,2] = S[:,:,:,2,2]

   else: # size(F,4) == 6 #TODO: maybe, defend against other values...

      # F = [11 22 33 12 13 23]

      tens[:,:,:,0,0] = S[:,:,:,0,0]*F[:,:,:,0] + S[:,:,:,0,1]*F[:,:,:,3] + S[:,:,:,0,2]*F[:,:,:,4]
      tens[:,:,:,0,1] = S[:,:,:,0,0]*F[:,:,:,3] + S[:,:,:,0,1]*F[:,:,:,1] + S[:,:,:,0,2]*F[:,:,:,5]
      tens[:,:,:,0,2] = S[:,:,:,0,0]*F[:,:,:,4] + S[:,:,:,0,1]*F[:,:,:,5] + S[:,:,:,0,2]*F[:,:,:,2]
      tens[:,:,:,1,0] = S[:,:,:,1,0]*F[:,:,:,0] + S[:,:,:,1,1]*F[:,:,:,3] + S[:,:,:,1,2]*F[:,:,:,4]
      tens[:,:,:,1,1] = S[:,:,:,1,0]*F[:,:,:,3] + S[:,:,:,1,1]*F[:,:,:,1] + S[:,:,:,1,2]*F[:,:,:,5]
      tens[:,:,:,1,2] = S[:,:,:,1,0]*F[:,:,:,4] + S[:,:,:,1,1]*F[:,:,:,5] + S[:,:,:,1,2]*F[:,:,:,2]
      tens[:,:,:,2,0] = S[:,:,:,2,0]*F[:,:,:,0] + S[:,:,:,2,1]*F[:,:,:,3] + S[:,:,:,2,2]*F[:,:,:,4]
      tens[:,:,:,2,1] = S[:,:,:,2,0]*F[:,:,:,3] + S[:,:,:,2,1]*F[:,:,:,1] + S[:,:,:,2,2]*F[:,:,:,5]
      tens[:,:,:,2,2] = S[:,:,:,2,0]*F[:,:,:,4] + S[:,:,:,2,1]*F[:,:,:,5] + S[:,:,:,2,2]*F[:,:,:,2]

   return tens
