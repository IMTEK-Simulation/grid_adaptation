# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Right product of a tensor, 3x3 locally, with F^-1

# @input
#  G : pixel-wise matrix to multiply
#  F : pixel-wise matrix in Voigt notation (2D or 3D)
#  J : pixel-wise determinant of F
#
# @output
#  tens : G*F^{-1}

import numpy as np

def rprodFinv(G,F,J):

   tens = np.zeros(np.shape(G))

   if np.shape(F)[3] == 3: # 2D

      # tens is not necessarily symmetric
      # tens=[11 12 13 ; 21 22 23 ; 31 32 33 ]
      # F=[11 22 12] but we must add the contribution of F33=1 ! ! !
      # Here specific to 2D case: the terms 13, 23 and 33 are zero as F does not
      # depend on 3rd component

      # Virtual fields
      tens[:,:,:,0,0] = (G[:,:,:,0,0]*F[:,:,:,1]-G[:,:,:,0,1]*F[:,:,:,2])/J[:,:,:]
      tens[:,:,:,0,1] = (-G[:,:,:,0,0]*F[:,:,:,2]+G[:,:,:,0,1]*F[:,:,:,0])/J[:,:,:]
      tens[:,:,:,0,2] = G[:,:,:,0,2]
      tens[:,:,:,1,0] = (G[:,:,:,1,0]*F[:,:,:,1]-G[:,:,:,1,1]*F[:,:,:,2])/J[:,:,:]
      tens[:,:,:,1,1] = (-G[:,:,:,1,0]*F[:,:,:,2]+G[:,:,:,1,1]*F[:,:,:,0])/J[:,:,:]
      tens[:,:,:,1,2] = G[:,:,:,1,2]
      tens[:,:,:,2,0] = (G[:,:,:,2,0]*F[:,:,:,1]-G[:,:,:,2,1]*F[:,:,:,2])/J[:,:,:]
      tens[:,:,:,2,1] = (-G[:,:,:,2,0]*F[:,:,:,2]+G[:,:,:,2,1]*F[:,:,:,0])/J[:,:,:]
      tens[:,:,:,2,2] = G[:,:,:,2,2]

   else: # size(F,4) == 6. TODO: maybe, defend against other values...

      # First step: compute Finv (the inverse of F) through the comatrix: F^{-1} = Com(F)^T/J. In our case, F is symmetric
      Finv = np.zeros(np.shape(F))
      Finv[:,:,:,0] =   (F[:,:,:,1]*F[:,:,:,2] - F[:,:,:,5]**2) / J
      Finv[:,:,:,1] =   (F[:,:,:,0]*F[:,:,:,2] - F[:,:,:,4]**2) / J
      Finv[:,:,:,2] =   (F[:,:,:,0]*F[:,:,:,1] - F[:,:,:,3]**2) / J
      Finv[:,:,:,3] = - (F[:,:,:,3]*F[:,:,:,2] - F[:,:,:,5]*F[:,:,:,4]) / J
      Finv[:,:,:,4] =   (F[:,:,:,3]*F[:,:,:,5] - F[:,:,:,1]*F[:,:,:,4]) / J
      Finv[:,:,:,5] = - (F[:,:,:,0]*F[:,:,:,5] - F[:,:,:,3]*F[:,:,:,4]) / J

      # Second step: apply it
      tens[:,:,:,0,0] = G[:,:,:,0,0]*Finv[:,:,:,0] + G[:,:,:,0,1]*Finv[:,:,:,3] + G[:,:,:,0,2]*Finv[:,:,:,4]
      tens[:,:,:,0,1] = G[:,:,:,0,0]*Finv[:,:,:,3] + G[:,:,:,0,1]*Finv[:,:,:,1] + G[:,:,:,0,2]*Finv[:,:,:,5]
      tens[:,:,:,0,2] = G[:,:,:,0,0]*Finv[:,:,:,4] + G[:,:,:,0,1]*Finv[:,:,:,5] + G[:,:,:,0,2]*Finv[:,:,:,2]
      tens[:,:,:,1,0] = G[:,:,:,1,0]*Finv[:,:,:,0] + G[:,:,:,1,1]*Finv[:,:,:,3] + G[:,:,:,1,2]*Finv[:,:,:,4]
      tens[:,:,:,1,1] = G[:,:,:,1,0]*Finv[:,:,:,3] + G[:,:,:,1,1]*Finv[:,:,:,1] + G[:,:,:,1,2]*Finv[:,:,:,5]
      tens[:,:,:,1,2] = G[:,:,:,1,0]*Finv[:,:,:,4] + G[:,:,:,1,1]*Finv[:,:,:,5] + G[:,:,:,1,2]*Finv[:,:,:,2]
      tens[:,:,:,2,0] = G[:,:,:,2,0]*Finv[:,:,:,0] + G[:,:,:,2,1]*Finv[:,:,:,3] + G[:,:,:,2,2]*Finv[:,:,:,4]
      tens[:,:,:,2,1] = G[:,:,:,2,0]*Finv[:,:,:,3] + G[:,:,:,2,1]*Finv[:,:,:,1] + G[:,:,:,2,2]*Finv[:,:,:,5]
      tens[:,:,:,2,2] = G[:,:,:,2,0]*Finv[:,:,:,4] + G[:,:,:,2,1]*Finv[:,:,:,5] + G[:,:,:,2,2]*Finv[:,:,:,2]

   return tens
