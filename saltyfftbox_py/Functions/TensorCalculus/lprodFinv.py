# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Left product of a vector, 3 locally, with F^-1

# @input
#  G : pixel-wise vector to multiply
#  F : pixel-wise matrix in Voigt notation (2D or 3D)
#  J : pixel-wise determinant of F
#
# @output
#  vect : F^{-1}*G

import numpy as np

def lprodFinv(G,F,J):

   vect = np.zeros(np.shape(G))

   if np.shape(F)[3] == 3: # 2D

      # F=[11 22 12] but we must add the contribution of F33=1 ! ! !
      # Here specific to 2D case: the terms 13, 23 and 33 are zero as F does not
      # depend on 3rd component

      # Virtual fields
      vect[:,:,:,0] = (G[:,:,:,0]*F[:,:,:,1]-G[:,:,:,1]*F[:,:,:,2])/J[:,:,:]
      vect[:,:,:,1] = (-G[:,:,:,0]*F[:,:,:,2]+G[:,:,:,1]*F[:,:,:,0])/J[:,:,:]
      vect[:,:,:,2] = G[:,:,:,2]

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
      vect[:,:,:,0] = G[:,:,:,0]*Finv[:,:,:,0] + G[:,:,:,1]*Finv[:,:,:,3] + G[:,:,:,2]*Finv[:,:,:,4]
      vect[:,:,:,1] = G[:,:,:,0]*Finv[:,:,:,3] + G[:,:,:,1]*Finv[:,:,:,1] + G[:,:,:,2]*Finv[:,:,:,5]
      vect[:,:,:,2] = G[:,:,:,0]*Finv[:,:,:,4] + G[:,:,:,1]*Finv[:,:,:,5] + G[:,:,:,2]*Finv[:,:,:,2]

   return vect
