# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Elastic constitutive relation, using pixel-wise Hooke tensor
# @input
#  const_law : stiffMat : Hooke tensor
#  e : strain, symetric matrix in Voigt format [e11,e22,e33,e12,e13,e23] (no 2 nor sqrt(2))
#
# @output
#  s : stress, symetric matrix in Voigt format [e11,e22,e33,e12,e13,e23] (no 2 nor sqrt(2))

# TODO: handle symmetry of stiffMat?

import numpy as np

def elasticity_H(const_law,e):
   stiffMat = const_law.stiffMat

   dim = np.shape(e)
   s = np.zeros(dim)

   for i in range(6):
      for j in range(6):
         s[:,:,:,i] = s[:,:,:,i] + stiffMat[:,:,:,i,j]*e[:,:,:,j]
   return s
