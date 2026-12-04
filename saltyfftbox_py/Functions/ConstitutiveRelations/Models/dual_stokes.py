# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Stokes constitutive relation
# @input
#  const_law : mu, shear coefficient
#  s : stress, symetric matrix in Voigt format [e11,e22,e33,e12,e13,e23] (no 2 nor sqrt(2))
#
# @output
#  e : strain, symetric matrix in Voigt format [e11,e22,e33,e12,e13,e23] (no 2 nor sqrt(2))

# Rem: e is necessarily deviatoric

import numpy as np

def dual_stokes(const_law,s):

   mu = const_law.mu

   dim = np.shape(s)
   e = np.zeros(dim)
   Tr = s[:,:,:,0] + s[:,:,:,1] + s[:,:,:,2]

   e[:,:,:,0] = (s[:,:,:,0]-1/3*Tr) / (2*mu)
   e[:,:,:,1] = (s[:,:,:,1]-1/3*Tr) / (2*mu)
   e[:,:,:,2] = (s[:,:,:,2]-1/3*Tr) / (2*mu)
   e[:,:,:,3] = s[:,:,:,3]/(2*mu)
   e[:,:,:,4] = s[:,:,:,4]/(2*mu)
   e[:,:,:,5] = s[:,:,:,5]/(2*mu)
   return e
