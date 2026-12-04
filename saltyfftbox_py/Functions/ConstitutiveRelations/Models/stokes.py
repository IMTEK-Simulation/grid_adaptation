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
#  e : strain, symetric matrix in Voigt format [e11,e22,e33,e12,e13,e23] (no 2 nor sqrt(2))
#
# @output
#  s : stress, symetric matrix in Voigt format [e11,e22,e33,e12,e13,e23] (no 2 nor sqrt(2))

# Rem: s is necessarily deviatoric

import numpy as np

def stokes(const_law,e):

   mu = const_law.mu

   dim = np.shape(e)
   s = np.zeros(dim)
   Tr = e[:,:,:,0] + e[:,:,:,1] + e[:,:,:,2]

   s[:,:,:,0] = (e[:,:,:,0]-1/3*Tr) * (2*mu)
   s[:,:,:,1] = (e[:,:,:,1]-1/3*Tr) * (2*mu)
   s[:,:,:,2] = (e[:,:,:,2]-1/3*Tr) * (2*mu)
#   s[:,:,:,0] = (e[:,:,:,0]) * (2*mu)
#   s[:,:,:,1] = (e[:,:,:,1]) * (2*mu)
#   s[:,:,:,2] = (e[:,:,:,2]) * (2*mu)
   s[:,:,:,3] = e[:,:,:,3]*(2*mu)
   s[:,:,:,4] = e[:,:,:,4]*(2*mu)
   s[:,:,:,5] = e[:,:,:,5]*(2*mu)
   return s
