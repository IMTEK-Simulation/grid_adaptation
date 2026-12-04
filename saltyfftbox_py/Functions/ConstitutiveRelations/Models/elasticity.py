# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Elastic constitutive relation
# @input
#  const_law : lambda and mu, Lam\'e coefficients (lambda is stored as lambda_ since lambda is a Python keyword)
#  e : strain, symetric matrix in Voigt format [e11,e22,e33,e12,e13,e23] (no 2 nor sqrt(2))
#
# @output
#  s : stress, symetric matrix in Voigt format [e11,e22,e33,e12,e13,e23] (no 2 nor sqrt(2))

import numpy as np

def elasticity(const_law,e):
   l = const_law.lambda_
   m = const_law.mu

   dim = np.shape(e)
   s = np.zeros(dim)
   Tr = e[:,:,:,0] + e[:,:,:,1] + e[:,:,:,2]

   s[:,:,:,0] = l*Tr + 2*m*e[:,:,:,0]
   s[:,:,:,1] = l*Tr + 2*m*e[:,:,:,1]
   s[:,:,:,2] = l*Tr + 2*m*e[:,:,:,2]
   s[:,:,:,3] = 2*m*e[:,:,:,3]
   s[:,:,:,4] = 2*m*e[:,:,:,4]
   s[:,:,:,5] = 2*m*e[:,:,:,5]
   return s
