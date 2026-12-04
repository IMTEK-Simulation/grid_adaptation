# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute conductivity constitutive relation
# @input:
#  c : conductivity map (scalar per pixel if isotropic and matrix (Voigt) per pixel else
#  e : gradient of potential
#
# @output:
#  s : pixel-wise equal to s=c*e (scalar or matrix product depending on format)

import numpy as np

def conductivity(const_law,e):

   c = const_law.k # Extract conductivity

   dim = np.shape(c)

   if len(dim)<=3: # isotropic case: c is a scalar (Matlab: length(dim)==2 or 3)
      s=np.expand_dims(c,-1)*e
   else: # anisotropic case: c is a matrix with component c11 c22 c12 (so only 2D here)
      s=np.zeros(tuple(dim[0:3])+(3,))
      s[:,:,:,0] = c[:,:,:,0]*e[:,:,:,0] + c[:,:,:,2]*e[:,:,:,1]
      s[:,:,:,1] = c[:,:,:,2]*e[:,:,:,0] + c[:,:,:,1]*e[:,:,:,1]

   return s
