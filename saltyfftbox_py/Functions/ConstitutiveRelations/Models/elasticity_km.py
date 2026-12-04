# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Elastic constitutive relation. Except the parameters are kappa (compressibility) and mu
# @input
#  const_law : kappa and mu, compressibility and shear oceff
#  e : strain, symetric matrix in Voigt format [e11,e22,e33,e12,e13,e23] (no 2 nor sqrt(2))
#
# @output
#  s : stress, symetric matrix in Voigt format [e11,e22,e33,e12,e13,e23] (no 2 nor sqrt(2))

import numpy as np
from trace import trace
from dev import dev

def elasticity_km(const_law,e):
   K = const_law.kappa
   m = const_law.mu

   dim = np.shape(e)
   s = np.zeros(dim)

   Treps = trace(e)
   ed    = dev(e)   # Strain deviator

   sd = np.expand_dims(2*m,-1)*ed # Deviatoric stress
   sh = K*Treps # Hydrostatic stress. Damage influences traction (and shear) but not compression

   # Populate total stress
   s[:,:,:,0] = sh; s[:,:,:,1] = sh; s[:,:,:,2] = sh # Hydrostatic
   s = s + sd  # Deviatoric
   return s
