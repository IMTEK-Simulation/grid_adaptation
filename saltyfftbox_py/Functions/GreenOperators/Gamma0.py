# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute (fully symmetric) Gamma0 Green's operator
# Primal Green operator for elasticity (or conductivity by extension)

from grad import grad
from INVdivC0grad import INVdivC0grad
from div import div

def Gamma0(l0,m0,s,Grid):
   e = grad(INVdivC0grad(l0,m0,div(s,Grid),Grid),Grid)
   return e
