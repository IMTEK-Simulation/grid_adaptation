# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute (fully symmetric) Delta0 Green's operator
# Dual Green operator for elasticity (or theoretically conductivity by extension except its not implemented right now)
# Here e is a full (nonsymmetric) gradient, and s is also nonsymmetric

from types import SimpleNamespace
from elasticity import elasticity
from tensorform import tensorform
from symvectorform import symvectorform
from grad_nonsym import grad_nonsym
from INVdivC0grad import INVdivC0grad
from div import div
from expand import expand
from average import average

def Delta0nonsym(l0,m0,e,Grid):

   # Create a constitutive law for elasticity. TODO: find a more elegant way...
   const_law = SimpleNamespace()
   const_law.lambda_ = l0; const_law.mu = m0

   He = tensorform(elasticity(const_law,symvectorform(e))) # TODO: it seems to work.. but why?
   et = e - grad_nonsym(INVdivC0grad(l0,m0,div(He,Grid),Grid),Grid)
   s = tensorform(elasticity(const_law,symvectorform(et))) # TODO: it seems to work.. but why?
   s  = s - expand(average(s),Grid) # Substract average.
   return s
