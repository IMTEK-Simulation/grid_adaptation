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
# Dual Green operator for stokes

# It solves :
# ep = dual_stokes(s) + e
# ep = grad(u)
# div(s) = 0
# here tr(s) is not 0. This means the corrective stress has a pressure part in it.

# Returns also uout, the resulting velocity field.
# Reaction forces are added during optimization to make that equal to zero on the obstacles.

from types import SimpleNamespace
from elasticity import elasticity
from tensorform import tensorform
from symvectorform import symvectorform
from grad_nonsym import grad_nonsym
from INVdivC0grad import INVdivC0grad
from div import div
from uFromGrad import uFromGrad

def Delta0Stokesnonsym(m0,e,Grid): # TODO: this stuff might not work as expected and needs DEBUG

   # Create a constitutive law for stokes. TODO: find a more elegant way... especially the lambda=0 is UGLY
   const_law = SimpleNamespace()
   const_law.mu = m0; const_law.lambda_ = 0.

   He = tensorform(elasticity(const_law,symvectorform(e)))
   et = e - grad_nonsym(INVdivC0grad(0,m0,div(He,Grid),Grid),Grid)
   s  = tensorform(elasticity(const_law,symvectorform(et)))

   #uout = -uFromEpsilon(symvectorform(e),Grid) # Compute displacement. TODO: does it work?
   #es = symvectorform(rprodFinv(e,Grid.F,Grid.J)) # TODO: does it work?
   #uout = -uFromEpsilon(es,Grid)
   uout = -uFromGrad(e,Grid) # Compute displacement.
   return s,uout
