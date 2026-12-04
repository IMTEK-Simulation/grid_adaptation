# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute virtual non-linear elastic behavior: perfect plasticity
# (non incremental, infinitesimal strain-based model)

from symvectorform import symvectorform
from rprodFinv import rprodFinv
from tensorform import tensorform
from nonlinearelasticity import nonlinearelasticity

def virtualnonlinearelasticity(l,m,y,E,G,Grid):

   # E is the applied loading (symmetric strain in vector form of length 6 locally)
   # G is a full-gradient term (in tensor form 3x3 locally)

   Arg = E + symvectorform(rprodFinv(G,Grid.F,Grid.J))  # Symmetrized total strain
   CtArg = nonlinearelasticity(l,m,y,Arg)

   # Output tensor is 3x3 locally
   St = Grid.J[...,None,None]*rprodFinv(tensorform(CtArg),Grid.F,Grid.J) # here we use that F is symmetric, hence F^-T=F^-1

   return St
