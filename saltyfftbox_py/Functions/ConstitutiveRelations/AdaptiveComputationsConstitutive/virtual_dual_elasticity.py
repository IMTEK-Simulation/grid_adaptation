# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute virtual strain tensor

# S is the applied loading (symmetric strain in vector form of length 6 locally)
# G is a nonsymmetric stress term (in tensor form 3x3 locally)

from symvectorform import symvectorform
from rprodF import rprodF
from tensorform import tensorform

def virtual_dual_elasticity(S,G,const_law,Grid):

   Arg = S + symvectorform(rprodF(G,Grid.F))/Grid.J[...,None]
   CtArg = const_law.funct(const_law,Arg)

   # Output tensor is 3x3 locally
   Et = rprodF(tensorform(CtArg),Grid.F) #
   return Et
