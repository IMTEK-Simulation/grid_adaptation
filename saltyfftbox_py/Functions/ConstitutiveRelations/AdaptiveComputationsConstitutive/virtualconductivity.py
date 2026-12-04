# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute virtual flux vector in the case where original material is
# isotropic

# E is the applied loading (gradient of length 3 locally)
# G is the gradient

from lprodFinv import lprodFinv

def virtualconductivity(E,G,const_law,Grid):

   Arg = E + lprodFinv(G,Grid.F,Grid.J)
   CtArg = const_law.funct(const_law,Arg)

   # Output tensor is 3x3 locally
   St = Grid.J[...,None]*lprodFinv(CtArg,Grid.F,Grid.J) # here we use that F is symmetric, hence F^-T=F^-1
   return St
