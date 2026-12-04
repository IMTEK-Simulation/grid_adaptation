# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute virtual elasto-plastic behavior : perfect plasticity with radial return

from symvectorform import symvectorform
from rprodFinv import rprodFinv
from rprodF import rprodF
from tensorform import tensorform
from elastoplasticity import elastoplasticity

def virtualelastoplasticity(l,m,y,En,Gn,Snm1,Enm1,Gnm1,pnm1,Grid):

   # At time t_n :
   # En is the applied loading (symmetric strain in vector form of length 6 locally)
   # Gn is a full-gradient term (in tensor form 3x3 locally)

   # Snm1 is non-symmetric stress at time t_{n-1} (in tensor form 3x3 locally)

   epsn = En+symvectorform(rprodFinv(Gn,Grid.F,Grid.J))  # Symmetrized total strain at t_n
   epsnm1 = Enm1+symvectorform(rprodFinv(Gnm1,Grid.F,Grid.J))  # at t_{n-1}
   signm1 = symvectorform(rprodF(Snm1,Grid.F)/Grid.J[...,None,None]) # Symmetrized "true" stress

   CtArg,pn = elastoplasticity(l,m,y,epsn,signm1,epsnm1,pnm1)

   # Output tensor is 3x3 locally
   St = Grid.J[...,None,None]*rprodFinv(tensorform(CtArg),Grid.F,Grid.J) # here we use that F is symmetric, hence F^-T=F^-1
   return St,pn
