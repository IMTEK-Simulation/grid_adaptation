# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Compute virtual stress tensor in the case where original material is
# isotropic

# E is the applied loading (symmetric strain in vector form of length 6 locally)
# G is a full-gradient term (in tensor form 3x3 locally)

from symvectorform import symvectorform
from rprodFinv import rprodFinv
from tensorform import tensorform

def virtualelastodamage_nonlocal(const_law,En,Gn,Hpnm1,Grid,dnm1,cpt_secant=False):

   # Symmetrization of the arguments
   epsn = En + symvectorform(rprodFinv(Gn,Grid.F,Grid.J))

   # Call vanilla elastodamage
   CtArg,Hpn,dtn,secant_law = const_law.funct(const_law,epsn,Hpnm1,Grid,dnm1,cpt_secant)

   # Output tensor is 3x3 locally
   Stn = Grid.J[...,None,None]*rprodFinv(tensorform(CtArg),Grid.F,Grid.J) # here we use that F is symmetric, hence F^-T=F^-1
   return Stn,Hpn,dtn,secant_law
