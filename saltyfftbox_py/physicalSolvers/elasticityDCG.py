# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# This function solves a 3D elasticity problem with:
# Isotropic elasticity
# Conjugate Gradient method
# Regular mesh
# Dual approach
# Note: it's not preconditionned CG as the preconditionner is applied directly to the matrix
# Note: its actually just a wrapper for `elasticityCG_internal`

# @imput
 # grid0     : regular grid dataset
  # K1,K2,K2             : Frequencies
  # Ind1_0,Ind2_0,Ind3_0 : Zero frequency indices (to put to zero)
  # N1, N2, N3           : dimensions
  # nelems               : nb of elements (shortcut for N1*N2*N3)
 # sigM     : Mean stress tensor to impose (in Voigt notation)
 # const_law : Constitutive law structure (dual)
  # lambda : Lame coefficient (tensor because its inhomogeneous)
  # mu     : Lame coefficient
  # funct  : Function to evaluate constitutive law
 # lambda0   : Virtual material coefficient (preconditionner)
 # mu0       : idem.
 # Tol       : stopping criterion
 # nit       : maximal number of iterations (alternative stopping criterion)
 # waitB     : shall we display the waitbar?

# @output
 # sigi    : stress
 # reslist : residual for each iteration

from expand import expand
from Delta0 import Delta0
from elasticityDCG_internal import elasticityDCG_internal

def elasticityDCG( grid0, sigM, const_law, lambda0, mu0, Tol, nit, waitB ):

   Sig = expand(sigM,grid0) # Mean strain in tensor format
   Eps = const_law.funct(const_law,Sig) #
   Rhs = -Delta0(lambda0,mu0,Eps,grid0) # RHS. TODO: sign?
   del Eps, Sig
   sigi,reslist = elasticityDCG_internal( grid0, Rhs, const_law, lambda0, mu0, Tol, nit, waitB )

   return sigi,reslist
