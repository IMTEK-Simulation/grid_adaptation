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
# Morphed mesh
# Dual approach
# Note: it's not preconditionned CG as the preconditionner is applied directly to the matrix
# Note: its actually just a wrapper for `elasticityCG_internal`

# @imput
 # gridM     : morphed grid dataset
  # K1,K2,K2             : Frequencies
  # Ind1_0,Ind2_0,Ind3_0 : Zero frequency indices (to put to zero)
  # N1, N2, N3           : dimensions
  # nelems               : nb of elements (shortcut for N1*N2*N3)
  # F                    : Transformation matrix (the mesh is morphed)
  # J                    : Transformation Jacobian
 # sigM      : Mean stress tensor to impose (in Voigt notation)
 # const_law : Constitutive law structure
  # lambda : Lame coefficient (tensor because its inhomogeneous)
  # mu     : Lame coefficient
  # funct  : Function to evaluate constitutive law
 # lambda0   : Virtual material coefficient (preconditionner)
 # mu0       : idem.
 # Tol       : stopping criterion
 # nit       : maximal number of iterations (alternative stopping criterion)
 # waitB     : shall we display the waitbar?

# @output
 # sigi    : stress (differential)
 # reslist : residual for each iteration

import numpy as np
from expand import expand
from virtual_dual_elasticity import virtual_dual_elasticity
from Delta0nonsym import Delta0nonsym
from symvectorform import symvectorform
from rprodF import rprodF
from elasticityDCGM_internal import elasticityDCGM_internal

def elasticityDCGM( gridM, sigM, const_law, lambda0, mu0, Tol, nit, waitB ):

   Sig = expand(sigM,gridM) # Mean strain in tensor format

   ZeroFulGrad = np.zeros((gridM.N1,gridM.N2,gridM.N3,3,3))
   Sig = virtual_dual_elasticity(Sig,ZeroFulGrad,const_law,gridM)  #
   Rhs = -Delta0nonsym(lambda0,mu0,Sig,gridM)    # RHS

   del Sig, ZeroFulGrad

   SigC,reslist = elasticityDCGM_internal( gridM, Rhs, const_law, lambda0, mu0, Tol, nit, waitB )

   sigi = symvectorform(rprodF(SigC,gridM.F))/gridM.J[...,None]
   return sigi,reslist
