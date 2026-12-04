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

# TODO: for some weird reason, this converges properly with the euclidean dot product. WHY?

# @imput
 # grid0     : regular grid dataset
  # K1,K2,K2             : Frequencies
  # Ind1_0,Ind2_0,Ind3_0 : Zero frequency indices (to put to zero)
  # N1, N2, N3           : dimensions
  # nelems               : nb of elements (shortcut for N1*N2*N3)
 # epsM      : Mean strain tensor to impose (in Voigt notation)
 # const_law : Constitutive law structure
  # lambda : Lame coefficient (tensor because its inhomogeneous)
  # mu     : Lame coefficient
  # funct  : Function to evaluate constitutive law
 # lambda0   : Virtual material coefficient (preconditionner)
 # mu0       : idem.
 # Tol       : stopping criterion
 # nit       : maximal number of iterations (alternative stopping criterion)
 # waitB     : shall we display the waitbar? (here: progress printed in the console)

# @output
 # sigi    : stress
 # reslist : residual for each iteration

import numpy as np
from Delta0 import Delta0

def elasticityDCG_internal( grid0, Rhs, const_law, lambda0, mu0, Tol, nit, waitB ):

   # The goal is now to find sigi such that Delta0(elasticity(sigi))=Rhs

   sigi = np.zeros(np.shape(Rhs))  # Initial guess
   reslist = np.ones(nit+1)  # error

   j=0

   # Residual and first direction
   r = Rhs; del Rhs
   rtr = np.sum(r**2 ) # TODO: use the energetic dot product
   rtr0 = rtr
   reslist[0] = rtr0/(grid0.nelems)

   p = r # No preconditionner

   # Rem: Matlab waitbars are replaced by console output

   while rtr/rtr0 > Tol:
      j = j+1

      Epst = const_law.funct(const_law,p)
      q = Delta0(lambda0,mu0,Epst,grid0) # q=Ap

      ptq = np.sum( p*q ) # TODO: use the energetic dot product
      alpha = rtr/ptq
      sigi = sigi + alpha*p
      r    = r - alpha*q

      rtrold = rtr
      rtr = np.sum(r**2 ) # TODO: use the energetic dot product
      reslist[j-1] = rtr/(grid0.nelems)

      if j>=nit: break # Stopping criterion on Iterations number. Never trust the residual.

      # Next direction
      beta = rtr/rtrold
      p = r + beta*p

      if waitB: # Display waitbars (console version)
         c = rtr/rtr0; d = np.log10(c)/np.log10(Tol)
         print('Iteration: '+str(j)+'/'+str(nit)+' ; Relative residual: '+'%g' % (rtr/rtr0), end='\r')

   if waitB: print() # Delete waitbars

   reslist = reslist[0:j]
   return sigi,reslist
