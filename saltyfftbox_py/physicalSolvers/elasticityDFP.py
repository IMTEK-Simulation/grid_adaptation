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
# Fixed-Point method
# Regular mesh
# Dual approach

# @imput
 # grid0     : regular grid dataset
  # K1,K2,K2             : Frequencies
  # Ind1_0,Ind2_0,Ind3_0 : Zero frequency indices (to put to zero)
  # N1, N2, N3           : dimensions
  # nelems               : nb of elements (shortcut for N1*N2*N3)
 # sigM       : Mean stress tensor to impose (in Voigt notation)
 # const_law  : Dual Constitutive law structure
  # lambda : Lame coefficient (tensor because its inhomogeneous)
  # mu     : Lame coefficient
  # funct  : Function to evaluate constitutive law
 # lambda0    : Virtual material coefficient (preconditionner)
 # mu0        : idem.
 # Tol        : stopping criterion
 # nit        : maximal number of iterations (alternative stopping criterion)
 # waitB      : shall we display the waitbar? (here: progress printed in the console)

# @output
 # sigi    : stress
 # reslist : residual for each iteration

import numpy as np
from expand import expand
from Delta0 import Delta0

def elasticityDFP( grid0, sigM, const_law, lambda0, mu0, Tol, nit, waitB ):

   Sig = expand(sigM,grid0) # Mean strain in tensor format

   # Initialisation
   sigi = np.zeros((grid0.N1,grid0.N2,grid0.N3,6))
   Epst = const_law.funct(const_law,Sig+sigi)
   dS   = Delta0(lambda0,mu0,Epst,grid0)

   reslist = np.ones(nit+1)  # error.
   Res = dS[:,:,:,0]**2 + dS[:,:,:,1]**2 + dS[:,:,:,2]**2 + 2*dS[:,:,:,3]**2 + 2*dS[:,:,:,4]**2 + 2*dS[:,:,:,5]**2
   err = np.sqrt(np.sum(Res)/(grid0.nelems))
   reslist[0] = err
   err0 = err
   j=0

   # Rem: Matlab waitbars are replaced by console output

   while err/err0>Tol:
      j = j+1

      sigi = sigi - dS
      Epst = const_law.funct(const_law,Sig+sigi)
      dS   = Delta0(lambda0,mu0,Epst,grid0)

      Res = dS[:,:,:,0]**2 + dS[:,:,:,1]**2 + dS[:,:,:,2]**2 + 2*dS[:,:,:,3]**2 + 2*dS[:,:,:,4]**2 + 2*dS[:,:,:,5]**2
      err = np.sqrt(np.sum(Res)/(grid0.nelems))
      reslist[j-1] = err

      if j>=nit: break # Stopping criterion on Iterations number. Never trust the residual.

      if waitB: # Display waitbars (console version)
         c = err/(err0); d = np.log10(c)/np.log10(Tol)
         print('Iteration: '+str(j)+'/'+str(nit)+' ; Relative residual: '+'%g' % (err/err0), end='\r')

   if waitB: print() # Delete waitbars

   reslist = reslist[0:j]
   return sigi,reslist
