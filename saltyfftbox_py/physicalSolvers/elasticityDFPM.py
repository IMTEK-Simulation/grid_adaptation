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
# Morphed mesh
# Dual approach

# @imput
 # gridM     : irregular grid dataset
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
 # waitB     : shall we display the waitbar? (here: progress printed in the console)

# @output
 # sigi    : stress variation
 # reslist : residual for each iteration

import numpy as np
from expand import expand
from virtual_dual_elasticity import virtual_dual_elasticity
from Delta0nonsym import Delta0nonsym
from symvectorform import symvectorform
from rprodF import rprodF

def elasticityDFPM( gridM, sigM, const_law, lambda0, mu0, Tol, nit, waitB ):

   Sig = expand(sigM,gridM) # Mean strain in tensor format

   # Initialisation
   SigC = np.zeros((gridM.N1,gridM.N2,gridM.N3,3,3))
   Epst = virtual_dual_elasticity(Sig,SigC,const_law,gridM)
   dS   = Delta0nonsym(lambda0,mu0,Epst,gridM)

   reslist = np.ones(nit+1)  # error.
   Res = (dS[:,:,:,0,0]**2 + dS[:,:,:,0,1]**2 + dS[:,:,:,0,2]**2 +
          dS[:,:,:,1,0]**2 + dS[:,:,:,1,1]**2 + dS[:,:,:,1,2]**2 +
          dS[:,:,:,2,0]**2 + dS[:,:,:,2,1]**2 + dS[:,:,:,2,2]**2)
   err = np.sqrt(np.sum(Res)/(gridM.nelems))
   reslist[0] = err
   err0 = err
   j=0

   # Rem: Matlab waitbars are replaced by console output

   while err/err0>Tol:
      j = j+1

      SigC = SigC - dS
      Epst = virtual_dual_elasticity(Sig,SigC,const_law,gridM)
      dS   = Delta0nonsym(lambda0,mu0,Epst,gridM)

      Res = (dS[:,:,:,0,0]**2 + dS[:,:,:,0,1]**2 + dS[:,:,:,0,2]**2 +
             dS[:,:,:,1,0]**2 + dS[:,:,:,1,1]**2 + dS[:,:,:,1,2]**2 +
             dS[:,:,:,2,0]**2 + dS[:,:,:,2,1]**2 + dS[:,:,:,2,2]**2)
      err = np.sqrt(np.sum(Res)/(gridM.nelems))
      reslist[j-1] = err

      if j>=nit: break # Stopping criterion on Iterations number. Never trust the residual.

      if waitB: # Display waitbars (console version)
         c = err/(err0); d = np.log10(c)/np.log10(Tol)
         print('Iteration: '+str(j)+'/'+str(nit)+' ; Relative residual: '+'%g' % (err/err0), end='\r')

   if waitB: print() # Delete waitbars

   reslist = reslist[0:j]
   sigi = symvectorform(rprodF(SigC,gridM.F))/gridM.J[...,None]
   return sigi,reslist
