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

# @imput
 # gridM     : irregular grid dataset
  # K1,K2,K2             : Frequencies
  # Ind1_0,Ind2_0,Ind3_0 : Zero frequency indices (to put to zero)
  # N1, N2, N3           : dimensions
  # nelems               : nb of elements (shortcut for N1*N2*N3)
  # F                    : Transformation matrix (the mesh is morphed)
  # J                    : Transformation Jacobian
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
 # epsi    : strain
 # reslist : residual for each iteration

import numpy as np
from expand import expand
from div import div
from Gamma0nonsym import Gamma0nonsym
from virtualelasticity import virtualelasticity
from symvectorform import symvectorform
from rprodFinv import rprodFinv

def elasticityFPM( gridM, epsM, const_law, lambda0, mu0, Tol, nit, waitB ):

   Eps = expand(epsM,gridM) # Mean strain in tensor format

   # Initialisation
   GradUC = np.zeros((gridM.N1,gridM.N2,gridM.N3,3,3))
   Sigt = virtualelasticity(Eps,GradUC,const_law,gridM)

   reslist = np.ones(nit+1)  # error
   Equil = div(Sigt,gridM) # RHS
   NormEquil = Equil[:,:,:,0]**2 + Equil[:,:,:,1]**2 + Equil[:,:,:,2]**2
   err = np.sqrt(np.sum(NormEquil)/(gridM.nelems))
   reslist[0] = err
   err0 = err
   j=0

   # Rem: Matlab waitbars are replaced by console output

   while err/err0>Tol:
      j = j+1

      GradUC = GradUC-Gamma0nonsym(lambda0,mu0,Sigt,gridM)
      Sigt = virtualelasticity(Eps,GradUC,const_law,gridM)

      Equil = div(Sigt,gridM)
      NormEquil = Equil[:,:,:,0]**2 + Equil[:,:,:,1]**2 + Equil[:,:,:,2]**2
      err = np.sqrt(np.sum(NormEquil)/(gridM.nelems))
      reslist[j-1] = err

      if j>=nit: break # Stopping criterion on Iterations number. Never trust the residual.

      if waitB: # Display waitbars (console version)
         c = err/(err0); d = np.log10(c)/np.log10(Tol)
         print('Iteration: '+str(j)+'/'+str(nit)+' ; Relative residual: '+'%g' % (err/err0), end='\r')

   if waitB: print() # Delete waitbars

   reslist = reslist[0:j]
   epsi = symvectorform(rprodFinv(GradUC,gridM.F,gridM.J))
   return epsi,reslist
