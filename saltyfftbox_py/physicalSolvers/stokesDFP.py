# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# This function solves a 3D Stokes problem with:
# Fixed-Point method
# Regular mesh
# Dual approach, from Monchiet, V., Bonnet, G., & Lauriat, G. (2009). A FFT-based method to compute the permeability induced by a Stokes slip flow through a porous medium. Comptes Rendus Mécanique, 337(4), 192-197.
# Except I need to adapt the reaction forces to make the velocity in solid phase effectively zero

# @imput
 # grid0     : regular grid dataset
  # K1,K2,K2             : Frequencies
  # Ind1_0,Ind2_0,Ind3_0 : Zero frequency indices (to put to zero)
  # N1, N2, N3           : dimensions
  # nelems               : nb of elements (shortcut for N1*N2*N3)
 # GradP      : Mean pressure gradient to impose
 # const_law  : Dual Constitutive law structure
  # mu     : Lame coefficient
  # funct  : Function to evaluate constitutive law
 # mu0        : Virtual material coefficient (preconditionner)
 # mask       : indices of obstacle pixels (where velocity is supposed to be zero). 0-based (column-major) indices in Python
 # Tol        : stopping criterion
 # niter      : maximal number of iterations (alternative stopping criterion)
 # waitB      : shall we display the waitbar? (here: progress printed in the console)

# @output
 # sigi    : additionnal stress
 # Sig     : base stress, that equilibrates GradP
 # gradp   : equilibrated volumic forces
 # reslist : residual for each iteration

import numpy as np
from grad import grad
from INVdivC0grad import INVdivC0grad
from Delta0Stokes import Delta0Stokes
from netForce import netForce

def stokesDFP( grid0, GradP, const_law, mu0, mask, Tol, niter, waitB ):

   GradP = np.ravel(GradP)

   balanceCoeff = max(max(grid0.N1,grid0.N2),grid0.N3) # Coefficient to blance volumic force and stress. TODO: be sure its allright

   nmask = np.max(np.shape(mask))
   fs = nmask/grid0.nelems # Volumic proportion of solid.
   ff = 1-fs # Volumic proportion of fluid.

   # Expand pressure gradient (reaction to imposed average pressure gradient)
   gradpx = -GradP[0] * np.ones(grid0.nelems)
   gradpy = -GradP[1] * np.ones(grid0.nelems)
   gradpz = -GradP[2] * np.ones(grid0.nelems)

   gradpx[mask] = GradP[0]*ff/fs #
   gradpy[mask] = GradP[1]*ff/fs # Average reaction forces in the solid
   gradpz[mask] = GradP[2]*ff/fs #

   gradp = np.zeros((grid0.N1,grid0.N2,grid0.N3,3))
   gradp[:,:,:,0] = np.reshape(gradpx,(grid0.N1,grid0.N2,grid0.N3),order='F')
   gradp[:,:,:,1] = np.reshape(gradpy,(grid0.N1,grid0.N2,grid0.N3),order='F')
   gradp[:,:,:,2] = np.reshape(gradpz,(grid0.N1,grid0.N2,grid0.N3),order='F')

   gradp0 = gradp.copy() # Store initial value

   Sig = 2*grad(INVdivC0grad(0,1,gradp,grid0),grid0) # Stress such that div(Sig) = gradp (its a bit hacky, but not too much if you develop the equations)

   # Initialisation
   sigi = np.zeros((grid0.N1,grid0.N2,grid0.N3,6))
   Epst = const_law.funct(const_law,Sig+sigi)  # True constitutive law
   dS,dF = Delta0Stokes(mu0,Epst,grid0)

   # Compute net reaction forces on the mask
   dFx = dF[:,:,:,0]; dFx = dFx.ravel(order='F')
   dFy = dF[:,:,:,1]; dFy = dFy.ravel(order='F')
   dFz = dF[:,:,:,2]; dFz = dFz.ravel(order='F')
   dFo = np.zeros((grid0.nelems,3))
   dFo[mask,0] = dFx[mask]; dFo[mask,1] = dFy[mask]; dFo[mask,2] = dFz[mask]
   dFo = np.reshape(dFo,(grid0.N1,grid0.N2,grid0.N3,3),order='F')
   _,f0 = netForce( dFo, grid0, mask, True, False ) # Anihilate net forces (Zero torque is not necessary for periodicity reason)
   dFo = dFo + f0

   reslist = np.ones(niter+1)  # error.
   Res = (dS[:,:,:,0]**2 + dS[:,:,:,1]**2 + dS[:,:,:,2]**2 + 2*dS[:,:,:,3]**2 + 2*dS[:,:,:,4]**2 + 2*dS[:,:,:,5]**2 +
          balanceCoeff * (dFo[:,:,:,0]**2 + dFo[:,:,:,1]**2 + dFo[:,:,:,2]**2))
   err = np.sqrt(np.sum(Res)/(grid0.nelems))
   reslist[0] = err
   err0 = err
   j=0

   # Rem: Matlab waitbars are replaced by console output

   while err/err0>Tol:
      j = j+1

      gradp = gradp - .5*balanceCoeff*dFo
      sigi = sigi - .5*dS

      Sig = 2*grad(INVdivC0grad(0,1,gradp,grid0),grid0) # Stress such that div(Sig) = gradp

      Epst = const_law.funct(const_law,Sig+sigi)  # True constitutive law
      dS,dF = Delta0Stokes(mu0,Epst,grid0)

      # Compute net reaction forces on the mask
      dFx = dF[:,:,:,0]; dFx = dFx.ravel(order='F')
      dFy = dF[:,:,:,1]; dFy = dFy.ravel(order='F')
      dFz = dF[:,:,:,2]; dFz = dFz.ravel(order='F')
      dFo = np.zeros((grid0.nelems,3))
      dFo[mask,0] = dFx[mask]; dFo[mask,1] = dFy[mask]; dFo[mask,2] = dFz[mask]
      dFo = np.reshape(dFo,(grid0.N1,grid0.N2,grid0.N3,3),order='F')
      _,f0 = netForce( dFo, grid0, mask, True, False ) # Anihilate net forces (Zero torque is not necessary for periodicity reason)
      dFo = dFo + f0

      Res = (dS[:,:,:,0]**2 + dS[:,:,:,1]**2 + dS[:,:,:,2]**2 + 2*dS[:,:,:,3]**2 + 2*dS[:,:,:,4]**2 + 2*dS[:,:,:,5]**2 +
             balanceCoeff * (dFo[:,:,:,0]**2 + dFo[:,:,:,1]**2 + dFo[:,:,:,2]**2))
      err = np.sqrt(np.sum(Res)/(grid0.nelems))
      reslist[j] = err

      if j>=niter: break # Stopping criterion on Iterations number. Never trust the residual.

      if waitB: # Display waitbars (console version)
         c = err/(err0); d = np.log10(c)/np.log10(Tol)
         print('Iteration: '+str(j)+'/'+str(niter)+' ; Relative residual: '+'%g' % (err/err0), end='\r')

   if waitB: print() # Delete waitbars

   reslist = reslist[0:j+1]

   return sigi, Sig, gradp, reslist
