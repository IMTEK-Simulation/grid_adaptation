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
# (restarted) ORTHODIR method. TODO: or Conjugate Gradient: undrestand the symmetry of the system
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

def stokesDCG( grid0, GradP, const_law, mu0, mask, Tol, niter, waitB ):

   GradP = np.ravel(GradP)

   nrestart = 50 # Nb of iteration before restart. TODO: tune.
   balanceCoeff = max(max(grid0.N1,grid0.N2),grid0.N3) # Coefficient to blance volumic force and stress. TODO: be sure its allright

   nmask = np.max(np.shape(mask))
   fs = nmask/grid0.nelems # Volumic proportion of solid.
   ff = 1-fs # Volumic proportion of fluid.

   # Expand pressure gradient (reaction to imposed average pressure gradient)
   gradpx = GradP[0] * np.ones(grid0.nelems)
   gradpy = GradP[1] * np.ones(grid0.nelems)
   gradpz = GradP[2] * np.ones(grid0.nelems)

   gradpx[mask] = -GradP[0]*ff/fs #
   gradpy[mask] = -GradP[1]*ff/fs # Average reaction forces in the solid
   gradpz[mask] = -GradP[2]*ff/fs #

   gradpRHS = np.zeros((grid0.N1,grid0.N2,grid0.N3,3))
   gradpRHS[:,:,:,0] = np.reshape(gradpx,(grid0.N1,grid0.N2,grid0.N3),order='F')
   gradpRHS[:,:,:,1] = np.reshape(gradpy,(grid0.N1,grid0.N2,grid0.N3),order='F')
   gradpRHS[:,:,:,2] = np.reshape(gradpz,(grid0.N1,grid0.N2,grid0.N3),order='F')

   SigRHS = 2*grad(INVdivC0grad(0,1,gradpRHS,grid0),grid0) # Average stress

   # Initialisation
   sigi0  = np.zeros((grid0.N1,grid0.N2,grid0.N3,6))
   gradp0 = np.zeros((grid0.N1,grid0.N2,grid0.N3,3))
   x0 = np.concatenate((sigi0.ravel(order='F'),balanceCoeff*gradp0.ravel(order='F'))) # Initial value
   x  = x0

   # b - Ax0
   Sig0 = 2*grad(INVdivC0grad(0,1,gradp0,grid0),grid0)
   Epst = const_law.funct(const_law,SigRHS-(Sig0+sigi0))  # True constitutive law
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

   sizeS = np.size(dS)   #
   sizef = np.size(dFo)  # Get sizes

   # Initial residual
   r = np.concatenate((dS.ravel(order='F'),balanceCoeff*dFo.ravel(order='F')))
   rtr = np.sum(r**2) # TODO: is the dot product right?
   rtr0 = rtr
   reslist = np.ones(niter+1)
   reslist[0] = rtr0/(grid0.nelems)
   j=0

   p = r # No preconditionner

   pstore = []
   qstore = [] # This will contain all the search directions (list of columns)

   # Rem: Matlab waitbars are replaced by console output

   while rtr/rtr0 > Tol:
      j = j+1

      # Re-arrange data in p
      psigi = p[0:sizeS]
      psigi = np.reshape(psigi,(grid0.N1,grid0.N2,grid0.N3,6),order='F')
      pgrad = 1/balanceCoeff * p[sizeS:]
      pgrad = np.reshape(pgrad,(grid0.N1,grid0.N2,grid0.N3,3),order='F')

      Sig = 2*grad(INVdivC0grad(0,1,pgrad,grid0),grid0)

      Epst = const_law.funct(const_law,Sig+psigi)  # True constitutive law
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

      q = np.concatenate((dS.ravel(order='F'),balanceCoeff*dFo.ravel(order='F'))) # q = Ap

#      ptq = np.sum( p*q )
#      alpha = rtr/ptq

      #sbase = len(qstore) # Size of the Krylov basis
      if len(qstore) >= nrestart: # Restart computation
         pstore = []
         qstore = []

      for i in range(len(qstore)): # Re-orthogonalization
         beta = (np.sum(qstore[i]*q)/np.sum(qstore[i]*qstore[i]))
         p = p - beta * pstore[i]
         q = q - beta * qstore[i]
      pstore = pstore+[p]
      qstore = qstore+[q]

      alpha = np.sum(r*q)/( np.sum(q**2))

      x = x + alpha*p   # Increment solution vector
      r = r - alpha*q

      rtrold = rtr
      rtr = np.sum(r**2)
      reslist[j] = rtr/(grid0.nelems)

      if j>=niter: break # Stopping criterion on Iterations number. Never trust the residual.

      # Next direction
      p = r # (to be reorthogonalized at next iteration)
#      beta = rtr/rtrold
#      p = r + beta*p

      if waitB: # Display waitbars (console version)
         c = rtr/rtr0; d = np.log10(c)/np.log10(Tol)
         print('Iteration: '+str(j)+'/'+str(niter)+' ; Relative residual: '+'%g' % (rtr/rtr0), end='\r')

   if waitB: print() # Delete waitbars

   reslist = reslist[0:j+1]

   # Re-arrange data in x
   sigi  = x[0:sizeS]
   sigi  = np.reshape(sigi,(grid0.N1,grid0.N2,grid0.N3,6),order='F')
   gradp = 1/balanceCoeff * x[sizeS:]
   gradp = np.reshape(gradp,(grid0.N1,grid0.N2,grid0.N3,3),order='F') - gradpRHS # Reshape and add uniform gradient

   Sig = 2*grad(INVdivC0grad(0,1,gradp,grid0),grid0)

#   # DEBUG. Recompute Ax-b. TODO: remove.
#   #Sig = 2*grad(INVdivC0grad(0,1,gradp,grid0),grid0)

#   Epst = const_law.funct(const_law,Sig+sigi)  # SigRHS is contained in Sig here, due to gradpRHS being added to gradp above
#   dS,dF = Delta0Stokes(mu0,Epst,grid0)

#   # Compute net reaction forces on the mask
#   dFx = dF[:,:,:,0].ravel(order='F')
#   dFy = dF[:,:,:,1].ravel(order='F')
#   dFz = dF[:,:,:,2].ravel(order='F')
#   dFo = np.zeros((grid0.nelems,3))
#   dFo[mask,0] = dFx[mask]; dFo[mask,1] = dFy[mask]; dFo[mask,2] = dFz[mask]
#   dFo = np.reshape(dFo,(grid0.N1,grid0.N2,grid0.N3,3),order='F')
#   _,f0 = netForce( dFo, grid0, mask, True, False ) # Anihilate net forces (Zero torque is not necessary for periodicity reason)
#   dFo = dFo + f0
#
#   Axmb = np.concatenate((dS.ravel(order='F'),dFo.ravel(order='F')))
#   resfin = np.sum(Axmb**2)/(grid0.nelems) # End residual

   return sigi, Sig, gradp, reslist
