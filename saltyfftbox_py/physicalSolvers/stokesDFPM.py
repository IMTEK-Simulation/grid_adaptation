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
# Adaptive grid
# Dual approach, from Monchiet, V., Bonnet, G., & Lauriat, G. (2009). A FFT-based method to compute the permeability induced by a Stokes slip flow through a porous medium. Comptes Rendus Mécanique, 337(4), 192-197.
# Except I need to adapt the reaction forces to make the velocity in solid phase effectively zero

# TODO: it doesnt work... Big debug is needed :/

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
 # ui      : velocity field. TODO: same structure with stokesDFP and stokesDCG

import numpy as np
from grad_nonsym import grad_nonsym
from invlaplace import invlaplace
from INVdivC0grad import INVdivC0grad
from virtual_dual_elasticity import virtual_dual_elasticity
from Delta0Stokesnonsym import Delta0Stokesnonsym
from netForce import netForce
from symvectorform import symvectorform
from rprodF import rprodF
from lprodFinv import lprodFinv
from uFromGrad import uFromGrad

def stokesDFPM( gridM, GradP, const_law, mu0, mask, Tol, niter, waitB ):

   GradP = np.ravel(GradP)

   balanceCoeff = max(max(gridM.N1,gridM.N2),gridM.N3) # Coefficient to blance volumic force and stress. TODO: be sure its allright

   nmask = np.max(np.shape(mask))
   fs = nmask/gridM.nelems # Volumic proportion of solid.
   ff = 1-fs # Volumic proportion of fluid.

#   # Weighted volumic proportion
#   Jlist = gridM.J.ravel(order='F') # TODO: is this needed ?
#   Vmask = np.sum(Jlist[mask]) # Total inclusion volume (If multiplied by pixel average volume)
#   fs = Vmask/np.sum(Jlist) # Volumic proportion of solid.
#   ff = 1-fs # Volumic proportion of fluid.

   # Expand pressure gradient (reaction to imposed average pressure gradient)
   gradpx = -GradP[0] * np.ones(gridM.nelems)
   gradpy = -GradP[1] * np.ones(gridM.nelems)
   gradpz = -GradP[2] * np.ones(gridM.nelems)

   gradpx[mask] = GradP[0]*ff/fs #
   gradpy[mask] = GradP[1]*ff/fs # Average reaction forces in the solid
   gradpz[mask] = GradP[2]*ff/fs #

   gradp = np.zeros((gridM.N1,gridM.N2,gridM.N3,3))
   gradp[:,:,:,0] = np.reshape(gradpx,(gridM.N1,gridM.N2,gridM.N3),order='F')
   gradp[:,:,:,1] = np.reshape(gradpy,(gridM.N1,gridM.N2,gridM.N3),order='F')
   gradp[:,:,:,2] = np.reshape(gradpz,(gridM.N1,gridM.N2,gridM.N3),order='F')

#   # Pass in computational space. TODO: create lprodF to differentiate 2D and 3D cases
#   Gradp = np.zeros((gridM.N1,gridM.N2,gridM.N3,3))
##   Gradp[:,:,:,0] = gridM.F[:,:,:,0]*gradp[:,:,:,0] + gridM.F[:,:,:,3]*gradp[:,:,:,1] + gridM.F[:,:,:,4]*gradp[:,:,:,2]
##   Gradp[:,:,:,1] = gridM.F[:,:,:,3]*gradp[:,:,:,0] + gridM.F[:,:,:,1]*gradp[:,:,:,1] + gridM.F[:,:,:,5]*gradp[:,:,:,2]
##   Gradp[:,:,:,2] = gridM.F[:,:,:,4]*gradp[:,:,:,0] + gridM.F[:,:,:,5]*gradp[:,:,:,1] + gridM.F[:,:,:,2]*gradp[:,:,:,2]
#   Gradp[:,:,:,0] = gridM.F[:,:,:,0]*gradp[:,:,:,0] + gridM.F[:,:,:,2]*gradp[:,:,:,1]
#   Gradp[:,:,:,1] = gridM.F[:,:,:,2]*gradp[:,:,:,0] + gridM.F[:,:,:,1]*gradp[:,:,:,1]
#   Gradp[:,:,:,2] = gradp[:,:,:,2]

   #gradp = Gradp # TODO: keep the notation Gradp

   gradp0 = gradp.copy() # Store initial value

#   m0,f0 = netForce( gradp, gridM, np.arange(gridM.nelems), False, False, False ) # DEBUG
#   print(m0) # DEBUG
#   m0,f0 = netForce( gradp, gridM, np.arange(gridM.nelems), False, False, True ) # DEBUG
#   print(m0) # DEBUG
#   m0,f0 = netForce( Gradp, gridM, np.arange(gridM.nelems), False, False, False ) # DEBUG
#   print(m0) # DEBUG
#   m0,f0 = netForce( Gradp, gridM, np.arange(gridM.nelems), False, False, True ) # DEBUG
#   print(m0) # DEBUG

   #Sig = 2*grad(INVdivC0grad(0,1,gradp,gridM),gridM) # Stress such that div(Sig) = gradp. TODO: probably its not that simple
   Sig = grad_nonsym(invlaplace(gradp,gridM),gridM) # Stress such that div(Sig) = gradp.
#   np.linalg.norm(gradp)
#   np.linalg.norm(div(Sig,gridM))
#   np.linalg.norm(div(Sig,gridM)-gradp) # DEBUG: this should be zero
#   np.linalg.norm(expand(average(gradp),gridM))

#   # Create a constitutive law for stokes. TODO: find a more elegant way... especially the lambda=0 is UGLY.
#   const_law0 = SimpleNamespace()
#   const_law0.mu = mu0; const_law0.lambda_ = 0.
#   et = grad_nonsym(INVdivC0grad(0,mu0,gradp,gridM),gridM)
#   Sig = 2*tensorform(elasticity(const_law0,symvectorform(et)))

   zz = np.zeros((gridM.N1,gridM.N2,gridM.N3,6))

   # Initialisation
   SigC = np.zeros((gridM.N1,gridM.N2,gridM.N3,3,3))
   #Epst = virtual_dual_elasticity(Sig,SigC,const_law,gridM) # True constitutive law
   Epst = virtual_dual_elasticity(zz,Sig+SigC,const_law,gridM) # True constitutive law
   dS,dF = Delta0Stokesnonsym(mu0,Epst,gridM)

   # Compute net reaction forces on the mask
   dFx = dF[:,:,:,0]; dFx = dFx.ravel(order='F')
   dFy = dF[:,:,:,1]; dFy = dFy.ravel(order='F')
   dFz = dF[:,:,:,2]; dFz = dFz.ravel(order='F')
   dFo = np.zeros((gridM.nelems,3))
   dFo[mask,0] = dFx[mask]; dFo[mask,1] = dFy[mask]; dFo[mask,2] = dFz[mask]
   dFo = np.reshape(dFo,(gridM.N1,gridM.N2,gridM.N3,3),order='F')
   _,f0 = netForce( dFo, gridM, mask, True, False, True ) # Anihilate net forces (Zero torque is not necessary for periodicity reason)
   dFo = dFo + f0

   reslist = np.ones(niter+1)  # error.
   dSl = np.reshape(dS,tuple(np.shape(dS)[0:3])+(-1,),order='F') # Matlab linear indexing of dS(:,:,:,k) on the trailing 3x3 dimensions
   Res = (dSl[:,:,:,0]**2 + dSl[:,:,:,1]**2 + dSl[:,:,:,2]**2 + 2*dSl[:,:,:,3]**2 + 2*dSl[:,:,:,4]**2 + 2*dSl[:,:,:,5]**2 +
          balanceCoeff * (dFo[:,:,:,0]**2 + dFo[:,:,:,1]**2 + dFo[:,:,:,2]**2))
   err = np.sqrt(np.sum(Res)/(gridM.nelems))
   reslist[0] = err
   err0 = err
   j=0

   # Rem: Matlab waitbars are replaced by console output

   while err/err0>Tol:
      j = j+1

      gradp = gradp - 0.5*balanceCoeff*dFo
      SigC = SigC - 0.5*dS

      #Sig = 2*grad(INVdivC0grad(0,1,gradp,gridM),gridM) # Stress such that div(Sig) = gradp
      Sig = grad_nonsym(INVdivC0grad(0,1,gradp,gridM),gridM)
#      et = grad_nonsym(INVdivC0grad(0,mu0,gradp,gridM),gridM)
#      Sig = 2*tensorform(elasticity(const_law0,symvectorform(et)))

      #Epst = virtual_dual_elasticity(Sig,SigC,const_law,gridM)  # True constitutive law
      Epst = virtual_dual_elasticity(zz,Sig+SigC,const_law,gridM)  # True constitutive law
      dS,dF = Delta0Stokesnonsym(mu0,Epst,gridM)

      # Compute net reaction forces on the mask
      dFx = dF[:,:,:,0]; dFx = dFx.ravel(order='F')
      dFy = dF[:,:,:,1]; dFy = dFy.ravel(order='F')
      dFz = dF[:,:,:,2]; dFz = dFz.ravel(order='F')
      dFo = np.zeros((gridM.nelems,3))
      dFo[mask,0] = dFx[mask]; dFo[mask,1] = dFy[mask]; dFo[mask,2] = dFz[mask]
      dFo = np.reshape(dFo,(gridM.N1,gridM.N2,gridM.N3,3),order='F')
      _,f0 = netForce( dFo, gridM, mask, True, False, True ) # Anihilate net forces (Zero torque is not necessary for periodicity reason)
      dFo = dFo + f0

#   plt.figure()
#   plt.pcolormesh(gridM.X[:,:,0],gridM.Y[:,:,0],dFo[:,:,0,0],shading='auto'); plt.title('F_x'); plt.colorbar()
#   plt.axis('equal')
#   plt.axis([gridM.xmin, gridM.xmax, gridM.ymin, gridM.ymax])

      dSl = np.reshape(dS,tuple(np.shape(dS)[0:3])+(-1,),order='F') # Matlab linear indexing of dS(:,:,:,k) on the trailing 3x3 dimensions
      Res = (dSl[:,:,:,0]**2 + dSl[:,:,:,1]**2 + dSl[:,:,:,2]**2 + 2*dSl[:,:,:,3]**2 + 2*dSl[:,:,:,4]**2 + 2*dSl[:,:,:,5]**2 +
             balanceCoeff * (dFo[:,:,:,0]**2 + dFo[:,:,:,1]**2 + dFo[:,:,:,2]**2))
      err = np.sqrt(np.sum(Res)/(gridM.nelems))
      reslist[j] = err

      if j>=niter: break # Stopping criterion on Iterations number. Never trust the residual.

      if waitB: # Display waitbars (console version)
         c = err/(err0); d = np.log10(c)/np.log10(Tol)
         print('Iteration: '+str(j)+'/'+str(niter)+' ; Relative residual: '+'%g' % (err/err0), end='\r')

   if waitB: print() # Delete waitbars

   reslist = reslist[0:j+1]

   # Back to physical basis
   #sigi = symvectorform(SigC)
   sigi = symvectorform(rprodF(SigC,gridM.F))/gridM.J[...,None]
   #sigi = symvectorform(rprodF(Sig+SigC,gridM.F))/gridM.J[...,None]

   # Compute velocity field
   #Epst = virtual_dual_elasticity(Sig,SigC,const_law,gridM)
   Epst = virtual_dual_elasticity(zz,Sig+SigC,const_law,gridM)
   ui   = uFromGrad(Epst,gridM)

#   gradp[:,:,:,0] = gradp[:,:,:,0]*gridM.J #
#   gradp[:,:,:,1] = gradp[:,:,:,1]*gridM.J # TODO: is it right to do that, or has gradp only sense in virtual space?
#   gradp[:,:,:,2] = gradp[:,:,:,2]*gridM.J #

   gradp = lprodFinv(gradp,gridM.F,gridM.J) # TODO: right? (passing back to physical space)

   #Sig = symvectorform(rprodF(tensorform(Sig),gridM.F))/gridM.J[...,None] # Sig back to physical space
   Sig = symvectorform(rprodF(Sig,gridM.F))/gridM.J[...,None] # Sig back to physical space
   #Sig = symvectorform(Sig) # Sig back to physical space

   return sigi, Sig, gradp, reslist, ui
