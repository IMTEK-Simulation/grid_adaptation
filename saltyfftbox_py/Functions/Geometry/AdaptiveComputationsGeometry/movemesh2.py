# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Solve Monge-Ampère equation to move the mesh according to prescribed
# target density function (source density is 1)

# @imput
 # grid0    : regular grid dataset /!\ As it, this only works for 2D grids
  # X,Y,Z                : points coordinates
  # K1,K2,K2             : Frequencies
  # Ind1_0,Ind2_0,Ind3_0 : Zero frequency indices (to put to zero)
  # N1, N2, N3           : dimensions
  # nelems               : nb of elements (shortcut for N1*N2*N3)
 # target   : target density function (on the regular grid)
 # phi0     : initial guess for the potential
 # TolMA    : Monge-Ampere tolerance (convergence criterion)
 # stepmult : step multiplicator
 # bounds     : boundaries of the rectangular domain (structure)
  # xmin,ymin
  # xmax, max
 # waitB      : boolean. if true the waitbars will be displayed (here: progress printed in the console)
 # hermite: if true, use Hermite interpolation. Else, use Lagrange

import copy
import numpy as np
from MAEvaluate import MAEvaluate
from LVEig23S import LVEig23S
from divAgrad import divAgrad
from divAgrad3D import divAgrad3D
from invlaplace import invlaplace
from grad import grad
from hessian import hessian
from hessian3D import hessian3D

def movemesh2(grid0,target,phi0,TolMA,stepmult,bounds,waitB,hermite=False):

   is3d = False
   if hasattr(bounds,'zmin'): is3d = True # Detect 3D or 2D

   nitMA   = 100
   TolCG   = 1.e-1
   nitCG   = 1000
   nitOR   = 10 # Nb of iterations for Orthodir. Not so high because of reorthogonalization. TODO: restarts...
   nlins   = 1 # Maximal number of linesearch steps
   minstep = -10 # log2 of the minimal step (after which we break)

   ##
   ######################## Solve Monge-Ampere eq. det(H(\phi))=\rho ########################

   # Security factor on cofactor matrix M=cof(I+Hphi)
   lmin=1.e-5

   # Initialization
   phi=phi0

   errlistMA = np.ones(nitMA+1) # Error that (hopefully) decrease at each MA iteration
   nitCGeff = np.zeros(nitMA) # Nb of CG iteration for each MA iteration
   steps = np.zeros(nitMA) # Step size at each MA iteration (log2)

   # Evaluate Right hand side
   rhs0,M = MAEvaluate(np.zeros((grid0.N1,grid0.N2,grid0.N3)),grid0,target,bounds,hermite)
   err0 = np.sqrt(np.sum(rhs0**2)/grid0.nelems)

   rhs,M = MAEvaluate(phi,grid0,target,bounds,hermite)
   err = np.sqrt(np.sum(rhs**2)/grid0.nelems)
   errlistMA[0] = err

   # Rem: Matlab waitbars are replaced by console prints

   step = 0 # 2^step is the step of the algorithm

   for iter in range(1,nitMA+1):

       # Security check on M
       eival = LVEig23S(M)
       eiMin = np.min(eival,axis=3)
       neg   = (eiMin<=0)

       gamma = np.zeros((grid0.N1,grid0.N2,grid0.N3))
       gamma[neg] = lmin-eiMin[neg]

       M[:,:,:,0] = gamma[:,:,:] + M[:,:,:,0]
       M[:,:,:,1] = gamma[:,:,:] + M[:,:,:,1]
       if is3d:
          M[:,:,:,2] = gamma[:,:,:] + M[:,:,:,2]

       # Solve second-order linear elliptic equation
       # using Preconditionned conjugate gradient
       psi = np.zeros((grid0.N1,grid0.N2,grid0.N3))

       if is3d:
          r = rhs-divAgrad3D(psi,M,grid0)
       else:
          r = rhs-divAgrad(psi,M,grid0)

       zd = invlaplace(r,grid0)
       p = zd
       rtr0=np.sum(r**2)
       ztr = np.sum(r*zd)
       gradFailed = False
       for icg in range(1,nitCG+1): # PCG

           if is3d:
              q = divAgrad3D(p,M,grid0)
           else:
              q = divAgrad(p,M,grid0)

           alpha = ztr/( np.sum(p*q))
           psi = psi + alpha*p
           r = r - alpha*q
           rtr = np.sum(r**2)

           if rtr/rtr0<TolCG: break # Break because residual is sufficiently low
           if (rtr/rtr0>1e2) or np.isnan(rtr/rtr0): # TODO: be sure the isnan is necessary
              gradFailed=True
              break  # Break because residual is increasing: apparently stuff is not definite positive

           zd = invlaplace(r,grid0)
           ztrold = ztr; ztr = np.sum(r*zd)
           beta = ztr/ztrold
           p = zd + beta*p

       if gradFailed:
           print('CG failed at MA iteration '+str(iter)+'; trying again with OrthoDir')

           # ORTHODIR
           pstore = np.zeros((grid0.nelems,nitOR)) # Allocate memory for the directions
           qstore = np.zeros((grid0.nelems,nitOR)) #

           psi = np.zeros((grid0.N1,grid0.N2,grid0.N3))
           r = rhs-divAgrad(psi,M,grid0)
           zd = invlaplace(r,grid0)
           p = zd
           if is3d:
              q = divAgrad3D(p,M,grid0)
           else:
              q = divAgrad(p,M,grid0)

           rtr0=np.sum(r**2)
           orthFailed = False

           for icg in range(1,nitOR+1): # Orthodir
               for jcg in range(1,icg):
                  beta = (np.sum(qstore[:,jcg-1]*q.ravel(order='F'))/np.sum(qstore[:,jcg-1]*qstore[:,jcg-1]))
                  p = p - beta * np.reshape(pstore[:,jcg-1],(grid0.N1,grid0.N2,grid0.N3),order='F')
                  q = q - beta * np.reshape(qstore[:,jcg-1],(grid0.N1,grid0.N2,grid0.N3),order='F')
               pstore[:,icg-1] = p.ravel(order='F')
               qstore[:,icg-1] = q.ravel(order='F')

               alpha = np.sum(r*q)/( np.sum(q**2))
               psi = psi + alpha*p
               r = r - alpha*q

               rtr = np.sum(r**2)
               if rtr/rtr0<TolCG: break # Break because residual is sufficiently low
               if rtr/rtr0>1e2: orthFailed=True; break # TODO: see if that happends. normally it should not

               zd = invlaplace(r,grid0) # TODO: gain 1 iteration by putting that stuff at the beginning of the loop
               p = zd
               q = divAgrad(p,M,grid0)

       nitCGeff[iter-1] = icg

       stept = step; steptt = stept
       phit = phi + stepmult*2**stept * psi # Tested phi

       # Compute error and RHS for next step
       rhst,Mt = MAEvaluate(phit,grid0,target,bounds,hermite)
       errt = np.sqrt(np.sum(rhst**2)/grid0.nelems)

       # linesearch -> nlins. Use nlins=0 to disable
       if errt<err: # Increase step to see if we can get even better
           for nl in range(1,nlins+1):
               steptt = steptt + 1 # Increase step
               phitt = phi + stepmult*2**steptt * psi
               rhstt,Mtt = MAEvaluate(phitt,grid0,target,bounds,hermite)
               errtt = np.sqrt(np.sum(rhstt**2)/grid0.nelems)

               if errtt < errt: # Better error: continue
                   stept = steptt
                   phit = phitt; errt = errtt
                   rhst = rhstt; Mt = Mtt
               else: # Worse error: previous solution was better
                   break
       else: # Decrease step in hope to find a better solution
           for nl in range(1,nlins+1):
               stept = stept - 1 # Decrease step
               phit = phi + stepmult*2**stept * psi
               rhst,Mt = MAEvaluate(phit,grid0,target,bounds,hermite)
               errt = np.sqrt(np.sum(rhst**2)/grid0.nelems)

               if errt < err: # Better error: stop there (we won't be looking for an even better solution here through its possible)
                   break
               elif nl == nlins: # Optimization failed: error is still bigger
                   print('Linesearch appears to have failed at MA iteration '+str(iter))

       step = stept; phi = phit; err = errt
       rhs = rhst; M = Mt # This avoids re-computing them at next iteration

       steps[iter-1] = step
       errlistMA[iter]=err

       if err/err0 < TolMA: break # Break because stuff went well

       if err/err0 > 1e1:  # Break becase stuff went bad
          print('All hope is lost for MA at iteration '+str(iter))
          break

       # Test step size. Errare humanum est ; Perseverare diabolicum.
       if step <= minstep:
           print('Step is too small at MA iteration '+str(iter))
           break

       if waitB: # Display waitbars (console version)
          c = err/(err0); d = np.log10(c)/np.log10(TolMA)
          print('MA : Iteration: '+str(iter)+'/'+str(nitMA)+' ; Relative residual: '+'%g' % (err/err0))

   # Cut some lists
   errlistMA = errlistMA[0:iter+1]
   nitCGeff = nitCGeff[0:iter]
   steps = steps[0:iter]

   # Final transformation
   gphi = grad(phi,grid0)
   x = grid0.X+gphi[:,:,:,0]
   y = grid0.Y+gphi[:,:,:,1]

   if is3d:
      z = grid0.Z+gphi[:,:,:,2]

      # Gradient of the transformation
      Hphi = hessian3D(phi,grid0)
      F = np.zeros(np.shape(Hphi))
      F[:,:,:,0] = 1+Hphi[:,:,:,0]; F[:,:,:,1] = 1+Hphi[:,:,:,1]; F[:,:,:,2] = 1+Hphi[:,:,:,2]
      F[:,:,:,3] = Hphi[:,:,:,3]; F[:,:,:,4] = Hphi[:,:,:,4]; F[:,:,:,5] = Hphi[:,:,:,5]
      J = (F[:,:,:,0]*F[:,:,:,1]*F[:,:,:,2] + 2 * F[:,:,:,3]*F[:,:,:,4]*F[:,:,:,5]     # Jacobian
          - F[:,:,:,2]*F[:,:,:,3]**2 - F[:,:,:,1]*F[:,:,:,4]**2 - F[:,:,:,0]*F[:,:,:,5]**2)
   else:
      z = 0 # Just a placeholder

      # Gradient of the transformation
      Hphi = hessian(phi,grid0)
      F = np.zeros(np.shape(Hphi))
      F[:,:,:,0] = 1+Hphi[:,:,:,0]; F[:,:,:,1] = 1+Hphi[:,:,:,1]; F[:,:,:,2] = Hphi[:,:,:,2]
      J = F[:,:,:,0]*F[:,:,:,1] - F[:,:,:,2]**2

   stepmult1 = stepmult*2**step # Compute the current step (if needed for next computation)

   # Store data into a grid structure
   gridm = copy.copy(grid0)
   gridm.F = F; gridm.J = J
   gridm.X = x; gridm.Y = y; gridm.Z = z
   gridm.xmin = np.min(x); gridm.xmax = np.max(x)
   gridm.ymin = np.min(y); gridm.ymax = np.max(y)
   gridm.zmin = np.min(z); gridm.zmax = np.max(z)

   return gridm,errlistMA,nitCGeff,steps,phi,stepmult1,err0
