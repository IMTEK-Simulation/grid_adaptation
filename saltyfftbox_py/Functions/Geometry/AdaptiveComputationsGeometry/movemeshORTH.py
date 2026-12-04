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
# This method uses an Orthodir solver instead of the CG solver. This leads to a guaranteed decreasing of the residua in the linear step
# But number of inner iterations has to be capped

import warnings
import numpy as np
from MAEvaluate import MAEvaluate
from divAgrad import divAgrad
from invlaplace import invlaplace
from grad import grad
from hessian import hessian

def movemeshORTH(grid0,target,phi0,TolMA,stepmult,bounds):

   # stepmult : step multiplicator

   nitMA   = 100
   TolCG   = 1.e-1 # Yeah, its not CG, but i'm way too lazy to rename that
   nitCG   = 50
   nlins   = 1 # Maximal number of linesearch steps
   minstep = -10 # log2 of the minimal step (after which we break)

   # Rem: as in the original Matlab code, K1 is not defined in this function
   N1=np.shape(K1)[0]; N2=np.shape(K1)[1]
   if len(np.shape(K1))==2:
       N3=1
   else:
       N3=np.shape(K1)[2]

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
   rhs0,M = MAEvaluate(np.zeros((grid0.N1,grid0.N2,grid0.N3)),grid0,target,bounds)
   err0 = np.sqrt(np.sum(rhs0**2)/grid0.nelems)

   rhs,M = MAEvaluate(phi,grid0,target,bounds)
   err = np.sqrt(np.sum(rhs**2)/grid0.nelems)
   errlistMA[0] = err

   # Rem: Matlab waitbars are replaced by console prints

   step = 0 # 2^step is the step of the algorithm

   for iter in range(1,nitMA+1):

       # Security check on M
       gamma = np.zeros((grid0.N1,grid0.N2,grid0.N3))
       for i1 in range(grid0.N1):
           for i2 in range(grid0.N2):
               for i3 in range(grid0.N3):
                   Mlocal = np.array([[M[i1,i2,i3,0], M[i1,i2,i3,2]], [M[i1,i2,i3,2], M[i1,i2,i3,1]]])
                   eigMlocal = np.linalg.eigvals(Mlocal)
                   gamma[i1,i2,i3] = (lmin-np.min(eigMlocal))*(np.min(eigMlocal)<=0)

       M[:,:,:,0] = gamma[:,:,:] + M[:,:,:,0]
       M[:,:,:,1] = gamma[:,:,:] + M[:,:,:,1]

       # ORTHODIR
       psi=np.zeros((grid0.N1,grid0.N2,grid0.N3))
       r = rhs-divAgrad(psi,M,grid0)
       z = invlaplace(r,grid0)
       p = z
       pstore = p.ravel(order='F')[:,None] # TODO: initialize it somehow (/!\ memory space, realloc)
       q = divAgrad(p,M,grid0)
       qstore = q.ravel(order='F')[:,None]

       rtr0=np.sum(r**2)
       orthFailed = False

       for icg in range(1,nitCG+1): # Orthodir

           for jcg in range(1,icg):
              beta = (np.sum(qstore[:,jcg-1]*q.ravel(order='F'))/np.sum(qstore[:,jcg-1]*qstore[:,jcg-1]))
              p = p - beta * np.reshape(pstore[:,jcg-1],(grid0.N1,grid0.N2,grid0.N3),order='F')
              q = q - beta * np.reshape(qstore[:,jcg-1],(grid0.N1,grid0.N2,grid0.N3),order='F')
           pstore = np.hstack((pstore,p.ravel(order='F')[:,None]))
           qstore = np.hstack((qstore,q.ravel(order='F')[:,None]))

           alpha = np.sum(r*q)/( np.sum(q**2))
           psi = psi + alpha*p
           r = r - alpha*q

           rtr = np.sum(r**2)
           if rtr/rtr0<TolCG: break # Break because residual is sufficiently low
           if rtr/rtr0>1e2: orthFailed=True; break # Break because residual is increasing: not sure what happends. TODO: be sure the linear system is definite positive... TODO: maybe do reorthogonalization

           z = invlaplace(r,grid0) # TODO: gain 1 iteration by putting that stuff at the beginning of the loop
           p = z
           q = divAgrad(p,M,grid0)

   #        icg
   #        rtr/rtr0

       if orthFailed:
           warnings.warn('OrthoDir failed at MA iteration '+str(iter)) # TODO: maybe try with OrthoDir
           break

       nitCGeff[iter-1] = icg

       stept = step; steptt = stept
       phit = phi + stepmult*2**stept * psi # Tested phi

       # Compute error and RHS for next step
       rhst,Mt = MAEvaluate(phit,grid0,target,bounds)
       errt = np.sqrt(np.sum(rhst**2)/grid0.nelems)

       # linesearch -> nlins. Use nlins=0 to disable
       if errt<err: # Increase step to see if we can get even better
           for nl in range(1,nlins+1):
               steptt = steptt + 1 # Increase step
               phitt = phi + stepmult*2**steptt * psi
               rhstt,Mtt = MAEvaluate(phitt,grid0,target,bounds)
               errtt = np.sqrt(np.sum(rhstt**2)/grid0.nelems)

               if errtt < errt: # Better error: continue
                   stept = steptt
                   phit = phitt; errt = errtt
                   rhst = rhstt; Mt = Mtt
               else: # Worse error: previous solution was better
                   break
       else: # Decrease step in hope to find a better solution
           for nl in range(1,nlins+1):
               steptt = steptt - 1 # Decrease step
               phitt = phi + stepmult*2**steptt * psi
               rhstt,Mtt = MAEvaluate(phitt,grid0,target,bounds)
               errtt = np.sqrt(np.sum(rhstt**2)/grid0.nelems)

               stept = steptt # TODO: consider getting rid of the tts here
               phit = phitt; errt = errtt
               rhst = rhstt; Mt = Mtt

               if errtt < err: # Better error: stop there (we won't be looking for an even better solution here through its possible)
                   break
               elif nl == nlins: # Optimization failed: error is still bigger
                   warnings.warn('Linesearch appears to have failed at MA iteration '+str(iter))

       step = stept; phi = phit; err = errt
       rhs = rhst; M = Mt # This avoids re-computing them at next iteration

       steps[iter-1] = step
       errlistMA[iter]=err

       if err/err0 < TolMA: break # Break because stuff went well

       if err/err0 > 1e2:  # Break becase stuff went bad
          warnings.warn('All hope is lost for MA at iteration '+str(iter))
          break

       # Test step size. Errare humanum est ; Perseverare diabolicum.
       if step <= minstep:
           warnings.warn('Step is too small at MA iteration '+str(iter))
           break

       # Display waitbars (console version)
       c = err/(err0); d = np.log10(c)/np.log10(TolMA)
       print('MA : Iteration: '+str(iter)+'/'+str(nitMA)+' ; Relative residual: '+'%g' % (err/err0))

   # Cut some lists
   errlistMA=errlistMA[0:iter+1]
   nitCGeff = nitCGeff[0:iter]
   steps = steps[0:iter]

   # Final transformation
   gphi = grad(phi,grid0)
   x = grid0.X+gphi[:,:,:,0]
   y = grid0.Y+gphi[:,:,:,1]

   # Gradient of the transformation
   Hphi = hessian(phi,grid0)
   F = np.zeros(np.shape(Hphi))
   F[:,:,:,0]=1+Hphi[:,:,:,0]; F[:,:,:,1]=1+Hphi[:,:,:,1]; F[:,:,:,2]=Hphi[:,:,:,2]
   J = (1+Hphi[:,:,:,0])*(1+Hphi[:,:,:,1])-Hphi[:,:,:,2]**2

   stepmult1 = stepmult*2**step # Compute the current step (if needed for next computation)

   return x,y,F,J,errlistMA,nitCGeff,steps,phi,stepmult1
