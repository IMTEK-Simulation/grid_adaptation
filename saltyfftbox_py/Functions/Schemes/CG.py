# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Conjugate gradient (on the fluctuation part) cf. Björck book
# Note that the algo is particularized to the 2D case (cf computation of
# scalar products)

import numpy as np
from conductivity import conductivity
from Gamma0 import Gamma0

def CG(const_law,l0,m0,Eps,Tol,Grid):

   if const_law.funct is conductivity: # TODO: else elasticity

      # RHS
      sig0=conductivity(const_law,Eps)
      b=-Gamma0(0.,m0,sig0,Grid)

      # Initialisation
      j=0

      epsf=np.zeros(np.shape(Eps))

      r=b; p=r
      rtr0=np.sum(r[:,:,:,0]**2+r[:,:,:,1]**2)/Grid.nelems
      rtr=rtr0

      # error
      errlist=np.ones(1000)
      err=np.sqrt(rtr/rtr0)

      # Iterate
      while err>Tol:
         j=j+1

         sigp=conductivity(const_law,p)
         q=Gamma0(0.,m0,sigp,Grid)

         alpha = rtr/(np.sum(p[:,:,:,0]*q[:,:,:,0]+p[:,:,:,1]*q[:,:,:,1])/Grid.nelems)
         epsf = epsf + alpha*p
         r = r - alpha*q
         rtrold = rtr;  rtr = np.sum(r[:,:,:,0]**2+r[:,:,:,1]**2)/Grid.nelems
         beta = rtr/rtrold
         p = r + beta*p

         err=np.sqrt(rtr/rtr0)
         if j > len(errlist): errlist = np.concatenate((errlist,np.zeros(j-len(errlist)))) # Matlab arrays grow automatically
         errlist[j-1]=err

      errlist=errlist[0:j]

      sig=conductivity(const_law,Eps+epsf)

   return epsf,sig,errlist
