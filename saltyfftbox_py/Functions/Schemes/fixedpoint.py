# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# BASIC SCHEME : fixed point iterations (on the fluctuation part)
# The error is defined as the residual, i.e. || ||Grad J||_F ||_{C0} = || ||\Gamma_0\sigma||_F ||_{C0}
# it is NOT normalized by the loading

import numpy as np
from conductivity import conductivity
from elasticity import elasticity
from Gamma0 import Gamma0
from normC0 import normC0

def fixedpoint(const_law,l0,m0,Eps,Tol,Grid):

   if const_law.funct is conductivity:

      # Initialisation
      epsf=np.zeros(np.shape(Eps))
      sig=conductivity(const_law,Eps+epsf)

      # error
      errlist=np.ones(1000)
      # Equil=div(sig,Grid)
      # err=np.sqrt(np.sum(Equil[:,:,:]**2)/(N1*N2*N3))
      err=1.e6
      j=0

      # Iterate
      while err>Tol:
         j=j+1

         GradJ=Gamma0(0.,m0,sig,Grid)
         epsf=epsf-GradJ
         sig=conductivity(const_law,Eps+epsf)

         # Equil=div(sig,Grid)
         # err=np.sqrt(np.sum(Equil[:,:,:]**2)/(N1*N2*N3))
         err = normC0(0.,m0,GradJ)
         if j > len(errlist): errlist = np.concatenate((errlist,np.zeros(j-len(errlist)))) # Matlab arrays grow automatically
         errlist[j-1]=err

      errlist=errlist[0:j]

   else: # Elasticity case

      # Initialisation
      epsf=np.zeros(np.shape(Eps))
      sig=elasticity(const_law,Eps+epsf)

      # error
      errlist=np.ones(1000)
      # Equil=div(sig,Grid)
      # err=np.sqrt(np.sum(Equil[:,:,:,0]**2+Equil[:,:,:,1]**2+Equil[:,:,:,2]**2)/(N1*N2*N3))
      err=1.e6
      j=0

      # Iterate
      while err>Tol:
         j=j+1

         GradJ=Gamma0(l0,m0,sig,Grid)
         epsf=epsf-GradJ
         sig=elasticity(const_law,Eps+epsf)

         #Equil=div(sig,Grid)
         #err=np.sqrt(np.sum(Equil[:,:,:,0]**2+Equil[:,:,:,1]**2+Equil[:,:,:,2]**2)/(N1*N2*N3))
         err=normC0(l0,m0,GradJ)
         if j > len(errlist): errlist = np.concatenate((errlist,np.zeros(j-len(errlist)))) # Matlab arrays grow automatically
         errlist[j-1]=err

      errlist=errlist[0:j]

   return epsf,sig,errlist
