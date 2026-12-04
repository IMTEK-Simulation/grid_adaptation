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
# Conjugate Gradient method
# Morphed mesh
# Note: it's not preconditionned CG as the preconditionner is applied directly to the matrix

# TODO: does it need an energetic dot product to converge?

# @imput
 # gridM     : morphed grid dataset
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
from Gamma0 import Gamma0
from Gamma0nonsym import Gamma0nonsym
from virtualconductivity import virtualconductivity
from virtualelasticity import virtualelasticity

def elasticityCGM_internal( gridM, Rhs, const_law, lambda0, mu0, Tol, nit, waitB ):

   sRhs = np.shape(Rhs)
   ZeroFulGrad = np.zeros(sRhs)

   if len(sRhs) == 4: # Vector variable (Laplace equation)
      ZeroSymGrad = np.zeros((gridM.N1,gridM.N2,gridM.N3,3))
   else: # Elasticity
      ZeroSymGrad = np.zeros((gridM.N1,gridM.N2,gridM.N3,6))

   # The goal is now to find GradUC such that Gamma0nonsym(virtualelasticity(GradUC))=Rhs
   # Note that virtualelasticity sums the effects of the first argument (symmetric gradient) and the second (full gradient)
   # This is why one of them is systematically put to zero.

   GradUC = ZeroFulGrad  # Initial guess

   reslist = np.ones(nit+1)  # error

   j=0

   # Residual and first direction
   r = Rhs; del Rhs
   rtr = np.sum(r**2 ) # TODO: use the energetic dot product
   rtr0 = rtr
   reslist[0] = rtr0/(gridM.nelems)

   p = r # No preconditionner

   # Rem: Matlab waitbars are replaced by console output

   while rtr/rtr0 > Tol:
      j = j+1

      if len(sRhs) == 4: # Vector variable (Laplace equation)
         Sigt = virtualconductivity(ZeroSymGrad,p,const_law,gridM)
         q = Gamma0(lambda0,mu0,Sigt,gridM) # q=Ap
      else: # Elasticity
         Sigt = virtualelasticity(ZeroSymGrad,p,const_law,gridM)
         q = Gamma0nonsym(lambda0,mu0,Sigt,gridM) # q=Ap

      ptq = np.sum( p*q ) # TODO: use the energetic dot product
      alpha = rtr/ptq
      GradUC = GradUC + alpha*p
      r    = r - alpha*q

      rtrold = rtr
      rtr = np.sum(r**2 ) # TODO: use the energetic dot product
      reslist[j-1] = rtr/(gridM.nelems)

      if j>=nit: break # Stopping criterion on Iterations number. Never trust the residual.

      # Next direction
      beta = rtr/rtrold
      p = r + beta*p

      if waitB: # Display waitbars (console version)
         c = rtr/rtr0; d = np.log10(c)/np.log10(Tol)
         print('Iteration: '+str(j)+'/'+str(nit)+' ; Relative residual: '+'%g' % (rtr/rtr0), end='\r')

   if waitB: print() # Delete waitbars

   reslist = reslist[0:j]
   #epsi = symvectorform(rprodFinv(GradUC,gridM.F,gridM.J))
   return GradUC,reslist
