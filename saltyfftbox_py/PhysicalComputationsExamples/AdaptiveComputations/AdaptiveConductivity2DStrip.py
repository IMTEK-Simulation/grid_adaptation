# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

##########################################################
##########################################################
#   Code FFT pour la simulation des problemes cellules   #
#                 (conductivite isotrope)                #
#            dans une bande avec y2-periodicite          #
#   et condition limite nulle aux bords gauche et droit  #
##########################################################
##########################################################
# Run from the root folder of saltyfftbox_py (as for the Matlab version)

import os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

for _root, _dirs, _files in os.walk('./Functions/'): sys.path.insert(0,_root) # addpath(genpath('./Functions/'))
from analyticalmap import analyticalmap
from Ellipse import Ellipse
from freq import freq
from GZ import GZ

######################## Reference results Rémi C. #########################
# FreeFEM, P2 Triangular elements, 80556 DOFs :
#
# *** Homogenized parameters for gamma = 10
# B1 = -0.480026
# B2 = -0.178942
# C1 = 0.178942
# C2 = -2.12886
#
# Et avec FFT :
#
# *** Contrast = 10
# FFT solver : convergence obtained in 20 iterations
# B1 = -4.71e-01
# B2 = -1.66e-01
# C1 = 1.66e-01
# C2 = -2.14e+00

############################ Problem data ############################

# Materials
kincl=1.e1
kmat=1.

# Stopping criterion : fixed point
Niter=100

# Cell size
H1=1; H2=1

# Pixels number along y2 (preferably odd)
N1=129; N2=65

##
######################## Mesh ########################

d1=H1/N1; d2=H2/N2
X,Y=np.meshgrid(np.arange(N1)*d1,np.arange(N2)*d2,indexing='ij')

##
######################## Move Mesh ########################
x,y,F,J=analyticalmap(X,Y,2,1.95) # Use analytical transformation

##
########################  Material ########################

# Ellipse
a1=0.5; a2=0.2; theta=40*np.pi/180
Incl=Ellipse(x,y,a1,a2,theta)
muphys=kincl*Incl+kmat*(1-Incl)
mucomput=muphys

# Generate anisotropic "virtual" material field
F11=F[:,:,0,0] # (Matlab: F(:,:,:,1), which is N1xN2 here)
F22=F[:,:,0,1]
muvirtualY1=mucomput/F11
muvirtualY2=mucomput*F11

##
######################## Wavelength computation (Fourier variable \xi) ########################

k1=freq(d1,N1); k2=freq(d2,N2)

# Grid for \xi
K1,K2 = np.meshgrid(k1,k2,indexing='ij')

# Zeros freq
Ind1_0=np.where(k1==0)[0]; Ind2_0=np.where(k2==0)[0]

##
######################## Cell problems solution computation ########################

# Reference conductivity (anisotropic !)
mu011=(np.min(muvirtualY1)+np.max(muvirtualY1))/2
mu022=(np.min(muvirtualY2)+np.max(muvirtualY2))/2

# Define final fields
GradWty1=np.zeros((N1,N2,2)); GradWty2=np.zeros((N1,N2,2)) # periodic fluctuation
GradWy1=np.zeros((N1,N2,2)); GradWy2=np.zeros((N1,N2,2)) # total field grad(W)

###
# Iterative scheme
###

# Define section for integration (computation of effective properties)
_idx = np.flatnonzero((abs(x-1.)<=0.05).ravel(order='F')) # find (column-major order, as in Matlab)
row,col = np.unravel_index(_idx,np.shape(x),order='F')

for j in range(2):
   if j==0:
      RHSy1=mucomput; RHSy2=np.zeros((N1,N2))
   elif j==1:
      RHSy1=np.zeros((N1,N2)); RHSy2=mucomput*F11

   # Initialization
   GZmuejy1,GZmuejy2=GZ(RHSy1,RHSy2,K1,K2,mu011,mu022,Ind1_0,Ind2_0)

   GradWty1[:,:,j]=-GZmuejy1; GradWty2[:,:,j]=-GZmuejy2

   # Iterate
   for k in range(Niter):
      # Mean operator on Sb section (maybe "trapz" is better here)
      AbGradWty1=np.sum(GradWty1[row[0],:,j]*d2)/H2
      AbGradWty2=np.sum(GradWty2[row[0],:,j]*d2)/H2

      tauy1=(muvirtualY1-mu011)*( GradWty1[:,:,j]-AbGradWty1*np.ones((N1,N2)) )
      tauy2=(muvirtualY2-mu022)*( GradWty2[:,:,j]-AbGradWty2*np.ones((N1,N2)) )

      # Apply Gamma_0 operator
      GZtauy1,GZtauy2=GZ(tauy1,tauy2,K1,K2,mu011,mu022,Ind1_0,Ind2_0)

      # Update
      GradWty1[:,:,j]=-GZmuejy1-GZtauy1
      GradWty2[:,:,j]=-GZmuejy2-GZtauy2

   # Reconstruct total gradient
   GradWy1[:,:,j]=GradWty1[:,:,j]-(np.sum(GradWty1[row[0],:,j]*d2)/H2)*np.ones((N1,N2))
   GradWy2[:,:,j]=GradWty2[:,:,j]-(np.sum(GradWty2[row[0],:,j]*d2)/H2)*np.ones((N1,N2))

##
# Effective parameters #

B=np.zeros(2); C=np.zeros(2)

for j in range(2):
   B[j]=np.sum(GradWy1[:,:,j])/(N1*N2)
   C[j]=np.sum((mucomput/kmat)*GradWy2[:,:,j]*F11)/(N1*N2)

print('\n Effective parameters:')
print("B(1)="+str(B[0])); print("B(2)="+str(B[1]))
print("C(1)="+str(C[0])); print("C(2)="+str(C[1]))
print('')

##
# Figures

from matplotlib_colormap import *
dmap=ListedColormap(inferno_data)
plt.rcParams.update({'font.size':16,'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif']}) # set(gca,'FontSize',16,'FontName','Times')

Xc=0.5; Yc=0.5
Incl=Ellipse(X-Xc,Y-Yc,a1,a2,theta)
mu=kincl*Incl+kmat*(1-Incl)

plt.figure(1); plt.clf()
plt.pcolormesh(X-Xc,Y-Yc,mu,shading='auto',cmap=dmap); plt.title('Microstructure'); plt.colorbar()
plt.axis('equal')
plt.axis([np.min(X-Xc), np.max(X-Xc), np.min(Y-Yc), np.max(Y-Yc)])

# mapping
plt.figure(2); plt.clf()
plt.plot(X[:,0]-0.5,x[:,0],'-o',linewidth=1.5,markersize=2,markeredgecolor='r',markerfacecolor='r')
plt.title('Mapping')

plt.figure(60); plt.clf()
#plt.pcolormesh(x,y,np.log(J[:,:,0]),shading='auto',cmap=dmap)
plt.pcolormesh(x,y,J[:,:,0],shading='auto',cmap=dmap)
plt.title('Computed Jacobian on physical grid (log scale)')
plt.colorbar()
plt.axis('equal'); plt.axis([np.min(x), np.max(x), np.min(y), np.max(y)])

plt.figure(7); plt.clf()
plt.pcolormesh(X-Xc,Y-Yc,mu,shading='auto',cmap='bone_r')
plt.plot(x,y,color='#4DBEEE',linewidth=1.5)
plt.plot(x.T,y.T,color='#D95319',linewidth=1.5)
plt.axis('equal'); plt.axis([np.min(x), np.max(x), np.min(y), np.max(y)])
plt.title('Adapted grid using analytical transformation')


plt.figure(201); plt.clf()
plt.pcolormesh(X,Y,muvirtualY1,shading='auto',cmap=dmap); plt.colorbar()
plt.title('Virtual microstructure: k_{11}')
plt.axis('equal')
plt.axis([np.min(X), np.max(X), np.min(Y), np.max(Y)])

plt.figure(202); plt.clf()
plt.pcolormesh(X,Y,muvirtualY2,shading='auto',cmap=dmap); plt.colorbar()
plt.title('Virtual microstructure: k_{22}')
plt.axis('equal')
plt.axis([np.min(X), np.max(X), np.min(Y), np.max(Y)])

##

# Field W1
plt.figure(101); plt.clf()
plt.subplot(2,1,1)
plt.pcolormesh(x,y,GradWy1[:,:,0]*F11,shading='auto',cmap=dmap); plt.colorbar()
plt.axis('equal'); plt.axis([np.min(x), np.max(x), np.min(y), np.max(y)])
plt.title(r'${\partial W_1}/{\partial y_1}$ (physical space)')

plt.subplot(2,1,2)
plt.pcolormesh(x,y,GradWy2[:,:,0]*F22,shading='auto',cmap=dmap); plt.colorbar()
plt.axis('equal'); plt.axis([np.min(x), np.max(x), np.min(y), np.max(y)])
plt.title(r'${\partial W_1}/{\partial y_2}$ (physical space)')

# Field W2
plt.figure(102); plt.clf()
plt.subplot(2,1,1)
plt.pcolormesh(x,y,GradWy1[:,:,1]*F11,shading='auto',cmap=dmap); plt.colorbar()
plt.axis('equal'); plt.axis([np.min(x), np.max(x), np.min(y), np.max(y)])
plt.title(r'${\partial W_2}/{\partial y_1}$ (physical space)')

plt.subplot(2,1,2)
plt.pcolormesh(x,y,GradWy2[:,:,1]*F22,shading='auto',cmap=dmap); plt.colorbar()
plt.axis('equal'); plt.axis([np.min(x), np.max(x), np.min(y), np.max(y)])
plt.title(r'${\partial W_2}/{\partial y_2}$ (physical space)')

plt.show()
