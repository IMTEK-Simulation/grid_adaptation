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
#                   3D Elastic problem                   #
#           from Moulinec, Suquet, CMAME 1998            #
#      Moving Mesh method : solving Monge-Ampere eq.     #
#     using the method from Loeper & Rapetti CRM 2005    #
##########################################################
##########################################################
# Run from the root folder of saltyfftbox_py (as for the Matlab version)

import os, sys
from types import SimpleNamespace
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.ndimage import gaussian_filter

for _root, _dirs, _files in os.walk('./Functions/'): sys.path.insert(0,_root) # addpath(genpath('./Functions/'))
from generateGrid import generateGrid
from Spheres import Spheres
from expand import expand
from elasticity import elasticity
from normC0 import normC0
from fixedpoint import fixedpoint
from movemesh2 import movemesh2
from pixelsInterpolation import pixelsInterpolation
from virtualelasticity import virtualelasticity
from Gamma0nonsym import Gamma0nonsym
from symvectorform import symvectorform
from rprodFinv import rprodFinv
from matplotlib_colormap import *

##
######################################################################
############################ Problem data ############################
######################################################################

# Materials
Eincl=400.; nuincl=0.3
Emat=60.;  numat=0.2

# Tensor component notation : 11 22 33 12 13 23
# Loading
EpsVal=(5.e-3)*np.array([1., -1., 0., 0., 0., 0.])

# Monitor function
amin=1; amax=20.  # Typical scaling : amax=20 for solution-based control and in [5;10] else (for the fcts considered)

# Odd number of pixels along direction 1
N1=2**(7)+1 #(N2=N1)

# Cell size
H1=1; H2=1

# Stopping criterion (to be normalized by loading norm)
Tol=1.e-6

######################################################################
######################################################################
######################################################################

# Third direction
H3=1; N3=1

# Structure that encapsulates the rectangular geometry
bounds = SimpleNamespace()
bounds.xmin = -.5; bounds.xmax = H1-.5
bounds.ymin = -.5; bounds.ymax = H2-.5

##
######################## Mesh ########################

N2=N1*int(np.floor(H2/H1)); N2=2*int(np.floor(N2/2))+1 # to get an odd number
grid0 = generateGrid( N1, N2, N3, H1, H2, H3, 0 )

##
########################  Material ########################

# Circular inclusions
R=[0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125]
C1=[0.8*H1/10, 2.9*H1/10, 2.8*H1/10, 5.5*H1/10, 6.*H1/10, 8.2*H1/10, 9.5*H1/10]
C2=[0.65*H2/10, 3.5*H2/10, 7.5*H2/10, 0.25*H2/10, 5.*H2/10, 7.5*H2/10, 4*H2/10]
Incl,_=Spheres(R,C1,C2,grid0.X,grid0.Y)

E=Eincl*Incl+Emat*(1-Incl)
nu=nuincl*Incl+numat*(1-Incl)

# Elasticity parameters
lambda_=E*nu/((1+nu)*(1-2*nu))
mu = E/(2*(1+nu))

##
######################## Cell problems solution computation ########################

Eps = expand(EpsVal,grid0)

# Reference elasticity
lambda0=(np.max(lambda_)+np.min(lambda_))/2
mu0=(np.max(mu)+np.min(mu))/2

##
######################## Compute problem solution ########################

elas_law = SimpleNamespace() # Elasticity
elas_law.lambda_ = lambda_; elas_law.mu = mu
elas_law.funct = elasticity # The function that evaluates the elasticity law

# The error is here normalized relatively to the loading
NC0Eps=normC0(lambda0,mu0,Eps)

epsf,_,errlist = fixedpoint(elas_law,lambda0,mu0,Eps,Tol*NC0Eps,grid0)
errlist=errlist/NC0Eps
eps=Eps+epsf

##
######################## Definition of target density ########################

# Definition using the periodic fluctuation part of the field only
Normgrad=np.sqrt(1+epsf[:,:,:,0]**2+epsf[:,:,:,1]**2+epsf[:,:,:,2]**2+epsf[:,:,:,3]**2+epsf[:,:,:,4]**2+epsf[:,:,:,5]**2)
Normgradfilt = gaussian_filter(Normgrad,2,mode='wrap',truncate=2.0) # imgaussfilt(Normgrad,2,'Padding','circular')

# Figures
dmap=ListedColormap(inferno_data)
PlotPlane=0
plt.rcParams.update({'font.size':16,'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif']}) # set(gca,'FontSize',16,'FontName','Times')

plt.figure(1); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],E[:,:,PlotPlane],shading='auto',cmap=dmap); plt.title('Microstructure'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.figure(11); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],epsf[:,:,PlotPlane,0],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{11}$'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.figure(12); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],epsf[:,:,PlotPlane,1],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{22}$'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.figure(13); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],epsf[:,:,PlotPlane,3],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{12}$'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.figure(3); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],Normgrad[:,:,PlotPlane],shading='auto',cmap=dmap); plt.title('Norm of gradient of solution (fluctuation)'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

##
######################## Mesh density function ########################

# Def of control function (to be the target density after possible
# smoothing, scaling and normalization)

ControlFct=Normgradfilt

# Scaling and normalization
minV=np.min(ControlFct); maxV=np.max(ControlFct)
ControlFct=amax*(ControlFct-minV)/(maxV-minV) + amin*(ControlFct-maxV)/(minV-maxV)

ControlFct=ControlFct*(np.sum(1/ControlFct)/(N1*N2*N3))
#target = griddedInterpolant(X,Y,ControlFct)
target = ControlFct

plt.figure(4); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],target[:,:,PlotPlane],shading='auto',cmap=dmap)
plt.axis('equal'); plt.title('Target density'); plt.colorbar()
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

##
######################## Move Mesh ########################
phi0 = np.zeros((N1,N2,N3)) # Initialize potential
gridm,errlistMA,nitCGeff,steps,_,_,_ = movemesh2( grid0,target,phi0,1e-6,1,bounds,True,True ) # Solve Monge-Ampère equation

# ##
# # Sanity check
# x=X; y=Y
# F=np.zeros(np.shape(F))
# F[:,:,:,0]=1.; F[:,:,:,1]=1.; F[:,:,:,2]=0.
# J=np.ones(np.shape(J))

targetm = pixelsInterpolation( grid0, gridm, target, bounds )

##
# Figures

plt.figure(6); plt.clf()
plt.pcolormesh(gridm.X[:,:,PlotPlane],gridm.Y[:,:,PlotPlane],target[:,:,PlotPlane],shading='auto',cmap=dmap)
plt.title('Target density function on physical grid')
plt.colorbar()
plt.axis('equal'); plt.axis([gridm.xmin, gridm.xmax, gridm.ymin, gridm.ymax])

plt.figure(60); plt.clf()
plt.pcolormesh(gridm.X[:,:,PlotPlane],gridm.Y[:,:,PlotPlane],np.log(gridm.J[:,:,PlotPlane]),shading='auto',cmap=dmap)
plt.title('Computed Jacobian on physical grid (log scale)')
plt.colorbar()
plt.axis('equal'); plt.axis([gridm.xmin, gridm.xmax, gridm.ymin, gridm.ymax])

plt.figure(7); plt.clf()
plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],E[:,:,0],shading='auto',cmap='bone_r')
plt.plot(gridm.X[:,:,0],gridm.Y[:,:,0],color='#4DBEEE',linewidth=1.5)
plt.plot(gridm.X[:,:,0].T,gridm.Y[:,:,0].T,color='#D95319',linewidth=1.5)
plt.axis('equal'); plt.axis([gridm.xmin, gridm.xmax, gridm.ymin, gridm.ymax])
plt.title('Adapted grid using Monge-Ampere equation')


##
######################## Virtual fields ########################

# Map and transform the conductivity
Inclm,_=Spheres(R,C1,C2,gridm.X,gridm.Y)

Ev=Eincl*Inclm+Emat*(1-Inclm)
nuv=nuincl*Inclm+numat*(1-Inclm)

# Elasticity parameters
lambdav=Ev*nuv/((1+nuv)*(1-2*nuv))
muv = Ev/(2*(1+nuv))

# Constitutive law structures for morphed mesh
elas_lawV = SimpleNamespace()
elas_lawV.lambda_ = lambdav; elas_lawV.mu = muv
elas_lawV.funct = elasticity # The function that evaluates the elasticity law

# Virtual reference elasticity
#lambda0v=(np.max(lambdav)+np.min(lambdav))/2
#mu0v=(np.max(muv)+np.min(muv))/2

lambda0v=0. # as suggested by Hervé

# Reference shear modulus (nothing proven here and may not work !!!)
eigmin=1.e10*np.ones((N1,N2,N3)); eigmax=1.e-10*np.ones((N1,N2,N3))
for i1 in range(N1):
    for i2 in range(N2):
        for i3 in range(N3):
           Finvlocal=np.array([[gridm.F[i1,i2,i3,1], -gridm.F[i1,i2,i3,2]], [-gridm.F[i1,i2,i3,2], gridm.F[i1,i2,i3,0]]])/gridm.J[i1,i2,i3]
           eiglocal=np.linalg.eigvalsh(2*muv[i1,i2,0]*gridm.J[i1,i2,i3]*Finvlocal@Finvlocal)
           eigmin[i1,i2,i3]=min(eigmin[i1,i2,i3],np.min(eiglocal)); eigmax[i1,i2,i3]=max(eigmax[i1,i2,i3],np.max(eiglocal))

mu0v=(np.min(eigmin)+np.max(eigmax))/2

##
######################## Compute problem solution on adapted grid ########################
# version "à la non-linéaire" using fixed-point scheme and full gradient unknown
# instead of strain

# Initialisation
GradUC=np.zeros((N1,N2,N3,3,3))
Sigt = virtualelasticity(Eps,GradUC,elas_lawV,gridm)

# error
errlistAdapt=np.ones(1000)
# Equil=div(Sigt,K1,K2,K3)
# err=np.sqrt(np.sum(Equil[:,:,:,0]**2+Equil[:,:,:,1]**2+Equil[:,:,:,2]**2)/(N1*N2*N3))
err=1.e6/NC0Eps
j=0

# Iterate
while err>Tol:
   j=j+1

   GradJt=Gamma0nonsym(lambda0v,mu0v,Sigt,gridm)
   GradUC=GradUC-GradJt
   Sigt=virtualelasticity(Eps,GradUC,elas_lawV,gridm)

   # Equil=div(Sigt,K1,K2,K3)
   # err=np.sqrt(np.sum(Equil[:,:,:,0]**2+Equil[:,:,:,1]**2+Equil[:,:,:,2]**2)/(N1*N2*N3))
   # err=(np.sqrt(np.sum(GradJt[:,:,:,0,0]**2+GradJt[:,:,:,0,1]**2+GradJt[:,:,:,0,2]**2 +
   #              GradJt[:,:,:,1,0]**2+GradJt[:,:,:,1,1]**2+GradJt[:,:,:,1,2]**2 +
   #              GradJt[:,:,:,2,0]**2+GradJt[:,:,:,2,1]**2+GradJt[:,:,:,2,2]**2)/(N1*N2*N3)))/NC0Eps
   err=normC0(lambda0v,mu0v,symvectorform(GradJt))/NC0Eps
   if j > len(errlistAdapt): errlistAdapt = np.concatenate((errlistAdapt,np.zeros(j-len(errlistAdapt)))) # Matlab arrays grow automatically
   errlistAdapt[j-1]=err

errlistAdapt=errlistAdapt[0:j]

# Solution on Omega_C transported back on physical domain Omega_P and
# symmetrized
epsfP = symvectorform(rprodFinv(GradUC,gridm.F,gridm.J))


##
# Figures

f5=plt.figure(5,figsize=(9,5.5)); plt.clf()
plt.loglog(np.arange(1,len(errlistMA)+1),errlistMA,color=[0.4660, 0.6740, 0.1880],linewidth=1.5)
plt.loglog(np.arange(1,len(errlist)+1),errlist,'--',color=[1., 0., 0.],linewidth=1.5)
plt.loglog(np.arange(1,len(errlistAdapt)+1),errlistAdapt,'-',color=[0., 0., 1.],linewidth=1.5)
plt.xlim([1, max([len(errlist),len(errlistMA),len(errlistAdapt)])]); plt.ylim([np.min(np.concatenate((errlist,errlistMA,errlistAdapt))), np.max(np.concatenate((errlist,errlistMA,errlistAdapt)))])
plt.xlabel('n'); plt.ylabel('Iteration error')
#plt.legend(['Monge-Ampere eq.','','Regular grid','','Adapted grid'])
plt.legend(['Monge-Ampere','Regular grid','Adapted grid'])
plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')

plt.figure(21); plt.clf()
plt.pcolormesh(gridm.X[:,:,PlotPlane],gridm.Y[:,:,PlotPlane],epsfP[:,:,PlotPlane,0],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{11}$ with mapping'); plt.colorbar()
plt.axis('equal')
plt.axis([gridm.xmin, gridm.xmax, gridm.ymin, gridm.ymax])

plt.figure(22); plt.clf()
plt.pcolormesh(gridm.X[:,:,PlotPlane],gridm.Y[:,:,PlotPlane],epsfP[:,:,PlotPlane,1],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{22}$ with mapping'); plt.colorbar()
plt.axis('equal')
plt.axis([gridm.xmin, gridm.xmax, gridm.ymin, gridm.ymax])

plt.figure(23); plt.clf()
plt.pcolormesh(gridm.X[:,:,PlotPlane],gridm.Y[:,:,PlotPlane],epsfP[:,:,PlotPlane,3],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{12}$ with mapping'); plt.colorbar()
plt.axis('equal')
plt.axis([gridm.xmin, gridm.xmax, gridm.ymin, gridm.ymax])

plt.show()
