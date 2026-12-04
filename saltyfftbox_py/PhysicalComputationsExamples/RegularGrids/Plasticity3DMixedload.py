# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

#####################################################
#####################################################
#              3D Elastic-plastic problem           #
#          from Moulinec, Suquet, CMAME 1998        #
# loading with imposed macroscopic stress direction #
#####################################################
#####################################################
# Run from the root folder of saltyfftbox_py (as for the Matlab version)

import os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
plt.close('all')

for _root, _dirs, _files in os.walk('./Functions/'): sys.path.insert(0,_root) # addpath(genpath('./Functions/'))
from generateGrid import generateGrid
from Spheres import Spheres
from expand import expand
from average import average
from normC0 import normC0
from extrapolate import extrapolate
from elastoplasticity import elastoplasticity
from loading import loading
from Gamma0 import Gamma0
from dev import dev

##
######################## Problem data #########################

# Materials
Eincl=400.; nuincl=0.3; yieldincl=1.e10 # Purely elastic inclusions
Emat=60.;  numat=0.2; yieldmat=20.e-3 # Perfectly elastoplastic matrix

# Tensor component notation : 11 22 33 12 13 23
# Loading in macroscopic stress direction (notation from CMAME 1998)
S0=np.array([1., 0., 0., 0., 0., 0.])
t=0.002

# Taille cellule
H1=1; H2=1; H3=1

# Odd number of pixels along direction 1
N1=2**7+1 #(N2=N1)
# Third direction
N3=1

# Stopping criterion (to be normalized by loading norm) : fixed point
Tol=1.e-4
TolLoad=1.e-4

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
yield_=yieldincl*Incl+yieldmat*(1-Incl)

# Elasticity parameters
lambda_=E*nu/((1+nu)*(1-2*nu))
mu = E/(2*(1+nu))

##
######################## Cell problems solution computation ########################

# Reference elasticity
lambda0=(np.max(lambda_)+np.min(lambda_))/2
mu0=(np.max(mu)+np.min(mu))/2

##
######################## Iterative scheme ########################

# The error is here normalized relatively to the loading
#NC0Eps=normC0(lambda0,mu0,Eps)

Nt=100
time=np.linspace(1/Nt,1,Nt-1)

# Stress-strain curve
response=np.zeros((len(time),2))

# Initialisation outer loop
epsnm1=np.zeros((N1,N2,N3,6)); signm1=np.zeros((N1,N2,N3,6))
pnm1=np.zeros((N1,N2,N3))

errlist=np.ones(1000)
j=0

for n in range(1,len(time)+1):

   ###### Basic Scheme : fixed point ######

   # Initialisation inner loop
   if n==1:
      epsn,ki=loading(lambda0,mu0,S0,t*time[0],signm1,epsnm1,grid0)
   elif n==2:
      epsn=extrapolate(epsnm1,epsnm2,time[1],time[0],0.)
   else:
      epsn=extrapolate(epsnm1,epsnm2,time[n-1],time[n-2],time[n-3])

   sign,pn=elastoplasticity(lambda_,mu,yield_,epsn,signm1,epsnm1,pnm1)

   Eresp=average(epsn); Sresp=average(sign)
   response[n-1,:]=[Eresp[0,0],Sresp[0,0]]

   # error
   # Equil=div(sign,grid0)
   # err=np.sqrt(np.sum(Equil[:,:,:,0]**2+Equil[:,:,:,1]**2+Equil[:,:,:,2]**2)/(N1*N2*N3))
   err=1.e6#/NC0Eps

   DLoad=ki*S0-average(sign)
   errLoad=np.sqrt(DLoad[0,0]**2+DLoad[0,1]**2+DLoad[0,2]**2+2*(DLoad[0,3]**2+DLoad[0,4]**2+DLoad[0,5]**2))

   # Iterate
   while (err>Tol)or(errLoad>TolLoad):
      j=j+1

      Ei,ki=loading(lambda0,mu0,S0,t*time[n-1],sign,epsn,grid0)

      GradJ=Gamma0(lambda0,mu0,sign,grid0)
      epsn=epsn-expand(average(epsn),grid0)+Ei-GradJ
      sign,pn=elastoplasticity(lambda_,mu,yield_,epsn,signm1,epsnm1,pnm1)

      # Equil=div(sign,grid0)
      # err=np.sqrt(np.sum(Equil[:,:,:,0]**2+Equil[:,:,:,1]**2+Equil[:,:,:,2]**2)/(N1*N2*N3))
      err=normC0(lambda0,mu0,GradJ)#/NC0Eps
      if j > len(errlist): errlist = np.concatenate((errlist,np.zeros(j-len(errlist)))) # Matlab arrays grow automatically
      errlist[j-1]=err

      DLoad=ki*S0-average(sign)
      errLoad=np.sqrt(DLoad[0,0]**2+DLoad[0,1]**2+DLoad[0,2]**2+2*(DLoad[0,3]**2+DLoad[0,4]**2+DLoad[0,5]**2))

   epsnm2=epsnm1
   epsnm1=epsn; signm1=sign; pnm1=pn

   errlist=errlist[0:j]

epsdn=dev(epsn)
epseqn=np.sqrt((2/3)*( epsdn[:,:,:,0]**2+epsdn[:,:,:,1]**2+epsdn[:,:,:,2]**2+2*(epsdn[:,:,:,3]**2+epsdn[:,:,:,4]**2+epsdn[:,:,:,5]**2) ))

##
######################## Figures ########################

from matplotlib_colormap import *
dmap=ListedColormap(inferno_data)
PlotPlane=0
plt.rcParams.update({'font.size':16,'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif']}) # set(gca,'FontSize',16,'FontName','Times')

plt.figure(1); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],E[:,:,PlotPlane],shading='auto',cmap=dmap); plt.title('Microstructure'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.figure(2); plt.clf()
plt.semilogy(np.arange(1,len(errlist)+1),errlist,linewidth=1.5); plt.xlim([1, len(errlist)]); plt.title('Error: residual')

plt.figure(3); plt.clf()
plt.plot(response[:,0],response[:,1],linewidth=1.5); plt.title('Macroscopic response')
plt.xlabel(r'$\langle\varepsilon_{11}\rangle$'); plt.ylabel(r'$\langle\sigma_{11}\rangle$')

plt.figure(11); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],epsn[:,:,PlotPlane,0],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{11}$'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.figure(12); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],epsn[:,:,PlotPlane,1],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{22}$'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.figure(13); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],epsn[:,:,PlotPlane,3],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_{12}$'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.figure(14); plt.clf()
plt.pcolormesh(grid0.X[:,:,PlotPlane],grid0.Y[:,:,PlotPlane],epseqn[:,:,PlotPlane],shading='auto',cmap=dmap); plt.title(r'$\varepsilon_\mathrm{eq}$'); plt.colorbar()
plt.axis('equal')
plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

plt.show()
