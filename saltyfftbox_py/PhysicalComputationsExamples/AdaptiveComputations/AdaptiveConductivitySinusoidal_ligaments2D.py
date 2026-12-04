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
#      Moving Mesh method : solving Monge-Ampere eq.     #
#     using the method from Loeper & Rapetti CRM 2005    #
#   Conductivity on an image-based periodic cell read    #
#    from sinusoidal_ligaments_1024x1024.npy (0/1 map)   #
#      -> full 2x2 homogenized conductivity tensor A     #
##########################################################
##########################################################

# Run from the repository root, e.g.
#   python PhysicalComputationsExamples/AdaptiveComputations/AdaptiveConductivitySinusoidal_ligaments2D.py

import os, sys
from types import SimpleNamespace
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.ndimage import gaussian_filter
plt.close('all')

for _root, _dirs, _files in os.walk('./Functions/'): sys.path.insert(0,_root) # addpath(genpath('./Functions/'))
from readNPY import readNPY
from generateGrid import generateGrid
from ImageIncl import ImageIncl
from expand import expand
from conductivity import conductivity
from CGspC0 import CGspC0
from homogenizedTensor import homogenizedTensor
from interface import interface
from movemesh2 import movemesh2
from virtualconductivity_tensor import virtualconductivity_tensor
from printTensor import printTensor

##
######################################################################
############################ Problem data ############################
######################################################################

# Microstructure image (values 0/1). Convention: numpy column -> x,
# numpy row -> y, with row 0 (top of the image) at y=H2 (so that
# pcolor shows the same picture as imshow).
npyFile='./sinusoidal_ligaments_1024x1024.npy'

# Material: phase "1" of the image has conductivity kincl=z, phase "0" kmat
z=10; kmat=1.

# Computational grid (odd number of pixels)
N1=65

# How the image is sampled on the computational grid nodes:
#  'nearest'  : image pixel containing the node (point value, as in the paper)
#  'majority' : majority vote of the image pixels inside the cell of each
#               node (on the moved grid the cell is deformed by F)
#sampling='majority'
sampling='nearest'
nsub=16 # sub-samples per direction for 'majority' (~1024/65)

# Loadings (macroscopic gradients): both directions -> full tensor A
EpsList=np.array([[1., 0., 0.], [0., 1., 0.]])

# Monitor function
monitor='interface' # 'solution' ; 'interface'
amin=1; amax=8.

# Reference computation on a fine regular grid (slow!)
computeRef=False
Nref=1025

# Graphical outputs / waitbars of the Monge-Ampere solver
graph=True
waitB=True

# Cell size
H1=1; H2=1
bounds = SimpleNamespace()
bounds.xmin = -.5; bounds.xmax = H1-.5
bounds.ymin = -.5; bounds.ymax = H2-.5

# Stopping criterion (CG)
Tol=1.e-6

##
######################## Image ########################

a=readNPY(npyFile)      # a(row,col)
img=a[::-1,:].T         # img(ix,iy): ix along x, iy along y (upwards)
print('Image %dx%d, volume fraction of phase 1 = %.4f' % (np.shape(img)[0],np.shape(img)[1],np.mean(img)))

##
######################## Mesh ########################

H3=1; N3=1 # 2D computation
N2=N1*int(np.floor(H2/H1)); N2=2*int(np.floor(N2/2))+1
grid0 = generateGrid( N1, N2, N3, H1, H2, H3, 0 )
h1=H1/N1; h2=H2/N2

##
######################## Material on the regular grid ########################

Incl,_=ImageIncl(img,grid0.X,grid0.Y,H1,H2,sampling,h1,h2,[],nsub)
k=z*Incl+kmat*(1-Incl)
k0=(np.max(k)+np.min(k))/2
print('Regular %dx%d grid: volume fraction of phase 1 = %.4f' % (N1,N2,np.mean(Incl)))

const_law = SimpleNamespace(); const_law.k = k; const_law.funct = conductivity
const_law0 = SimpleNamespace(); const_law0.k = k0; const_law0.funct = conductivity

##
######################## Cell problems on the regular grid ########################

nload=np.shape(EpsList)[0]
epsR=[None]*nload; sigR=[None]*nload; errlist=[None]*nload; epsfR=[None]*nload
for j in range(nload):
   Eps=expand(EpsList[j,:],grid0)
   epsfR[j],sigR[j],errlist[j]=CGspC0(const_law,const_law0,Eps,Tol,grid0)
   epsR[j]=Eps+epsfR[j]
AW,Asig=homogenizedTensor(epsR,sigR,[],nload)

##
######################## Target density ########################

if monitor=='solution':
   Normgrad=np.ones((N1,N2,N3))
   for j in range(nload):
      Normgrad=Normgrad+epsfR[j][:,:,:,0]**2+epsfR[j][:,:,:,1]**2
   ControlFct=gaussian_filter(np.sqrt(Normgrad),2,mode='wrap',truncate=2.0) # imgaussfilt(...,2,'Padding','circular')
elif monitor=='interface':
   ControlFct=interface(k,grid0)

minV=np.min(ControlFct); maxV=np.max(ControlFct)
ControlFct=amax*(ControlFct-minV)/(maxV-minV) + amin*(ControlFct-maxV)/(minV-maxV)
ControlFct=ControlFct*(np.sum(1/ControlFct)/(N1*N2*N3))
target=ControlFct

##
######################## Move Mesh ########################

phi0=np.zeros((N1,N2,N3))
gridm,errlistMA,_,_,_,_,_ = movemesh2( grid0,target,phi0,1e-6,1,bounds,waitB,True )

##
######################## Material on the moved grid ########################

Inclm,_=ImageIncl(img,gridm.X,gridm.Y,H1,H2,sampling,h1,h2,gridm.F,nsub)
km=z*Inclm+kmat*(1-Inclm)
kv=virtualconductivity_tensor(km,gridm)

# Reference conductivity from the extreme eigenvalues of kv (2x2 symmetric)
m=(kv[:,:,:,0]+kv[:,:,:,1])/2; r=np.sqrt(((kv[:,:,:,0]-kv[:,:,:,1])/2)**2+kv[:,:,:,2]**2)
kv0=(np.min(m-r)+np.max(m+r))/2

const_lawv = SimpleNamespace(); const_lawv.k = kv; const_lawv.funct = conductivity
const_lawv0 = SimpleNamespace(); const_lawv0.k = kv0; const_lawv0.funct = conductivity

##
######################## Cell problems on the adapted grid ########################

epsC=[None]*nload; sigC=[None]*nload; errlistAdapt=[None]*nload
for j in range(nload):
   Eps=expand(EpsList[j,:],grid0)
   # Virtual loading F.E
   Epsv=np.zeros(np.shape(Eps))
   Epsv[:,:,:,0] = gridm.F[:,:,:,0]*Eps[:,:,:,0] + gridm.F[:,:,:,2]*Eps[:,:,:,1]
   Epsv[:,:,:,1] = gridm.F[:,:,:,2]*Eps[:,:,:,0] + gridm.F[:,:,:,1]*Eps[:,:,:,1]
   epsfC,sigC[j],errlistAdapt[j]=CGspC0(const_lawv,const_lawv0,Epsv,Tol,gridm)
   epsC[j]=Epsv+epsfC
# Energy is invariant under the mapping; for the flux average F.sigC = J q
AWadapt,Asigadapt=homogenizedTensor(epsC,sigC,gridm.F,nload)

##
######################## Optional reference on a fine regular grid ########################

if computeRef:
   gridR = generateGrid( Nref, Nref, 1, H1, H2, 1, 0 )
   InclR,_=ImageIncl(img,gridR.X,gridR.Y,H1,H2,sampling,H1/Nref,H2/Nref,[],nsub)
   kR=z*InclR+kmat*(1-InclR)
   clR = SimpleNamespace(); clR.k = kR; clR.funct = conductivity
   clR0 = SimpleNamespace(); clR0.k = (np.max(kR)+np.min(kR))/2; clR0.funct = conductivity
   epsRef=[None]*nload; sigRef=[None]*nload
   for j in range(nload):
      Eps=expand(EpsList[j,:],gridR)
      epsf,sigRef[j],_=CGspC0(clR,clR0,Eps,Tol,gridR)
      epsRef[j]=Eps+epsf
   AWref,_=homogenizedTensor(epsRef,sigRef,[],nload)

##
######################## Results ########################

print('\n===== Homogenized conductivity tensor A  (z=%g, kmat=%g, N=%d, sampling=%s) =====' % (z,kmat,N1,sampling))
printTensor('Regular grid, energy-based',AW)
printTensor('Regular grid, flux-based  ',Asig)
printTensor('Adapted grid, energy-based',AWadapt)
printTensor('Adapted grid, flux-based  ',Asigadapt)
print('\n  A11 : regular = %.10f   adapted = %.10f' % (AW[0,0],AWadapt[0,0]))
if computeRef:
   printTensor('Reference %dx%d, energy' % (Nref,Nref),AWref)
   print('  A11 rel. error : regular = %.3e   adapted = %.3e' % (
      abs(AW[0,0]-AWref[0,0])/AWref[0,0],abs(AWadapt[0,0]-AWref[0,0])/AWref[0,0]))
   print('  A22 rel. error : regular = %.3e   adapted = %.3e' % (
      abs(AW[1,1]-AWref[1,1])/AWref[1,1],abs(AWadapt[1,1]-AWref[1,1])/AWref[1,1]))
print('\n  CG iterations (E1,E2): regular = %d, %d   adapted = %d, %d' % (
   len(errlist[0]),len(errlist[1]),len(errlistAdapt[0]),len(errlistAdapt[1])))

##
######################## Figures ########################

if graph==True:
   from matplotlib_colormap import inferno_data
   dmap=ListedColormap(inferno_data)
   plt.rcParams.update({'font.size':16,'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif']}) # set(gca,'FontSize',16,'FontName','Times')

   plt.figure(1); plt.clf()
   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],k[:,:,0],shading='auto',cmap=dmap); plt.title('Microstructure on regular %dx%d grid' % (N1,N2)); plt.colorbar()
   plt.axis('equal'); plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

   plt.figure(4); plt.clf()
   plt.pcolormesh(grid0.X[:,:,0],grid0.Y[:,:,0],target[:,:,0],shading='auto',cmap=dmap); plt.title('Target density'); plt.colorbar()
   plt.axis('equal'); plt.axis([grid0.xmin, grid0.xmax, grid0.ymin, grid0.ymax])

   plt.figure(7); plt.clf()
   nx,ny=np.shape(img)
   plt.imshow(img.T,origin='lower',extent=[0,H1,0,H2],cmap='bone_r') # imagesc(...); axis xy: much faster than pcolor at 1024^2
   plt.plot(gridm.X[:,:,0],gridm.Y[:,:,0],color='#4DBEEE',linewidth=1.)
   plt.plot(gridm.X[:,:,0].T,gridm.Y[:,:,0].T,color='#D95319',linewidth=1.)
   plt.axis('equal'); plt.axis([gridm.xmin, gridm.xmax, gridm.ymin, gridm.ymax])
   plt.title('Adapted grid on the 1024x1024 image')

   plt.figure(8); plt.clf()
   plt.pcolormesh(gridm.X[:,:,0],gridm.Y[:,:,0],km[:,:,0],shading='auto',cmap=dmap); plt.title('Microstructure sampled on the adapted grid'); plt.colorbar()
   plt.axis('equal'); plt.axis([gridm.xmin, gridm.xmax, gridm.ymin, gridm.ymax])

   f5=plt.figure(5,figsize=(9,5.5)); plt.clf()
   plt.loglog(np.arange(1,len(errlistMA)+1),errlistMA,color=[0.4660, 0.6740, 0.1880],linewidth=1.5)
   plt.loglog(np.arange(1,len(errlist[0])+1),errlist[0],'--',color=[1., 0., 0.],linewidth=1.5)
   plt.loglog(np.arange(1,len(errlist[1])+1),errlist[1],':',color=[1., 0., 0.],linewidth=1.5)
   plt.loglog(np.arange(1,len(errlistAdapt[0])+1),errlistAdapt[0],'-',color=[0., 0., 1.],linewidth=1.5)
   plt.loglog(np.arange(1,len(errlistAdapt[1])+1),errlistAdapt[1],'-.',color=[0., 0., 1.],linewidth=1.5)
   plt.xlabel('n'); plt.ylabel('Iteration error')
   plt.legend(['Monge-Ampere','Regular grid E1','Regular grid E2','Adapted grid E1','Adapted grid E2'])
   plt.gca().tick_params(labelsize=20) # set(gca,'FontSize',20,'FontName','Times')

   plt.show()
