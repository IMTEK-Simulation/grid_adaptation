# ------------------------------------------------------------------------------
# SaltyFFTbox -- Python translation of the original Matlab/Octave code
# Python translation generated with Claude (Anthropic AI assistant)
# Original authors: Cédric Bellis  <bellis@lma.cnrs-mrs.fr>
#                   Renaud Ferrier <renaud.ferrier@emse.fr>
# Copyright (c) 2024 Cédric Bellis and Renaud Ferrier -- MIT License (see LICENSE)
# If you use SaltyFFTbox for your research, please cite:
#   C. Bellis and R. Ferrier, https://hal.science/hal-04211416v2/
# ------------------------------------------------------------------------------

# Minimal reader for NumPy .npy files (Matlab/Octave compatible)
# Supports npy format versions 1.x/2.x/3.x, little-endian numeric dtypes and
# both C (row-major) and Fortran (column-major) ordering.
#
# @input
#  filename : path to the .npy file
#
# @output
#  arr : array (double) such that arr[i,j,...] == a[i,j,...] in NumPy

import re
import numpy as np

def readNPY( filename ):

   try:
      fid = open(filename,'rb')
   except OSError:
      raise IOError('readNPY: cannot open file %s' % filename)

   with fid:
      magic = fid.read(6)
      if magic[1:6] != b'NUMPY':
         raise ValueError('readNPY: %s is not a .npy file' % filename)
      ver = np.frombuffer(fid.read(2),dtype=np.uint8)
      if ver[0]==1:
         hlen = int(np.frombuffer(fid.read(2),dtype='<u2')[0])
      else:
         hlen = int(np.frombuffer(fid.read(4),dtype='<u4')[0])
      hdr = fid.read(hlen).decode('latin1')

      # dtype
      tok = re.findall(r"'descr'\s*:\s*'([^']*)'",hdr)
      descr = tok[0]
      if descr[0]=='>':
         raise ValueError('readNPY: big-endian data is not supported')
      precs = {'f8':'<f8','f4':'<f4','i8':'<i8','i4':'<i4','i2':'<i2','i1':'i1',
               'u8':'<u8','u4':'<u4','u2':'<u2','u1':'u1','b1':'u1'}
      if descr[1:] in precs:
         prec = precs[descr[1:]]
      else:
         raise ValueError('readNPY: unsupported dtype %s' % descr)

      # ordering
      fortranOrder = re.search(r"'fortran_order'\s*:\s*True",hdr) is not None

      # shape
      tok = re.findall(r"'shape'\s*:\s*\(([^\)]*)\)",hdr)
      parts = tok[0].split(',')
      shape = []
      for p in parts:
         if p.strip() != '':
            shape.append(int(p.strip()))
      if len(shape)==0: shape = [1]
      if len(shape)==1: shape = shape+[1]

      data = np.fromfile(fid,dtype=prec,count=int(np.prod(shape))).astype(float)

   if fortranOrder:
      arr = np.reshape(data,shape,order='F')
   else:
      arr = np.reshape(data,shape[::-1],order='F')
      arr = np.transpose(arr,list(range(len(shape)-1,-1,-1)))

   return arr
