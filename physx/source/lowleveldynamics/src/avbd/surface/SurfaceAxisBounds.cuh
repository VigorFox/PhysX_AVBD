// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//  * Neither the name of NVIDIA CORPORATION nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ''AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
// PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
// OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// Copyright (c) 2008-2026 NVIDIA Corporation. All rights reserved.

#ifndef DY_AVBD_SURFACE_AXIS_BOUNDS_CUH
#define DY_AVBD_SURFACE_AXIS_BOUNDS_CUH
// Fixed corner counts allow register-resident support intervals. Both axis signs
// use the same dot products. Their separation and tie ordering are unchanged.
template<unsigned split,unsigned size>
AVBD_SHEET_FN bool trySurfaceAxis(PxVec3 n,const PxVec3* x,const PxVec3* y,
    float freeRadius,SurfacePairAxis& best)
{
    const float len=n.magnitude();
    if(!(len>0))return false;
    n/=len;
    float minX[2]={PX_MAX_F32,PX_MAX_F32},maxX[2]={-PX_MAX_F32,-PX_MAX_F32};
    float minY[2]={PX_MAX_F32,PX_MAX_F32},maxY[2]={-PX_MAX_F32,-PX_MAX_F32};
    #if defined(__CUDACC__)
    #pragma unroll
    #endif
    for(PxU32 k=0;k<size;++k){
        const unsigned side=k<split?0:1;
        const float u=n.dot(x[k]),v=n.dot(y[k]);
        minX[side]=PxMin(minX[side],u);maxX[side]=PxMax(maxX[side],u);
        minY[side]=PxMin(minY[side],v);maxY[side]=PxMax(maxY[side],v);
    }
    #if defined(__CUDACC__)
    #pragma unroll
    #endif
    for(unsigned side=0;side<2;++side){
        const float a=side?-maxX[0]:minX[0], b=side?-minX[1]:maxX[1];
        const float c=side?-maxY[0]:minY[0], d=side?-minY[1]:maxY[1];
        const float room=PxMin(a,c)-PxMax(b,d);
        if(room>freeRadius)return true;
        if(a>b && (a-b>best.gap || (a-b==best.gap && room>best.room)))
            best={side?-n:n,a,b,c,d,room,a-b};
    }
    return false;
}

#endif // DY_AVBD_SURFACE_AXIS_BOUNDS_CUH
