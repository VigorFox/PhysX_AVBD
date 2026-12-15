#pragma once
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
