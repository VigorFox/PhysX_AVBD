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

#ifndef DY_AVBD_NODAL_VOLUME_H
#define DY_AVBD_NODAL_VOLUME_H
#include "avbd/DyAvbdNodalShell.h"

namespace physx { namespace Dy {

// Compact 40-byte tetrahedron shape-gradient rest table (shape[0] = -(s1 + s2 + s3) is implicit).
// Fits AvbdNodalVolumeElement (60 B) inside a single 64-byte cache line.
template<class T> struct AvbdNodalVolumeRestT
{
    PxVec3T<T> shape[3]; // shape gradients for corners 1, 2, 3 (corner 0 = -(shape[0]+shape[1]+shape[2]))
    T volume;

    PX_CUDA_CALLABLE PX_FORCE_INLINE PxVec3T<T> cornerShape(PxU32 corner) const
    {
        return (corner == 0u) ? -(shape[0] + shape[1] + shape[2]) : shape[corner - 1u];
    }
};
typedef AvbdNodalVolumeRestT<AvbdNodalReal> AvbdNodalVolumeRest;

// Same published determinant domain as the rigid tet path. Already compressed
// authored states can recover from their starting determinant.
template<class T> PX_CUDA_CALLABLE PX_FORCE_INLINE T avbdNodalVolumeLowerBound(T startJ)
{
    return PxMin(T(.05),startJ);
}

template<class T> PX_CUDA_CALLABLE inline bool avbdNodalVolumePath(const AvbdNodalVolumeRestT<T>& rest,
    const PxVec3T<T>* start,const PxVec3T<T>* end)
{
    const T inverseDet=rest.shape[0].dot(rest.shape[1].cross(rest.shape[2]));
    const PxVec3T<T> e00=start[1]-start[0], e01=start[2]-start[0], e02=start[3]-start[0];
    const PxVec3T<T> e10=end[1]-end[0],     e11=end[2]-end[0],     e12=end[3]-end[0];
    const auto l1=[](const PxVec3T<T>& v){return PxAbs(v.x)+PxAbs(v.y)+PxAbs(v.z);};
    const T product=PxMax(l1(e00),l1(e10))*PxMax(l1(e01),l1(e11))*PxMax(l1(e02),l1(e12));
    const PxVec3T<T> c00=e01.cross(e02);
    const PxVec3T<T> c01=e01.cross(e12);
    const PxVec3T<T> c10=e11.cross(e02);
    const PxVec3T<T> c11=e11.cross(e12);
    const PxVec3T<T> cMid=c01+c10;
    const T invDetThird=inverseDet*(T(1)/T(3));
    const T coeff[4]={
        e00.dot(c00)*inverseDet,
        (e10.dot(c00)+e00.dot(cMid))*invDetThird,
        (e00.dot(c11)+e10.dot(cMid))*invDetThird,
        e10.dot(c11)*inverseDet
    };
    // Device code cannot call the host implementation of numeric_limits.
    const T epsilon=sizeof(T)==sizeof(PxF32)?T(PX_EPS_F32):T(PX_EPS_F64);
    const T roundoff=T(64)*epsilon*product*PxAbs(inverseDet);
    const T minimum=avbdNodalVolumeLowerBound(coeff[0]);
    for(PxU32 i=0;i<4;++i)
        if(!PxIsFinite(coeff[i]) || !(coeff[i]>roundoff) || coeff[i]<minimum-roundoff)return false;
    return true;
}

template<class T> PX_CUDA_CALLABLE inline PxMat33T<T> avbdVolumeGradient(
    const AvbdNodalVolumeRestT<T>& rest,const PxVec3T<T>* x)
{
    const PxVec3T<T> a=x[1]-x[0],b=x[2]-x[0],c=x[3]-x[0];
    return PxMat33T<T>(a*rest.shape[0].x+b*rest.shape[1].x+c*rest.shape[2].x,
              a*rest.shape[0].y+b*rest.shape[1].y+c*rest.shape[2].y,
              a*rest.shape[0].z+b*rest.shape[1].z+c*rest.shape[2].z);
}
template<class T> PX_CUDA_CALLABLE inline PxMat33T<T> avbdVolumeCofactor(const PxMat33T<T>& F)
{
    return PxMat33T<T>(F.column1.cross(F.column2),F.column2.cross(F.column0),F.column0.cross(F.column1));
}

// Stable Neo-Hookean density, shifted to zero at rest:
// mu/2 (||F||^2 - 3) - mu (J - 1) + (lambda+mu)/2 (J - 1)^2.
// The lambda+mu coefficient recovers the authored Lame lambda at small strain.
// With one moving node J is affine, so the 3x3 Hessian below is exact and SPD
// for physical Lame coefficients. Inverted elements are outside the domain.
// This kernel consumes only cooked shape gradients and current four supports.
template<class T> PX_CUDA_CALLABLE inline AvbdNodalShellSampleT<T> avbdSampleNodalVolume(
    const AvbdNodalVolumeRestT<T>& rest,const PxVec3T<T>* x,T mu,T lambda,PxU32 corner,const T* weights=NULL,
    const PxMat33T<T>* startMetric=NULL,T viscosity=T(0),AvbdNodalWorkT<T>* work=NULL)
{
    typedef PxVec3T<T> V;typedef PxMat33T<T> M;
    AvbdNodalShellSampleT<T> out;
    if(!(rest.volume>0 && mu>0 && lambda+T(2)*mu/T(3)>0))return out;
    for(PxU32 i=0;i<4;++i)if(!x[i].isFinite())return out;
    const M F=avbdVolumeGradient(rest,x),cof=avbdVolumeCofactor(F);
    const T J=F.column0.dot(cof.column0),d=J-T(1);
    out.areaRatio=J;
    if(!(J>0))return out;
    const T norm=F.column0.magnitudeSquared()+F.column1.magnitudeSquared()+F.column2.magnitudeSquared();
    const T bulk=lambda+mu;
    out.energy=rest.volume*(T(.5)*mu*(norm-T(3))-mu*d+T(.5)*bulk*d*d);
    if(corner<4 || weights)
    {
        V s(0);if(weights){for(PxU32 i=0;i<4;++i)s+=rest.cornerShape(i)*weights[i];}
        else s=rest.cornerShape(corner);
        const V g=cof*s;
        out.gradient=(F*s*mu+g*(bulk*d-mu))*rest.volume;
        out.metric=M(PxIdentity)*(mu*s.magnitudeSquared()*rest.volume)+
            avbdNodalOuter(g,g)*(bulk*rest.volume);
    }
    if(startMetric)
    {
        // Kelvin-Voigt work in Green strain relative to the common DCD pose.
        // Translation and any finite rigid rotation preserve the metric.
        const M diff=(F.getTranspose()*F-*startMetric)*T(.5);
        const T tr=diff[0].x+diff[1].y+diff[2].z,scale=viscosity*rest.volume;
        const M stress=diff*(2*mu)+M(PxIdentity)*(lambda*tr);
        out.energy+=scale*(mu*(diff[0].magnitudeSquared()+diff[1].magnitudeSquared()+diff[2].magnitudeSquared())+
            T(.5)*lambda*tr*tr);
        if(corner<4 || weights)
        {
            V s(0);if(weights)for(PxU32 i=0;i<4;++i)s+=rest.cornerShape(i)*weights[i];else s=rest.cornerShape(corner);
            const V fs=F*s;const T ss=s.magnitudeSquared();
            out.gradient+=F*(stress*s)*scale;
            out.metric+=(F*F.getTranspose()*(mu*ss)+avbdNodalOuter(fs,fs)*(mu+lambda))*scale;
            if(work)
            {
                work->geometric=scale*s.dot(stress*s);
                work->cubic=fs*(scale*(mu+T(.5)*lambda)*ss);
                work->quartic=scale*(mu*T(.25)+lambda*T(.125))*ss*ss;
            }
        }
    }
    out.valid=PxIsFinite(out.energy) && out.gradient.isFinite() && out.metric.column0.isFinite() &&
        out.metric.column1.isFinite() && out.metric.column2.isFinite();
    return out;
}

// Symmetric 3x3 compliance matrix stored in 6 scalars to minimize GPU register pressure.
template<class T> struct AvbdSym3T
{
    T xx, xy, xz, yy, yz, zz;
    PX_CUDA_CALLABLE PX_FORCE_INLINE AvbdSym3T() : xx(0), xy(0), xz(0), yy(0), yz(0), zz(0) {}
    PX_CUDA_CALLABLE PX_FORCE_INLINE void addOuter(const PxVec3T<T>& v, T s)
    {
        const T sx = v.x * s, sy = v.y * s, sz = v.z * s;
        xx += sx * v.x; xy += sx * v.y; xz += sx * v.z;
        yy += sy * v.y; yz += sy * v.z; zz += sz * v.z;
    }
    PX_CUDA_CALLABLE PX_FORCE_INLINE PxVec3T<T> mul(const PxVec3T<T>& v) const
    {
        return PxVec3T<T>(xx * v.x + xy * v.y + xz * v.z,
                          xy * v.x + yy * v.y + yz * v.z,
                          xz * v.x + yz * v.y + zz * v.z);
    }
    PX_CUDA_CALLABLE PX_FORCE_INLINE PxMat33T<T> rightMul(const PxMat33T<T>& M) const
    {
        return PxMat33T<T>(
            M.column0 * xx + M.column1 * xy + M.column2 * xz,
            M.column0 * xy + M.column1 * yy + M.column2 * yz,
            M.column0 * xz + M.column1 * yz + M.column2 * zz);
    }
    PX_CUDA_CALLABLE PX_FORCE_INLINE AvbdSym3T<T> operator-(const AvbdSym3T<T>& o) const
    {
        AvbdSym3T<T> r;
        r.xx = xx - o.xx; r.xy = xy - o.xy; r.xz = xz - o.xz;
        r.yy = yy - o.yy; r.yz = yz - o.yz; r.zz = zz - o.zz;
        return r;
    }
    PX_CUDA_CALLABLE PX_FORCE_INLINE bool invertShifted(T mu, AvbdSym3T<T>& inv) const
    {
        const T a00 = T(1) + mu * xx, a01 = mu * xy, a02 = mu * xz;
        const T a11 = T(1) + mu * yy, a12 = mu * yz, a22 = T(1) + mu * zz;
        const T c00 = a11 * a22 - a12 * a12;
        const T c01 = a02 * a12 - a01 * a22;
        const T c02 = a01 * a12 - a02 * a11;
        const T det = a00 * c00 + a01 * c01 + a02 * c02;
        if(!(det > T(0) && PxIsFinite(det))) return false;
        const T invDet = T(1) / det;
        inv.xx = c00 * invDet;
        inv.xy = c01 * invDet;
        inv.xz = c02 * invDet;
        inv.yy = (a00 * a22 - a02 * a02) * invDet;
        inv.yz = (a01 * a02 - a00 * a12) * invDet;
        inv.zz = (a00 * a11 - a01 * a01) * invDet;
        return true;
    }
};

// One material row, four point masses. Eliminating the three translations
// per vertex yields dF=-dP A, A=V dt^2 sum_i w_i s_i s_i^T. The same
// positive material tangent as the nodal diagonal gives
//   dP (I+mu A) + bulk C (C : dP A) = P(F)-P_old.
// Three right hand sides share one 3x3 inverse. The determinant term is
// rank one. The stored stress is this row's contribution to the current
// primal iterate, never a second contact history or a post-step impulse.
template<class T> PX_CUDA_CALLABLE inline T avbdVolumeDot(const PxMat33T<T>& a,const PxMat33T<T>& b)
{
    return a.column0.dot(b.column0)+a.column1.dot(b.column1)+a.column2.dot(b.column2);
}
template<class T> PX_CUDA_CALLABLE inline bool avbdVolumeStressStepMetrics(
    const AvbdNodalVolumeRestT<T>& e, const PxVec3T<T>* x,
    T mu, T lambda, const PxMat33T<T>& previous, PxMat33T<T>& change,
    const AvbdSym3T<T>& At, bool splitNormal, const AvbdSym3T<T>& An, const PxVec3T<T>& normal,
    bool allowInvertedIterate = false, const PxVec3T<T>* xStart = NULL, T viscosity = T(0))
{
    typedef PxMat33T<T> M;
    typedef PxVec3T<T> V;
    M R=avbdVolumeGradient(e,x);
    const M C=avbdVolumeCofactor(R);
    const T J=R.column0.dot(C.column0), bulk=lambda+mu;
    if(!PxIsFinite(J) || (!allowInvertedIterate && !(J>T(0)))) return false;
    M viscStress(PxZero);
    T muEff = mu;
    T bulkEff = bulk;
    if(xStart && viscosity > T(0))
    {
        // Rotation-invariant Kelvin-Voigt viscous 1st Piola stress: F * (2*mu*dE + lambda*tr(dE)*I) * visc
        const M F0 = avbdVolumeGradient(e, xStart);
        const M dE = (R.getTranspose() * R - F0.getTranspose() * F0) * T(.5);
        const T tr = dE.column0.x + dE.column1.y + dE.column2.z;
        M S = dE * (T(2) * mu);
        S.column0.x += lambda * tr;
        S.column1.y += lambda * tr;
        S.column2.z += lambda * tr;
        viscStress = (R * S) * viscosity;
        // Exact SPD upper-bound tangent for F * S(F) so Gauss-Seidel never overshoots under impact.
        const T f2 = PxMax(T(1), (R.column0.magnitudeSquared() + R.column1.magnitudeSquared() + R.column2.magnitudeSquared()) * T(1.0 / 3.0));
        const T sFrob = PxSqrt(avbdVolumeDot(S, S));
        muEff = mu + (T(2) * mu * f2 + sFrob) * viscosity;
        bulkEff = bulk + (lambda + T(2) * mu) * f2 * viscosity;
    }
    AvbdSym3T<T> Bt;
    if(!At.invertShifted(muEff, Bt)) return false;
    // Reuse R in place for residual P(F) + P_visc(F, F0) - previous.
    const T cScale=bulk*(J-T(1))-mu;
    R.column0=R.column0*mu+C.column0*cScale+viscStress.column0-previous.column0;
    R.column1=R.column1*mu+C.column1*cScale+viscStress.column1-previous.column1;
    R.column2=R.column2*mu+C.column2*cScale+viscStress.column2-previous.column2;
    M D=Bt.rightMul(R), G=Bt.rightMul(C);
    V dca(T(0));
    if(splitNormal)
    {
        AvbdSym3T<T> Bn;
        if(!An.invertShifted(muEff, Bn)) return false;
        const AvbdSym3T<T> diff=Bn-Bt;
        const V cn(C.column0.dot(normal), C.column1.dot(normal), C.column2.dot(normal));
        const V rn(R.column0.dot(normal), R.column1.dot(normal), R.column2.dot(normal));
        const V dr=diff.mul(rn), dg=diff.mul(cn);
        D.column0+=normal*dr.x; D.column1+=normal*dr.y; D.column2+=normal*dr.z;
        G.column0+=normal*dg.x; G.column1+=normal*dg.y; G.column2+=normal*dg.z;
        dca=(An-At).mul(cn);
    }
    // Stream columns of ca = C*At + outer(normal, dca) without holding a 9-scalar matrix.
    const V ca0=C.column0*At.xx+C.column1*At.xy+C.column2*At.xz+normal*dca.x;
    const V ca1=C.column0*At.xy+C.column1*At.yy+C.column2*At.yz+normal*dca.y;
    const V ca2=C.column0*At.xz+C.column1*At.yz+C.column2*At.zz+normal*dca.z;
    const T caG=ca0.dot(G.column0)+ca1.dot(G.column1)+ca2.dot(G.column2);
    const T denom=T(1)+bulkEff*caG;
    if(!(denom>T(0) && PxIsFinite(denom))) return false;
    const T caD=ca0.dot(D.column0)+ca1.dot(D.column1)+ca2.dot(D.column2);
    const T alpha=bulkEff*caD/denom;
    change.column0=D.column0-G.column0*alpha;
    change.column1=D.column1-G.column1*alpha;
    change.column2=D.column2-G.column2*alpha;
    return change.column0.isFinite() && change.column1.isFinite() && change.column2.isFinite();
}
template<class T> PX_CUDA_CALLABLE inline bool avbdVolumeStressStep(
    const AvbdNodalVolumeRestT<T>& e, const PxVec3T<T>* x, const T* weight,
    T mu,T lambda, const PxMat33T<T>& previous,PxMat33T<T>& change,
    PxU32 constrained=0,const PxVec3T<T>& normal=PxVec3T<T>(0),PxU32 stickMask=0)
{
    AvbdSym3T<T> At;
    for(PxU32 j=0;j<4;++j)
        if(!(stickMask & (1u<<j))) At.addOuter(e.cornerShape(j), weight[j]);
    const PxU32 slideOnly=constrained & ~stickMask;
    AvbdSym3T<T> An;
    if(slideOnly)
    {
        for(PxU32 j=0;j<4;++j)
            if(!(constrained & (1u<<j))) An.addOuter(e.cornerShape(j), weight[j]);
    }
    return avbdVolumeStressStepMetrics(e, x, mu, lambda, previous, change, At, slideOnly!=0, An, normal);
}


struct AvbdNodalVolumeArgs
{
    const AvbdNodalVolumeRest* rest;
    const AvbdNodalVec3* positions;
    AvbdNodalReal mu,lambda;
    PxU32 corner;
    AvbdNodalShellSampleT<AvbdNodalReal>* output;
    const AvbdNodalReal* weights=NULL;
    const AvbdNodalMat33* startMetric=NULL;
    AvbdNodalReal viscosity=0;
    AvbdNodalWorkT<AvbdNodalReal>* work=NULL;
};
struct AvbdNodalVolumeElement : AvbdNodalVolumeRest
{
    PxU32 nodes[4];
    AvbdNodalReal inverseDet;
};
struct AvbdNodalVolumeMaterial
{
    const AvbdNodalVolumeElement* rest;
    AvbdNodalReal mu,lambda;
    AvbdNodalReal minimumJ=0;
    PxU32 metricIndex=PX_MAX_U32;
    AvbdNodalReal viscosity=0;
};
} }
#endif
