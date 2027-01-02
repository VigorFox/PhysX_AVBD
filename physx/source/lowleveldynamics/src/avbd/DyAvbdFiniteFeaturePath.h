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

#ifndef DY_AVBD_FINITE_FEATURE_PATH_H
#define DY_AVBD_FINITE_FEATURE_PATH_H
#include "PxsContactGeometry.h"
#include "avbd/DyAvbdNodalShell.h"
#include <limits>

namespace physx { namespace Dy {
PX_CUDA_CALLABLE PX_INLINE PxVec3 avbdBoxCorner(const PxVec3& half,PxU32 i)
{
    return PxVec3((i&1)?half.x:-half.x,(i&2)?half.y:-half.y,(i&4)?half.z:-half.z);
}
PX_INLINE PxVec3 avbdNodalRigidVertex(const PxsContactShapeGeometry& shape,PxU32 i)
{
    switch(shape.kind)
    {
    case PxsContactShapeGeometry::eVERTICES:return shape.vertexToShape*shape.vertices[i];
    case PxsContactShapeGeometry::eBOX:return avbdBoxCorner(shape.halfExtents,i);
    case PxsContactShapeGeometry::eCAPSULE:return PxVec3(i?shape.halfExtents.x:-shape.halfExtents.x,0,0);
    default:return PxVec3(0);
    }
}
// A complete finite-feature certificate in the DCD separating axis. There
// is at most one rotating endpoint (the other is affine Particle3). Clearing
// its positive quaternion norm gives a cubic. Each Bernstein coefficient
// is minimized over ALL vertices, independently on each side: O(V0+V1),
// never a Cartesian feature product. No sampling, recursion or f64 mandate.
// The view reads the complete NP support in shape order. The two affine
// triangle alternatives use their own separating axes after the DCD axis fails.
template<class Feature,class Alternative> PX_CUDA_CALLABLE PX_INLINE bool avbdFiniteFeaturePath(
    const Feature& f,const Alternative& alternative,PxU32* visits=NULL,bool recoverOverlap=false,bool solidBox=false,const PxVec3* axis=NULL)
{
    typedef AvbdNodalReal R;typedef AvbdNodalVec3 V;typedef PxQuatT<R> Q;
    const auto convert=[](const PxVec3& p){return V(p.x,p.y,p.z);};
    const auto rotation=[](const Q& q,const V& p)
    {const V u(q.x,q.y,q.z);return p*(q.w*q.w-u.dot(u))+u*(2*u.dot(p))+u.cross(p)*(2*q.w);};
    // Anchor a plane certificate on the physical plane. Subtracting two
    // distances from last frame's elevated witness can erase a small crossing.
    const V n=convert(axis?*axis:f.normal()),origin=convert(f.shape(0).kind==PxsContactShapeGeometry::ePLANE ?
        f.shape(0).shapeToWorld.p : (f.shape(1).kind==PxsContactShapeGeometry::ePLANE ?
        f.shape(1).shapeToWorld.p : f.origin()));
    R D[3]={1,0,0};Q a(PxIdentity),b(PxIdentity),dq(0,0,0,0);
    const PxU32 rigid=f.movingSide();
    if(rigid<2)
    {
        const auto& shape=f.shape(rigid);
        const PxQuat start=(shape.shapeToWorld*shape.shapeToBody.getInverse()).q;
        const auto end=f.endPose(rigid).q;
        a=Q(start.x,start.y,start.z,start.w).getNormalized();b=Q(end.x,end.y,end.z,end.w).getNormalized();
        if(a.dot(b)<0)b=-b;dq=b-a;D[0]=a.dot(a);D[1]=2*a.dot(dq);D[2]=dq.dot(dq);
    }
    R lower[4]={},scale[4]={};
    for(PxU32 s=0;s<2;++s)
    {
        const bool view=f.soft(s);
        const auto& shape=f.shape(s);
        const PxU32 count=f.count(s);
        if(!count || count>256)return false;
        R minimum[4]={std::numeric_limits<R>::max(),std::numeric_limits<R>::max(),std::numeric_limits<R>::max(),std::numeric_limits<R>::max()};
        R maximum[4]={};const R sign=s?R(-1):R(1);
        if(!view && shape.kind==PxsContactShapeGeometry::eBOX)
        {
            // Each Bernstein coefficient is affine in local box coordinates.
            // Its extrema over all eight vertices are center +/- the sum of
            // three projected half extents. This also covers a rotating box.
            V axes[3]={V(0),V(0),V(0)};R center[4]={};
            if(s==rigid)
            {
                const PxTransform comStart=shape.shapeToWorld*shape.shapeToBody.getInverse();
                const R initial=n.dot(convert(comStart.p)-origin);
                const R travel=n.dot(convert(f.endPose(s).p)-convert(comStart.p));
                const V constant=rotation(a.getConjugate(),n),quadratic=rotation(dq.getConjugate(),n);
                const V linear=rotation(b.getConjugate(),n)-constant-quadratic;
                const V vectors[3]={constant,linear,quadratic};
                const auto& q=shape.shapeToBody.q;const Q local(q.x,q.y,q.z,q.w);
                for(PxU32 k=0;k<3;++k)
                {
                    axes[k]=local.rotateInv(vectors[k]).multiply(convert(shape.halfExtents));
                    center[k]+=initial*D[k]+vectors[k].dot(convert(shape.shapeToBody.p));
                    center[k+1]+=travel*D[k];
                }
            }
            else
            {
                const auto& q=shape.shapeToWorld.q;
                axes[0]=Q(q.x,q.y,q.z,q.w).rotateInv(n).multiply(convert(shape.halfExtents));
                center[0]=n.dot(convert(shape.shapeToWorld.p)-origin);
            }
            const V radii[4]={axes[0],axes[0]+axes[1]/3,axes[0]+(axes[1]*R(2)+axes[2])/3,axes[0]+axes[1]+axes[2]};
            const R centers[4]={center[0],center[0]+center[1]/3,center[0]+(2*center[1]+center[2])/3,
                center[0]+center[1]+center[2]+center[3]};
            for(PxU32 k=0;k<4;++k)
            {
                const auto h=radii[k].abs();const R extent=h.x+h.y+h.z;
                lower[k]+=sign*centers[k]-extent;scale[k]+=PxAbs(centers[k])+extent;
            }
            if(visits)*visits+=3;
            continue;
        }
        for(PxU32 i=0;i<count;++i)
        {
            if(visits)++*visits;
            V p0,p1;R rot[3]={};
            if(view)
            {
                p0=f.startPoint(s,i)-origin;
                p1=convert(f.endPoint(s,i))-origin;
            }
            else if(s==rigid)
            {
                const V local=convert(shape.shapeToBody.transform(f.rigidVertex(s,i)));
                p0=convert((shape.shapeToWorld*shape.shapeToBody.getInverse()).p)-origin;
                p1=convert(f.endPose(s).p)-origin;
                rot[0]=n.dot(rotation(a,local));rot[2]=n.dot(rotation(dq,local));
                rot[1]=n.dot(rotation(b,local))-rot[0]-rot[2];
            }
            else p0=p1=convert(shape.shapeToWorld.transform(f.rigidVertex(s,i)))-origin;
            if(rigid==2)
            {
                // For two affine features the separating gap is concave on
                // the segment. Both endpoints bound every intermediate pose.
                const R initial=n.dot(p0),end=n.dot(p1);
                minimum[0]=PxMin(minimum[0],sign*initial);minimum[3]=PxMin(minimum[3],sign*end);
                maximum[0]=PxMax(maximum[0],PxAbs(initial));maximum[3]=PxMax(maximum[3],PxAbs(end));
                continue;
            }
            R power[4]={};const R initial=n.dot(p0),travel=n.dot(p1-p0);
            for(PxU32 k=0;k<3;++k){power[k]+=initial*D[k]+rot[k];power[k+1]+=travel*D[k];}
            const R bernstein[4]={power[0],power[0]+power[1]/3,
                power[0]+2*power[1]/3+power[2]/3,power[0]+power[1]+power[2]+power[3]};
            for(PxU32 k=0;k<4;++k)
            {minimum[k]=PxMin(minimum[k],sign*bernstein[k]);maximum[k]=PxMax(maximum[k],PxAbs(bernstein[k]));}
        }
        for(PxU32 k=0;k<4;k+=rigid==2?3u:1u){lower[k]+=minimum[k];scale[k]+=maximum[k];}
    }
    const R radius=f.radius();
    const R denominator[4]={D[0],D[0]+D[1]/3,D[0]+2*D[1]/3+D[2]/3,D[0]+D[1]+D[2]};
    // The DCD roundoff interval admits a touching input; it is not a
    // reusable inward displacement for every new pose or DCD epoch.
    // Retain a positive float-roundoff floor when strictly separated at DCD
    // so 32-bit cancellation cannot certify a sub-micron crossing.
    const R startGap=lower[0]/denominator[0]-radius;
    const R endGuard=16*std::numeric_limits<R>::epsilon()*(scale[3]+PxAbs(radius*denominator[3]));
    // Repeatedly halving a near-touching gap can spend the last representable
    // clearance at a moving box edge. Keep the existing gap up to the guard.
    const R reserve=solidBox ? R(1) : R(.5);
    const R endFloor=startGap>R(0) ? PxMin(reserve*startGap*denominator[3],endGuard) : startGap*denominator[3];
    for(PxU32 k=0;k<4;k+=rigid==2?3u:1u)
    {
        const R gap=lower[k]-radius*denominator[k];
        const R tolerance=64*std::numeric_limits<R>::epsilon()*(scale[k]+PxAbs(radius*denominator[k]));
        if(!PxIsFinite(gap) || (axis && gap<0))return false;
        // A penetrating input cannot prove nonnegative separation at t=0.
        // Bound the entire rational path by its measured initial gap instead.
        const R floor=recoverOverlap && startGap<0 ? startGap*denominator[k] : R(0);
        if(gap < floor-tolerance || (k==3 && gap<endFloor))
        {
            const PxU32 obstacle=f.soft(0)?1u:0u;
            if(f.soft(obstacle))return alternative();
            const auto& shape=f.shape(obstacle);
            if(shape.kind!=PxsContactShapeGeometry::eBOX && shape.kind!=PxsContactShapeGeometry::eVERTICES &&
                shape.kind!=PxsContactShapeGeometry::eSPHERE)return false;
            const bool moving=rigid!=2;
            const PxTransform start=shape.shapeToWorld*shape.shapeToBody.getInverse();
            if(!moving)a=b=Q(start.q.x,start.q.y,start.q.z,start.q.w).getNormalized();
            const V rigidEnd=moving?convert(f.endPose(obstacle).p):convert(start.p);
            // The NP separating plane can travel with the rigid feature.
            // In that frame its support value is constant and every affine
            // particle path dotted with the rotating normal is cubic / |q|^2.
            const auto& orientation=shape.shapeToBody.q;
            const Q toBody(orientation.x,orientation.y,orientation.z,orientation.w);
            const V initial=a.rotateInv(obstacle==1?n:-n).getNormalized();
            const auto separates=[&](const V& local)
            {
                const V normalShape=toBody.rotateInv(local);
                R extent=0;
                if(shape.kind==PxsContactShapeGeometry::eBOX)
                    extent=normalShape.abs().dot(convert(shape.halfExtents));
                else if(shape.kind==PxsContactShapeGeometry::eVERTICES)
                {
                    if(!shape.count || shape.count>256)return false;
                    extent=-std::numeric_limits<R>::max();
                    for(PxU32 i=0;i<shape.count;++i)
                        extent=PxMax(extent,normalShape.dot(convert(f.rigidVertex(obstacle,i))));
                }
                if(visits)*visits+=shape.kind==PxsContactShapeGeometry::eBOX?3:(shape.kind==PxsContactShapeGeometry::eSPHERE?1:shape.count);
                extent+=local.dot(convert(shape.shapeToBody.p))+radius*local.magnitude();
                const V n0=rotation(a,local),n2=rotation(dq,local),n1=rotation(b,local)-n0-n2;
                const V nb=rotation(b,local);
                const auto side=1-obstacle;
                for(PxU32 i=0;i<f.count(side);++i)
                {
                    const V x=f.startPoint(side,i)-convert(start.p);
                    const V y=convert(f.endPoint(side,i))-rigidEnd;
                    const V v=y-x;
                    const R p0=x.dot(n0)-extent*D[0],p1=v.dot(n0)+x.dot(n1)-extent*D[1];
                    const R p2=v.dot(n1)+x.dot(n2)-extent*D[2];
                    const R p3=y.dot(nb)-extent*b.dot(b);
                    const R bounds[]={p0,p0+p1/3,p0+(2*p1+p2)/3,p3};
                    const R sepScale=x.abs().dot(n0.abs())+y.abs().dot(nb.abs())+PxAbs(extent)*(D[0]+b.dot(b));
                    const R sepGuard=16*std::numeric_limits<R>::epsilon()*sepScale;
                    const R floor3=p0>R(0) ? PxMin(reserve*p0,sepGuard) : R(0);
                    // A failed alternative simply leaves the original candidate
                    // unproven; never spend float roundoff as clearance.
                    for(PxU32 bi=0;bi<4;++bi)
                        if(!(bounds[bi]>=(bi==3?floor3:R(0))) || !PxIsFinite(bounds[bi]))return false;
                    if(visits)++*visits;
                }
                return true;
            };
            if(moving && dq.magnitudeSquared()>0 && separates(initial))return true;
            const PxU32 soft=1-obstacle;
            if((!moving && shape.kind==PxsContactShapeGeometry::eBOX &&
                ((f.vertexMask()&(1u<<soft))!=0 || (f.meshArity(soft)==3 && !f.vertexMask()))) ||
                (shape.kind==PxsContactShapeGeometry::eSPHERE && ((f.vertexMask()&(1u<<soft))!=0 || (f.meshArity(soft)==3 && !f.vertexMask()))))
                return alternative();
            if(shape.kind==PxsContactShapeGeometry::eSPHERE)return false;
            if(f.simulationArity(1-obstacle)!=4)return false;
            // GJK can report an edge axis even though a box face separates
            // the complete path. Test the three shape axes in its own frame.
            const V inShape=toBody.rotateInv(initial);
            for(PxU32 j=0;j<3;++j)
            {
                V face(0);face[j]=inShape[j]>=0?R(1):R(-1);
                if(separates(toBody.rotate(face)))return true;
            }
            // When a tet rolls around a fixed box edge its own face can
            // remain separating even though every fixed box face fails.
            // Affine vertex paths give a quadratic area normal. Its dot
            // product with a vertex is cubic, so four control values
            // certify the entire interval, including the opposite vertex.
            const PxU32 side=1-obstacle;
            if(moving || shape.kind!=PxsContactShapeGeometry::eBOX || f.meshArity(side)!=4 ||
                (f.vertexMask()&(1u<<side)))return false;
            V x[2][4];
            const V center=convert(shape.shapeToWorld.p),half=convert(shape.halfExtents);
            const auto& shapeRotation=shape.shapeToWorld.q;
            const Q orient(shapeRotation.x,shapeRotation.y,shapeRotation.z,shapeRotation.w);
            for(PxU32 v=0;v<4;++v)
            {
                x[0][v]=orient.rotateInv(f.startPoint(side,v)-center);
                x[1][v]=orient.rotateInv(convert(f.endPoint(side,v))-center);
            }
            for(PxU32 v=0;v<4;++v)
            {
                const PxU32 i=(v+1)%4,j=(v+2)%4,last=(v+3)%4;
                const V e0=x[0][j]-x[0][i],f0=x[0][last]-x[0][i],e1=x[1][j]-x[1][i],f1=x[1][last]-x[1][i];
                V n0=e0.cross(f0),n1=(e0.cross(f1)+e1.cross(f0))*R(.5),n2=e1.cross(f1);
                if(n0.dot(x[0][v]-x[0][i])<0){n0=-n0;n1=-n1;n2=-n2;}
                const V axes[]={n0,(n0+n1*R(2))/3,(n1*R(2)+n2)/3,n2};
                const auto controls=[&](const V& p0,const V& p1,R (&out)[4])
                {
                    out[0]=n0.dot(p0);out[1]=(n0.dot(p1)+2*n1.dot(p0))/3;
                    out[2]=(2*n1.dot(p1)+n2.dot(p0))/3;out[3]=n2.dot(p1);
                };
                R plane[4],interior[4];controls(x[0][i],x[1][i],plane);
                controls(x[0][v]-x[0][i],x[1][v]-x[1][i],interior);
                bool clear=true;
                for(PxU32 t=0;t<4 && clear;++t)
                {
                    const R support=axes[t].abs().dot(half)+(radius>0?radius*axes[t].magnitude():0);
                    clear=interior[t]>0 && plane[t]>=support && PxIsFinite(plane[t]) && PxIsFinite(interior[t]);
                }
                if(visits)*visits+=4;
                if(clear)return true;
            }
            return false;
        }
    }
    return true;
}
} }
#endif
