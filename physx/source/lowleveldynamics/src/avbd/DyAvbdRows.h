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

#ifndef DY_AVBD_ROWS_H
#define DY_AVBD_ROWS_H
#include "foundation/PxArray.h"
#include "foundation/PxVec3.h"
#include "foundation/PxAssert.h"
namespace physx { namespace Dy {
struct ArticulationJointCore;
enum AvbdRowFlag
{
	eAVBD_ROW_UNILATERAL = 1 << 0,
	eAVBD_ROW_CONTACT = 1 << 1,
	eAVBD_ROW_INACTIVE = 1 << 2,
	eAVBD_ROW_DRIVE = 1 << 3,
	// The row owns heterogeneous supports in mBlocks/mRowSupports.  This is not
	// a soft-pair policy bit: world/soft, soft/rigid and soft/soft rows all use
	// the same block-row contract.
	eAVBD_ROW_HETEROGENEOUS = 1 << 4,
	// Compatibility spelling for code that only distinguishes the rigid-only
	// evaluator from the heterogeneous evaluator.  New producers use the name
	// above so the IR does not encode a scene/contact-family owner.
	eAVBD_ROW_SOFT_PAIR = eAVBD_ROW_HETEROGENEOUS,
	eAVBD_ROW_FRESH = 1 << 5,
	eAVBD_ROW_OUTPUT_FORCE = 1 << 6,
	// Three bilateral translation rows compiled as one point-coincidence block.
	eAVBD_ROW_POINT_LOCK = 1 << 7
};

enum AvbdRowKernel
{
	eAVBD_ROW_KERNEL_CONSTRAINT = 0,
	eAVBD_ROW_KERNEL_TRIANGLE_DOMAIN,
	eAVBD_ROW_KERNEL_CONTACT_FRAME,
	eAVBD_ROW_KERNEL_FINITE_SPRING,
    eAVBD_ROW_KERNEL_NP_CONTACT,
    eAVBD_ROW_KERNEL_NODAL_SHELL,
    eAVBD_ROW_KERNEL_NODAL_VOLUME,
    eAVBD_ROW_KERNEL_ATTACHMENT,
    eAVBD_ROW_KERNEL_NODAL_CONTACT
};

PX_FORCE_INLINE bool avbdIsNodalMaterial(PxU32 kernel)
{return kernel==eAVBD_ROW_KERNEL_NODAL_SHELL || kernel==eAVBD_ROW_KERNEL_NODAL_VOLUME;}

// Persistent common IR. The two rigid endpoints occupy the same eight bytes
// as a two-entry support slice; heterogeneous supports use the common CSR.
struct AvbdRow
{
    PxU32 geometryIndex; // 1-based typed geometry/material payload; zero: none.
    PxU32 supportStart;
    PxU32 scalarIndex; // 1-based; finite frame/tet materials have no scalar state.
    PxU32 bodyA,bodyB;
    PxU16 supportCount;
    PxU8 kernelId,flags;
    AvbdRow& header(){return *this;}
    const AvbdRow& header() const {return *this;}
};
// Trivially copyable 3-float vector so disjoint contact/joint payloads can live
// inside a standard ISO C++11 POD union with zero constructor/aliasing overhead.
struct AvbdRowVec3
{
	PxReal x, y, z;
	PX_FORCE_INLINE AvbdRowVec3& operator=(const PxVec3& v) { x = v.x; y = v.y; z = v.z; return *this; }
	PX_FORCE_INLINE operator PxVec3() const { return PxVec3(x, y, z); }
	PX_FORCE_INLINE PxVec3 vec() const { return PxVec3(x, y, z); }
	PX_FORCE_INLINE PxReal dot(const PxVec3& v) const { return x * v.x + y * v.y + z * v.z; }
	PX_FORCE_INLINE PxVec3 cross(const PxVec3& v) const
	{ return PxVec3(y * v.z - z * v.y, z * v.x - x * v.z, x * v.y - y * v.x); }
	PX_FORCE_INLINE PxVec3 operator-() const { return PxVec3(-x, -y, -z); }
	PX_FORCE_INLINE PxVec3 operator*(PxReal s) const { return PxVec3(x * s, y * s, z * s); }
	PX_FORCE_INLINE PxVec3 operator+(const PxVec3& v) const { return PxVec3(x + v.x, y + v.y, z + v.z); }
	PX_FORCE_INLINE PxVec3 operator-(const PxVec3& v) const { return PxVec3(x - v.x, y - v.y, z - v.z); }
	PX_FORCE_INLINE bool isZero() const { return x == 0.0f && y == 0.0f && z == 0.0f; }
	PX_FORCE_INLINE PxReal magnitudeSquared() const { return x * x + y * y + z * z; }
};
PX_FORCE_INLINE PxVec3 operator*(PxReal s, const AvbdRowVec3& v) { return PxVec3(v.x * s, v.y * s, v.z * s); }
PX_FORCE_INLINE PxVec3 operator-(const PxVec3& a, const AvbdRowVec3& b) { return PxVec3(a.x - b.x, a.y - b.y, a.z - b.z); }
PX_FORCE_INLINE PxVec3 operator+(const PxVec3& a, const AvbdRowVec3& b) { return PxVec3(a.x + b.x, a.y + b.y, a.z + b.z); }

// Compact cache-line-aligned payload for scalar constraints and contacts (168 B, down from 280 B).
// Never allocated for finite frame/tet rows. Bytes 0..127 (2 cache lines) hold the complete hot
// primal + dual working set for both rigid contacts and rigid joints; contact-only and joint-only
// fields alias cleanly in a standard POD union, and redundant t1 = n.cross(t0) is computed on demand.
struct AvbdScalarRowPayload
{
	struct ContactPayload
	{
		// Cache line 1 (bytes 64..127): hot contact primal + dual loop state.
		AvbdRowVec3 t0;
		PxReal mu;
		PxReal lambdaT0;
		PxReal lambdaT1;
		PxReal rhoT0;
		PxReal rhoT1;
		PxReal tangentC0;
		PxReal tangentC1;
		// Step-invariant cached quantity avoiding redundant quaternion rotations in hot loops.
		AvbdRowVec3 startRelAnchor;
		// Contact geometry offset (processed separation/rest distance).
		PxReal contactOffset;
		// Heterogeneous (backend-DCD) rows only: OGC offset radius (0 for rigid NP rows).
		PxReal contactRadius;
		// Curvature of the geometric contact energy (separate from AL penalty rho).
		PxReal contactStiffness;
		// Cache line 2 (bytes 128..155): prep / non-coincident OGC arms / velocity restitution.
		// Current DCD feature anchors are immutable geometry data for the OGC region.
		AvbdRowVec3 ogcRA;
		AvbdRowVec3 ogcRB;
		PxReal restitution;
	};

	struct JointPayload
	{
		// Cache line 1 (bytes 64..127): hot joint primal + dual loop state.
		AvbdRowVec3 jLinA;
		// solverPrep geometricError at the current linearization pose (pLin/qLin).
		PxReal CLin;
		AvbdRowVec3 jAngA;
		PxReal cachedInvMobility;
		AvbdRowVec3 jLinB;
		PxReal driveStiffness;
		AvbdRowVec3 jAngB;
		PxReal driveDampingOverDt;
		// Cache line 2 (bytes 128..152): articulation / drive / point-lock fields.
		// Inbound artic 1D: geometric C/J from current parent/child poses. NULL for solverPrep rows.
		const ArticulationJointCore* articJoint;
		PxReal articTarget;
		PxReal driveVelocityTarget;
		PxReal cachedPointMinMass;
		PxReal cachedPointMaxMass;
		// A Px1D spring/drive is a physical force objective, not a hard-row AL multiplier.
		PxU8 accelerationDrive;
	};

	// Cache line 0 (bytes 0..63): common hot header for all scalar rows.
	PxVec3 n;
	PxReal C0;
	PxVec3 rA;
	PxReal lambda;
	PxVec3 rB;
	PxReal rho;
	PxReal minLambda;
	PxReal maxLambda;
	// Compiled material ownership: geometry normal is always Position-AL;
	// passive tangents participate only when this row's velocity program gives
	// Position-AL (or a later pose-residual owner) that source.
	PxU8 positionTangent;
	// Endpoint bits for analytic spherical normal supports.
	PxU8 sphereSupports;
	PxU8 startRelAnchorValid; // bit 0: startRelAnchor valid; bit 1: rA==ogcRA && rB==ogcRB
	PxU8 cachedMobilityValid; // 1: cachedInvMobility/pointMass valid
	PxU8 mixedPoint; // Point equality with additional angular rows in the same joint.
	PxU8 articAxis;
	PxU8 articFlip;
	// Evaluate C0 + J * (pose - step start) for frozen solverPrep coordinates.
	PxU8 integratedMotion;

	// Cache lines 1..2 (bytes 64..159): disjoint contact vs joint payload (96 bytes).
	union
	{
		ContactPayload c;
		JointPayload j;
	};

	// Tail (bytes 160..167): rigid NP point impulse or attachment force writeback pointer.
	PxReal* reactionOutput;

	PX_FORCE_INLINE PxVec3 tangent1() const { return n.cross(c.t0.vec()); }
};
PX_COMPILE_TIME_ASSERT(sizeof(AvbdScalarRowPayload) == 168u);

// Short-lived views never escape a synchronous solve/preparation operation.
// Const views preserve read-only access to both header and numerical payload.
template<class Header,class Scalar> class AvbdRowView
{
    Header* mHeader;
    Scalar* mPayload;
public:
    AvbdRowView(Header& h,Scalar* s) : mHeader(&h),mPayload(s) {}
    template<class H,class S> AvbdRowView(const AvbdRowView<H,S>& v) : AvbdRowView(v.header(),v.payload()) {}
    Header& header() const {return *mHeader;}
    Scalar* payload() const {return mPayload;}
    bool hasScalar() const {return mPayload!=NULL;}
    Scalar& scalar() const {PX_ASSERT(mPayload);return *mPayload;}
};
typedef AvbdRowView<AvbdRow,AvbdScalarRowPayload> AvbdRowRef;
typedef AvbdRowView<const AvbdRow,const AvbdScalarRowPayload> AvbdRowConstRef;

// Owned transient preparation packet. It is consumed by append, not retained
// beside the compact program. This also supports explicit diagnostic copying.
struct AvbdRowBuilder : AvbdRow
{
    AvbdScalarRowPayload value;
    AvbdRowBuilder() = default;
    template<class H,class S> AvbdRowBuilder(const AvbdRowView<H,S>& row)
        : AvbdRow(row.header()),value(row.hasScalar()?row.scalar():AvbdScalarRowPayload{}) {}
    AvbdScalarRowPayload& scalar() {return value;}
    const AvbdScalarRowPayload& scalar() const {return value;}
    operator AvbdRowRef() {return AvbdRowRef(*this,&value);}
    operator AvbdRowConstRef() const {return AvbdRowConstRef(*this,&value);}
};

class AvbdRows
{
    PxArray<AvbdRow> mHeaders;
    PxArray<AvbdScalarRowPayload> mScalars;
public:
    PxU32 size() const {return mHeaders.size();}
    bool empty() const {return mHeaders.empty();}
    void reserve(PxU32 count) {mHeaders.reserve(count);mScalars.reserve(count);}
    bool reuseScalarSlots(PxU32 base, PxU32 count, bool exactEnd = true) const
    {
        if(exactEnd ? (base + count != mHeaders.size()) : (base + count > mHeaders.size())) return false;
        if(!count) return true;
        const PxU32 first = mHeaders[base].scalarIndex;
        const PxU32 last = mHeaders[base + count - 1].scalarIndex;
        return first > 0 && (!exactEnd || last == mScalars.size()) && (last - first + 1) == count;
    }
    bool appendScalarSlots(PxU32 count)
    {
        const PxU32 hBase=mHeaders.size(), sBase=mScalars.size();
        if(!mHeaders.resizeUninitialized(hBase+count) || !mScalars.resizeUninitialized(sBase+count))
            return false;
        for(PxU32 i=0;i<count;++i) mHeaders[hBase+i].scalarIndex=sBase+i+1;
        return true;
    }
    void writeScalar(PxU32 index,const AvbdRowBuilder& source)
    {
        const PxU32 sIdx=mHeaders[index].scalarIndex;
        PX_ASSERT(sIdx>0);
        AvbdRow h=source;
        h.scalarIndex=sIdx;
        mHeaders[index]=h;
        mScalars[sIdx-1]=source.scalar();
    }
    bool appendMaterialSlots(PxU32 count) {return mHeaders.resize(size()+count);}
    void clear() {mHeaders.clear();mScalars.clear();}
    void truncate(PxU32 count)
    {
        PX_ASSERT(count<=size());
        if(!count){clear();return;}
        if(count < mHeaders.size() && mHeaders[count].scalarIndex > 0 &&
           mHeaders.back().scalarIndex == mScalars.size() &&
           (mHeaders.back().scalarIndex - mHeaders[count].scalarIndex + 1) == (mHeaders.size() - count))
        {
            mScalars.forceSize_Unsafe(mHeaders[count].scalarIndex - 1);
            mHeaders.forceSize_Unsafe(count);
            return;
        }
        // Payloads are appended in row order. Truncation reclaims their suffix;
        // row identities and history matching are unchanged by the split.
        for(PxU32 i=size();i>count;--i)if(mHeaders[i-1].scalarIndex)
        {PX_ASSERT(mHeaders[i-1].scalarIndex==mScalars.size());mScalars.popBack();}
        mHeaders.forceSize_Unsafe(count);
    }
    AvbdRowRef appendScalar()
    {
        AvbdRow* header = mHeaders.insert();
        AvbdScalarRowPayload* scalar = mScalars.insert();
        PxMemZero(header,sizeof(*header));
        PxMemZero(scalar,sizeof(*scalar));
        header->scalarIndex=mScalars.size();
        return AvbdRowRef(*header,scalar);
    }
    void pushBack(const AvbdRowBuilder& source)
    {
        AvbdRow h=source;h.scalarIndex=0;
        if(!avbdIsNodalMaterial(h.kernelId))
        {mScalars.pushBack(source.scalar());h.scalarIndex=mScalars.size();}
        mHeaders.pushBack(h);
    }
    void pushBack(const AvbdRow& source)
    {
        PX_ASSERT(avbdIsNodalMaterial(source.kernelId));
        AvbdRow h=source;h.scalarIndex=0;mHeaders.pushBack(h);
    }
    AvbdRowRef operator[](PxU32 i)
    {auto& h=mHeaders[i];return AvbdRowRef(h,h.scalarIndex?&mScalars[h.scalarIndex-1]:NULL);}
    AvbdRowConstRef operator[](PxU32 i) const
    {const auto& h=mHeaders[i];return AvbdRowConstRef(h,h.scalarIndex?&mScalars[h.scalarIndex-1]:NULL);}
    AvbdRowRef back() {return (*this)[size()-1];}
    template<class Rows> struct Iterator
    {
        Rows* rows;PxU32 index;
        auto operator*() const -> decltype((*rows)[index]) {return (*rows)[index];}
        Iterator& operator++(){++index;return *this;}
        bool operator!=(const Iterator& other) const {return index!=other.index;}
    };
    Iterator<AvbdRows> begin(){return {this,0};}
    Iterator<AvbdRows> end(){return {this,size()};}
    Iterator<const AvbdRows> begin() const {return {this,0};}
    Iterator<const AvbdRows> end() const {return {this,size()};}
    PxU32 scalarCount() const {return mScalars.size();}
    PxU64 bytes() const {return PxU64(size())*sizeof(AvbdRow)+PxU64(scalarCount())*sizeof(AvbdScalarRowPayload);}
    PxU64 capacityBytes() const
    {return PxU64(mHeaders.capacity())*sizeof(AvbdRow)+PxU64(mScalars.capacity())*sizeof(AvbdScalarRowPayload);}
};
} }
#endif
