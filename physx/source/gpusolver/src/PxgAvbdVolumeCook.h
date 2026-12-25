// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "avbd/AvbdVolumeTable.h"
#include "GuTetrahedronMesh.h"

namespace physx
{
// Each color is one contiguous range of disjoint four-corner rows.
// Node masks and the permutation exist only during this one-time cook.
struct AvbdVolumeCook
{
    PxArray<Dy::AvbdNodalVolumeElement> elements;
    PxArray<PxU32> colors, tetColors, sortedToOriginal, originalToSorted;

    bool build(const PxTetrahedronMesh& mesh, const Gu::DeformableVolumeAuxData& aux)
    {
        const PxU32 n=mesh.getNbVertices(), rows=mesh.getNbTetrahedrons();
        if(!n || !rows || rows>PX_MAX_U32/4 || !aux.mGridModelTetraRestPoses) return false;
        const void* indices=mesh.getTetrahedrons();
        const bool small=mesh.getTetrahedronMeshFlags().isSet(PxTetrahedronMeshFlag::e16_BIT_INDICES);
        PxArray<PxU32> mask,degree;
        mask.resize(n,0);
        degree.resize(n,0);
        tetColors.resize(rows);
        PxU32 sizes[AvbdVolumeTable::MaxColors]={}, numColors=0;
        elements.resize(rows);
        for(PxU32 k=0;k<rows;++k)
        {
            auto& e=elements[k];
            const PxMat33& inverse=aux.mGridModelTetraRestPoses[k];
            for(PxU32 j=0;j<3;++j) e.shape[j+1]=Dy::AvbdNodalVec3(inverse[0][j],inverse[1][j],inverse[2][j]);
            e.shape[0]=-e.shape[1]-e.shape[2]-e.shape[3];
            e.inverseDet=e.shape[1].dot(e.shape[2].cross(e.shape[3]));
            if(!PxIsFinite(e.inverseDet) || e.inverseDet==0) return false;
            e.volume=Dy::AvbdNodalReal(1)/(6*PxAbs(e.inverseDet));
            for(PxU32 j=0;j<4;++j)
            {
                const PxU32 i=small ? static_cast<const PxU16*>(indices)[4*k+j] : static_cast<const PxU32*>(indices)[4*k+j];
                if(i>=n || ++degree[i]>AvbdVolumeTable::MaxValence) return false;
                for(PxU32 l=0;l<j;++l) if(e.nodes[l]==i) return false;
                e.nodes[j]=i;
            }
            PxU32 used=0;
            for(PxU32 v:e.nodes)used|=mask[v];
            if(used==PX_MAX_U32)return false;
            const PxU32 c=PxLowestSetBit(~used);
            for(PxU32 v:e.nodes)mask[v]|=1u<<c;
            tetColors[k]=c;
            ++sizes[c];
            numColors=PxMax(numColors,c+1);
        }
        for(PxU32 i=0;i<n;++i)if(!degree[i])return false;
        colors.pushBack(0);
        for(PxU32 c=0;c<numColors;++c)
        {
            colors.pushBack(colors[c]+sizes[c]);
            sizes[c]=colors[c];
        }
        PxArray<Dy::AvbdNodalVolumeElement> sorted;
        sorted.resize(rows);
        PxArray<PxU32> sortedToOrig;
        sortedToOrig.resize(rows);
        PxArray<PxU32> origToSorted;
        origToSorted.resize(rows);
        for(PxU32 k=0;k<rows;++k)
        {
            const PxU32 dst=sizes[tetColors[k]]++;
            sorted[dst]=elements[k];
            sortedToOrig[dst]=k;
            origToSorted[k]=dst;
        }
        elements.swap(sorted);
        sortedToOriginal.swap(sortedToOrig);
        originalToSorted.swap(origToSorted);
        return true;
    }
};
}
