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

#ifndef DY_AVBD_SUPPORTED_DUAL_H
#define DY_AVBD_SUPPORTED_DUAL_H
#include "DyAvbdJointPairResponse.h"
#include "foundation/PxBitUtils.h"

namespace physx
{
namespace Dy
{
namespace jointLane
{
// Per-primal scratch, no history or public writeback. The normal and
// equality coordinates are forces in the same sign convention as AvbdRow.
// W = J M^-1 J^T. At the accepted iterate the dual Newton RHS is
// C/dt^2 + J (xHat-x)/dt^2. This includes the primal stationarity defect
// without first subtracting two stiff penalty forces in float precision.
struct SupportedDual
{
	struct Axis
	{
		PxVec3 linear, angular;
	};
	struct Body
	{
		PxReal invMass;
		PxVec3 invInertia;
	};
	Body body[2];
	Axis previous[2] = { { PxVec3(0), PxVec3(0) }, { PxVec3(0), PxVec3(0) } };
	Axis axis[6][2];
	PxReal L[6][6], rhs[6], freeReaction[6], reaction[6];
	PxU32 count;

	// Angular axes use the principal frame of the inertial metric.
	PX_CUDA_CALLABLE PxReal product(PxU32 b, const Axis& x, const Axis& y) const
	{
		return body[b].invMass * x.linear.dot(y.linear) + x.angular.dot(body[b].invInertia.multiply(y.angular));
	}

	PX_CUDA_CALLABLE bool factor()
	{
		if (!count || count > 6)
			return false;
		for (PxU32 i = 0; i < count; ++i)
		{
			for (PxU32 j = 0; j <= i; ++j)
				L[i][j] = product(0, axis[i][0], axis[j][0]) + product(1, axis[i][1], axis[j][1]);
			freeReaction[i] = rhs[i];
		}
		if (!pairFactor(L, int(count)))
			return false;
		pairBacksolve(L, freeReaction, int(count));
		for (PxU32 i = 0; i < count; ++i)
		{
			if (!PxIsFinite(freeReaction[i]))
				return false;
			reaction[i] = freeReaction[i];
		}
		return true;
	}

	// Remove the old normal contribution before applying the reduced
	// diagonal. Each normal reads the same pre-update equality vector.
	PX_CUDA_CALLABLE void subtract(PxU32 b, const Axis& n, PxReal old)
	{
		previous[b].linear += n.linear * old;
		previous[b].angular += n.angular * old;
		for (PxU32 i = 0; i < count; ++i)
			rhs[i] -= product(b, axis[i][b], n) * old;
	}

	PX_CUDA_CALLABLE bool project(PxU32 b, const Axis& n, PxReal target, PxReal old, PxReal lowerBound, PxU32 normals,
		PxReal& next)
	{
		PxReal cross[6], response[6];
		PxReal diagonal = product(b, n, n);
		target -= product(b, n, previous[b]);
		for (PxU32 i = 0; i < count; ++i)
		{
			response[i] = cross[i] = product(b, axis[i][b], n);
			target -= cross[i] * freeReaction[i];
		}
		pairBacksolve(L, response, int(count));
		for (PxU32 i = 0; i < count; ++i)
			diagonal -= cross[i] * response[i];
		if (!(diagonal > 0.0f) || !PxIsFinite(diagonal) || !PxIsFinite(target) || !normals)
			return false;
		const PxReal update = old + target / (PxReal(normals) * diagonal);
		if (!PxIsFinite(update))
			return false;
		next = PxMax(lowerBound, PxMin(0.0f, update));
		for (PxU32 i = 0; i < count; ++i)
		{
			reaction[i] -= response[i] * (next - old);
			if (!PxIsFinite(reaction[i]))
				return false;
		}
		return true;
	}

	PX_CUDA_CALLABLE bool projectGS(PxU32 b, const Axis& n, PxReal target, PxReal old, PxReal lowerBound,
		PxReal& next)
	{
		PxReal cross[6], response[6];
		PxReal diagonal = product(b, n, n);
		target -= product(b, n, previous[b]);
		for (PxU32 i = 0; i < count; ++i)
		{
			response[i] = cross[i] = product(b, axis[i][b], n);
			target -= cross[i] * reaction[i];
		}
		pairBacksolve(L, response, int(count));
		for (PxU32 i = 0; i < count; ++i)
			diagonal -= cross[i] * response[i];
		if (!(diagonal > 0.0f) || !PxIsFinite(diagonal) || !PxIsFinite(target))
			return false;
		const PxReal update = old + target / diagonal;
		if (!PxIsFinite(update))
			return false;
		next = PxMax(lowerBound, PxMin(0.0f, update));
		const PxReal delta = next - old;
		previous[b].linear += n.linear * delta;
		previous[b].angular += n.angular * delta;
		for (PxU32 i = 0; i < count; ++i)
		{
			reaction[i] -= response[i] * delta;
			if (!PxIsFinite(reaction[i]))
				return false;
		}
		return true;
	}

	PX_CUDA_CALLABLE bool projectFrictionGS(PxU32 b, const Axis& t0, const Axis& t1,
		PxReal target0, PxReal target1, PxReal old0, PxReal old1, PxReal limit,
		PxReal& next0, PxReal& next1, bool& stick)
	{
		PxReal cross0[6], resp0[6], cross1[6], resp1[6];
		PxReal diag0 = product(b, t0, t0);
		PxReal diag1 = product(b, t1, t1);
		target0 -= product(b, t0, previous[b]);
		target1 -= product(b, t1, previous[b]);
		for (PxU32 i = 0; i < count; ++i)
		{
			resp0[i] = cross0[i] = product(b, axis[i][b], t0);
			resp1[i] = cross1[i] = product(b, axis[i][b], t1);
			target0 -= cross0[i] * reaction[i];
			target1 -= cross1[i] * reaction[i];
		}
		pairBacksolve(L, resp0, int(count));
		pairBacksolve(L, resp1, int(count));
		for (PxU32 i = 0; i < count; ++i)
		{
			diag0 -= cross0[i] * resp0[i];
			diag1 -= cross1[i] * resp1[i];
		}
		if (!PxIsFinite(diag0) || !PxIsFinite(diag1) || !PxIsFinite(target0) || !PxIsFinite(target1))
			return false;
		PxReal off = product(b, t0, t1);
		for (PxU32 i = 0; i < count; ++i)
			off -= cross0[i] * resp1[i];
		const PxReal denom0 = diag0 + PxAbs(off);
		const PxReal denom1 = diag1 + PxAbs(off);
		const PxReal cand0 = (denom0 > 1.0e-12f) ? (old0 + target0 / denom0) : 0.0f;
		const PxReal cand1 = (denom1 > 1.0e-12f) ? (old1 + target1 / denom1) : 0.0f;
		if (!(limit > 0.0f))
		{
			next0 = 0.0f;
			next1 = 0.0f;
			stick = false;
		}
		else
		{
			const PxReal mag = PxSqrt(cand0 * cand0 + cand1 * cand1);
			if (!PxIsFinite(mag))
				return false;
			if (mag <= limit)
			{
				next0 = cand0;
				next1 = cand1;
				stick = true;
			}
			else
			{
				const PxReal scale = limit / mag;
				next0 = cand0 * scale;
				next1 = cand1 * scale;
				stick = false;
			}
		}
		const PxReal d0 = next0 - old0;
		const PxReal d1 = next1 - old1;
		if (d0 != 0.0f)
		{
			previous[b].linear += t0.linear * d0;
			previous[b].angular += t0.angular * d0;
			for (PxU32 i = 0; i < count; ++i)
				reaction[i] -= resp0[i] * d0;
		}
		if (d1 != 0.0f)
		{
			previous[b].linear += t1.linear * d1;
			previous[b].angular += t1.angular * d1;
			for (PxU32 i = 0; i < count; ++i)
				reaction[i] -= resp1[i] * d1;
		}
		for (PxU32 i = 0; i < count; ++i)
			if (!PxIsFinite(reaction[i]))
				return false;
		return true;
	}
};

// A contact occupies one normal and two material coordinates. Each body
// adds its own inverse metric. Each disjoint equality range then eliminates
// a <=6 block. Neither operation duplicates a physical contact or a dual.
template <unsigned Width>
struct Interface
{
	using Axis = SupportedDual::Axis;
	struct Recovery
	{
		PxReal response[3 * Width][6], reaction[6];
		PxU32 count;
	};
	PxReal S[3 * Width][3 * Width], rhs[3 * Width], value[3 * Width], lower[Width], mu[Width];
	bool stick[Width];
	PxU32 n;

	PX_CUDA_CALLABLE void begin(PxU32 contacts)
	{
		n = contacts;
		for (PxU32 a = 0; a < 3 * n; ++a)
		{
			for (PxU32 b = 0; b < 3 * n; ++b)
				S[a][b] = 0.0f;
			rhs[a] = value[a] = 0.0f;
		}
	}

	PX_CUDA_CALLABLE void addBody(const SupportedDual::Body& body, const Axis* j)
	{
		for (PxU32 a = 0; a < 3 * n; ++a)
		{
			const PxVec3 lin = j[a].linear * body.invMass;
			const PxVec3 ang = j[a].angular.multiply(body.invInertia);
			for (PxU32 b = 0; b < 3 * n; ++b)
				S[a][b] += lin.dot(j[b].linear) + ang.dot(j[b].angular);
		}
	}

	PX_CUDA_CALLABLE bool eliminate(SupportedDual& d, const Axis* x, const Axis* y, Recovery& map)
	{
		if (!d.factor())
			return false;
		map.count = d.count;
		for (PxU32 k = 0; k < d.count; ++k)
			map.reaction[k] = d.freeReaction[k];
		PxReal cross[3 * Width][6];
		for (PxU32 a = 0; a < 3 * n; ++a)
		{
			for (PxU32 k = 0; k < d.count; ++k)
			{
				const PxReal w = d.product(0, d.axis[k][0], x[a]) + d.product(1, d.axis[k][1], y[a]);
				map.response[a][k] = cross[a][k] = w;
				rhs[a] -= w * d.freeReaction[k];
			}
			pairBacksolve(d.L, map.response[a], int(d.count));
		}
		for (PxU32 a = 0; a < 3 * n; ++a)
		{
			for (PxU32 b = 0; b <= a; ++b)
			{
				for (PxU32 k = 0; k < d.count; ++k)
					S[a][b] -= cross[a][k] * map.response[b][k];
				S[b][a] = S[a][b];
			}
		}
		return true;
	}

	PX_CUDA_CALLABLE bool recover(Recovery& map) const
	{
		for (PxU32 k = 0; k < map.count; ++k)
		{
			PxReal f = map.reaction[k];
			for (PxU32 a = 0; a < 3 * n; ++a)
				f -= map.response[a][k] * value[a];
			if (!PxIsFinite(f))
				return false;
			map.reaction[k] = f;
		}
		return true;
	}

	PX_CUDA_CALLABLE bool normals()
	{
		PxReal load[2];
		for (PxU32 i = 0; i < n; ++i)
		{
			const PxU32 a = 3 * i;
			if (!(S[a][a] > 0.0f) || !PxIsFinite(S[a][a]) || !(lower[i] <= 0.0f))
				return false;
			load[i] = rhs[a];
			for (PxU32 j = 0; j < n; ++j)
				load[i] -= S[a][3 * j + 1] * value[3 * j + 1] + S[a][3 * j + 2] * value[3 * j + 2];
			if (!PxIsFinite(load[i]))
				return false;
		}
		const PxReal a = S[0][0], u = load[0];
		if (n == 1)
		{
			value[0] = PxClamp(u / a, lower[0], 0.0f);
			return true;
		}
		const PxReal b = S[0][3], c = S[3][3], v = load[1], det = a * c - b * b;
		if (det > 0.0f)
		{
			const PxReal x = (c * u - b * v) / det, y = (a * v - b * u) / det;
			if (x >= lower[0] && x <= 0.0f && y >= lower[1] && y <= 0.0f)
			{
				value[0] = x;
				value[3] = y;
				return true;
			}
		}
		PxReal best = 0.0f;
		value[0] = value[3] = 0.0f;
		for (PxU32 edge = 0; edge < 4; ++edge)
		{
			const PxU32 i = edge / 2;
			if ((edge & 1) && lower[i] == -PX_MAX_F32)
				continue;
			const PxReal fixed = (edge & 1) ? lower[i] : 0.0f;
			const PxReal x = i ? PxClamp((u - b * fixed) / a, lower[0], 0.0f) : fixed;
			const PxReal y = i ? fixed : PxClamp((v - b * fixed) / c, lower[1], 0.0f);
			const PxReal energy = x * (0.5f * a * x - u) + y * (0.5f * c * y - v) + b * x * y;
			if (energy < best)
			{
				value[0] = x;
				value[3] = y;
				best = energy;
			}
		}
		return true;
	}

	PX_CUDA_CALLABLE static bool disk(PxReal radius, PxReal x, PxReal y, PxReal* out, bool& sticking)
	{
		const PxReal length = PxSqrt(x * x + y * y);
		if (!(radius >= 0.0f) || !PxIsFinite(radius) || !PxIsFinite(length))
			return false;
		sticking = radius > 0.0f && length <= radius;
		const PxReal scale = length > radius ? radius / length : 1.0f;
		out[0] = x * scale;
		out[1] = y * scale;
		return true;
	}

	PX_CUDA_CALLABLE bool solve()
	{
		if (n < 1 || n > 2 || !normals())
			return false;
		return shear();
	}

	PX_CUDA_CALLABLE bool shear()
	{
		PxReal bound = 0.0f, trial[2 * Width] = {};
		for (PxU32 i = 0; i < n; ++i)
		{
			for (PxU32 k = 0; k < 2; ++k)
			{
				const PxU32 a = 3 * i + 1 + k;
				PxReal sum = 0.0f, residual = rhs[a];
				for (PxU32 b = 0; b < 3 * n; ++b)
				{
					residual -= S[a][b] * value[b];
					if (b % 3)
						sum += PxAbs(S[a][b]);
				}
				if (!PxIsFinite(residual) || !PxIsFinite(sum))
					return false;
				trial[2 * i + k] = residual;
				bound = PxMax(bound, sum);
			}
		}
		for (PxU32 i = 0; i < n; ++i)
		{
			const PxU32 a = 3 * i;
			const PxReal x = value[a + 1] + (bound > 0.0f ? trial[2 * i] / bound : 0.0f);
			const PxReal y = value[a + 2] + (bound > 0.0f ? trial[2 * i + 1] / bound : 0.0f);
			if (!PxIsFinite(value[a]) || !disk(-mu[i] * value[a], x, y, value + a + 1, stick[i]))
				return false;
		}
		return true;
	}
};

using ContactInterface = Interface<2>;

// One Schur contribution per incident component. The caller adds each
// physical gap once. Only the local cross columns survive the factorization.
// A missing coordinate has no endpoint here (e.g. the far static support).
template <unsigned Width>
struct TreeProjection
{
	PxReal response[3 * Width][TreeMetric::MaxRows], reaction[TreeMetric::MaxRows];
	PxU32 rows;

	PX_CUDA_CALLABLE bool column(const TreeMetric& m, TreeMetric::End* axes, Interface<Width>& face,
		PxU32 a, PxReal* cross)
	{
		const PxU32 n = rows;
		TreeMetric::End& x = axes[a];
		if (x.slot == PX_MAX_U32)
		{
			for (PxU32 k = 0; k < n; ++k)
				response[a][k] = 0.0f;
			return true;
		}
		if (x.slot >= TreeMetric::Bodies)
			return false;
		const TreeMetric::Block& block = m.blocks[x.slot];
		for (PxU32 k = 0; k < 6; ++k)
			if (block.lock & (1u << k))
				x.axis[k] = 0.0f;
		lower(block.L, x.axis);
		for (PxU32 k = 0; k < 6; ++k)
			face.rhs[a] -= x.axis[k] * block.drive[k];
		for (PxU32 r = 0; r < n; ++r)
		{
			PxReal h = 0.0f;
			for (PxU32 s = 0; s < 2; ++s)
			{
				const TreeMetric::End& y = m.rows[r].end[s];
				if (x.slot == y.slot)
					for (PxU32 k = 0; k < 6; ++k)
						h += x.axis[k] * y.axis[k];
			}
			cross[r] = response[a][r] = h;
			face.rhs[a] -= h * m.reaction[r];
		}
		if (n)
			pairBacksolve(m.matrix, response[a], int(n));
		return true;
	}

	PX_CUDA_CALLABLE void assemble(const TreeMetric::End* axes, Interface<Width>& face,
		PxU32 a, const PxReal* cross) const
	{
		const TreeMetric::End& x = axes[a];
		if (x.slot == PX_MAX_U32)
			return;
		for (PxU32 b = 0; b <= a; ++b)
		{
			const TreeMetric::End& y = axes[b];
			if (y.slot == PX_MAX_U32)
				continue;
			PxReal h = 0.0f;
			if (x.slot == y.slot)
				for (PxU32 k = 0; k < 6; ++k)
					h += x.axis[k] * y.axis[k];
			for (PxU32 r = 0; r < rows; ++r)
				h -= cross[r] * response[b][r];
			face.S[a][b] += h;
			face.S[b][a] = face.S[a][b];
		}
	}

	PX_CUDA_CALLABLE bool add(const TreeMetric& m, PxU32 n, TreeMetric::End* axes, Interface<Width>& face)
	{
		if (!face.n || face.n > Width || n > TreeMetric::MaxRows)
			return false;
		rows = n;
		for (PxU32 r = 0; r < n; ++r)
			reaction[r] = m.reaction[r];
		for (PxU32 a = 0; a < 3 * face.n; ++a)
		{
			PxReal cross[TreeMetric::MaxRows];
			if (!column(m, axes, face, a, cross))
				return false;
			assemble(axes, face, a, cross);
		}
		return true;
	}

	PX_CUDA_CALLABLE bool recoverRow(const Interface<Width>& face, PxU32 r)
	{
		for (PxU32 a = 0; a < 3 * face.n; ++a)
			reaction[r] -= response[a][r] * face.value[a];
		return PxIsFinite(reaction[r]);
	}

	PX_CUDA_CALLABLE bool recover(const Interface<Width>& face)
	{
		for (PxU32 r = 0; r < rows; ++r)
			if (!recoverRow(face, r))
				return false;
		return true;
	}
};

using TreeRecovery = TreeProjection<2>;

template <unsigned Width>
PX_CUDA_CALLABLE inline bool projectSupports(TreeMetric& m, PxU32 rows,
	TreeMetric::End* axes, Interface<Width>& face)
{
	TreeProjection<Width> map;
	if (!rows || !map.add(m, rows, axes, face) || !face.solve() || !map.recover(face))
		return false;
	for (PxU32 r = 0; r < rows; ++r)
		m.reaction[r] = map.reaction[r];
	return true;
}

// A vertex contributes one local metric and one map back to its original
// equalities. Establish edge addresses once; the numerical values are fresh
// every sweep. No second set of contact unknowns lives here.
template <unsigned Width>
struct PortResponse
{
	Interface<Width> face;
	TreeProjection<Width> map;
	PxU8 equal[Width];

	PX_CUDA_CALLABLE static PxU8 matching(const TreeMetric::End* axes, PxU32 n, PxU32 i)
	{
		const TreeMetric::End& a = axes[3 * i];
		PxU8 bits = 0;
		for (PxU32 j = 0; j < n; ++j)
		{
			const TreeMetric::End& b = axes[3 * j];
			if (i == j || a.slot != b.slot || a.slot == PX_MAX_U32)
				continue;
			bool same = true;
			for (PxU32 k = 0; k < 6; ++k)
				same &= (a.axis[k] == b.axis[k]);
			if (same)
				bits |= PxU8(1u << j);
		}
		return bits;
	}

	PX_CUDA_CALLABLE bool recover(const PxReal* values, const PxU8* edge)
	{
		for (PxU32 i = 0; i < face.n; ++i)
			for (PxU32 t = 0; t < 3; ++t)
				face.value[3 * i + t] = values[3 * edge[i] + t];
		return map.recover(face);
	}
};

// One authoritative edge ID per NP normal. The masks describe topology
// only. A numeric coefficient exists once, at the earlier of its two rows.
template <unsigned Limit>
struct EdgePattern
{
	enum
	{
		Capacity = Limit,
		Degree = 4,
		Vertices = Capacity + 1,
		Words = Limit / 32,
		Absent = 65535,
		MaxArcs = 2 * (Limit - 32) + 32 * 31 / 2
	};
	static_assert(Limit == 32 || Limit == 128, "unsupported tile");
	struct Star
	{
		PxU32 root;
		PxU8 edge[Degree], mask, n;
	};
	struct Bits
	{
		PxU32 word[Words];
		PX_CUDA_CALLABLE static PxU32 count(PxU32 x)
		{
#if defined(__CUDA_ARCH__)
			return __popc(x);
#else
			return PxBitCount(x);
#endif
		}
		PX_CUDA_CALLABLE static PxU32 first(PxU32 x)
		{
#if defined(__CUDA_ARCH__)
			return PxU32(__ffs(int(x)) - 1);
#else
			return PxLowestSetBit(x);
#endif
		}
		PX_CUDA_CALLABLE bool has(PxU32 i) const { return (word[i >> 5] & (1u << (i & 31))) != 0; }
		PX_CUDA_CALLABLE PxU32 rank(PxU32 i) const
		{
			const PxU32 w = i >> 5;
			PxU32 n = count(word[w] & ((1u << (i & 31)) - 1));
			for (PxU32 k = 0; k < w; ++k)
				n += count(word[k]);
			return n;
		}
		PX_CUDA_CALLABLE void set(PxU32 i) { word[i >> 5] |= 1u << (i & 31); }
		PX_CUDA_CALLABLE void erase(PxU32 i) { word[i >> 5] &= ~(1u << (i & 31)); }
		PX_CUDA_CALLABLE void add(const Bits& b) { for (PxU32 k = 0; k < Words; ++k) word[k] |= b.word[k]; }
		PX_CUDA_CALLABLE void remove(const Bits& b) { for (PxU32 k = 0; k < Words; ++k) word[k] &= ~b.word[k]; }
		PX_CUDA_CALLABLE PxU32 size() const
		{
			PxU32 n = 0;
			for (PxU32 k = 0; k < Words; ++k)
				n += count(word[k]);
			return n;
		}
	};
	PxU16 start[Capacity + 1];
	Bits before[Capacity], after[Capacity];
	PX_CUDA_CALLABLE PxU32 slot(PxU32 i, PxU32 j) const
	{
		return start[i] + after[i].rank(j);
	}
};

template <unsigned Limit>
struct EdgePlanT : EdgePattern<Limit>
{
	using Pattern = EdgePattern<Limit>;
	using typename Pattern::Bits;
	using Pattern::Capacity;
	using Pattern::Vertices;
	using Pattern::Degree;
	using Pattern::Words;
	using Pattern::Absent;
	using Pattern::MaxArcs;
	using Pattern::start;
	using Pattern::after;
	using Pattern::before;
	typename Pattern::Star stars[Vertices];
	PxU16 ends[Capacity][2];
	PxU8 level[Capacity], order[Capacity], width[Capacity];
	PxU32 edges, nodes, levels, core, arcs;

	// Compile symbolic elimination schedule using caller-supplied scratch
	// (adj[Capacity], bucket[9]) to avoid stack pressure on device.
	PX_CUDA_CALLABLE bool compileWithScratch(Bits* adj, Bits* bucket)
	{
		if (!edges || edges > Capacity || !nodes || nodes > Vertices)
			return false;
		Bits live = {};
		for (PxU32 i = 0; i < edges; ++i)
		{
			adj[i] = Bits{};
			ends[i][0] = ends[i][1] = Absent;
			before[i] = Bits{};
			live.set(i);
		}
		for (PxU32 v = 0; v < nodes; ++v)
		{
			const typename Pattern::Star& s = stars[v];
			if (!s.n || s.n > Degree)
				return false;
			Bits row = {};
			for (PxU32 t = 0; t < s.n; ++t)
			{
				const PxU32 e = s.edge[t];
				if (e >= edges || row.has(e))
					return false;
				PxU16& end = ends[e][(s.mask & (1u << t)) ? 0 : 1];
				if (end != Absent)
					return false;
				end = PxU16(v * Degree + t);
				row.set(e);
			}
			for (PxU32 t = 0; t < s.n; ++t)
			{
				const PxU32 i = s.edge[t];
				adj[i].add(row);
				adj[i].erase(i);
			}
		}
		for (PxU32 i = 0; i < edges; ++i)
			if (ends[i][0] == Absent)
				return false;

		levels = 0;
		core = 0;
		PxU32 done = 0;
		while (done < edges)
		{
			PxU32 cost = Capacity;
			Bits eligible = {};
			for (PxU32 w = 0; w < Words; ++w)
			{
				for (PxU32 set = live.word[w]; set; set &= set - 1)
				{
					const PxU32 i = w * 32 + Bits::first(set);
					const PxU32 c = PxMax(2u, adj[i].size());
					if (c < cost) { cost = c; eligible = Bits{}; }
					if (c == cost) eligible.set(i);
				}
			}
			if (cost > 2 && !core)
				core = edges - done;
			const PxU32 begin = done;
			Bits blocked = {};
			auto selectLevel = [&](Bits candidates)
			{
				candidates.remove(blocked);
				for (PxU32 w = 0; w < Words; ++w)
				{
					while (candidates.word[w])
					{
						const PxU32 i = w * 32 + Bits::first(candidates.word[w]);
						candidates.erase(i);
						candidates.remove(adj[i]);
						blocked.add(adj[i]);
						order[done++] = PxU8(i);
						level[i] = PxU8(levels);
						after[i] = adj[i];
						live.erase(i);
					}
				}
			};
			if (core > 32)
			{
				constexpr PxU32 maxDegree = 8;
				if (levels >= 32 || cost > maxDegree)
					return false;
				for (PxU32 k = 0; k <= maxDegree; ++k)
					bucket[k] = Bits{};
				for (PxU32 w = 0; w < Words; ++w)
				{
					for (PxU32 set = live.word[w]; set; set &= set - 1)
					{
						const PxU32 i = w * 32 + Bits::first(set);
						const PxU32 degree = PxMax(2u, adj[i].size());
						if (degree <= maxDegree)
							bucket[degree].set(i);
					}
				}
				for (PxU32 k = cost; k <= maxDegree; ++k)
					selectLevel(bucket[k]);
			}
			else
				selectLevel(eligible);
			if (begin == done)
				return false;
			width[levels++] = PxU8(done - begin);
			for (PxU32 k = begin; k < done; ++k)
			{
				const PxU32 i = order[k];
				for (PxU32 w = 0; w < Words; ++w)
				{
					for (PxU32 set = after[i].word[w]; set; set &= set - 1)
					{
						const PxU32 j = w * 32 + Bits::first(set);
						before[j].set(i);
						adj[j].erase(i);
						adj[j].add(after[i]);
						adj[j].erase(j);
					}
				}
			}
		}
		arcs = 0;
		for (PxU32 i = 0; i < edges; ++i)
		{
			start[i] = PxU16(arcs);
			arcs += after[i].size();
		}
		start[edges] = PxU16(arcs);
		return arcs <= MaxArcs;
	}

	bool compile()
	{
		Bits adj[Capacity];
		Bits bucket[9];
		return compileWithScratch(adj, bucket);
	}
};

template <unsigned Limit>
struct EdgeFactorT
{
	using Plan = EdgePlanT<Limit>;
	using Bits = typename Plan::Bits;
	using Port = PortResponse<Plan::Degree>;
	struct Line
	{
		PxReal diagonal, load, raw, trial[2], prior[2], lower, mu;
		PxU32 representative, count;
		bool testOpen;
	};
	Line lines[Limit];
	PxReal upper[Plan::MaxArcs];

	PX_CUDA_CALLABLE void prepare(const Plan& p, const Port* ports, PxU32 i)
	{
		Line& r = lines[i];
		const PxU16 end = p.ends[i][0];
		const PxU32 v = end / 4u, k = end % 4u;
		const Interface<4>& f = ports[v].face;
		r.prior[0] = f.value[k * 3 + 1];
		r.prior[1] = f.value[k * 3 + 2];
		r.mu = f.mu[k];
		r.lower = f.lower[k];
		r.representative = i;
		r.count = 1;
		r.testOpen = false;
		if (p.ends[i][1] != Plan::Absent || r.lower != -PX_MAX_F32)
			return;
		for (PxU32 t = 0; t < f.n; ++t)
		{
			const PxU32 j = p.stars[v].edge[t];
			if (t == k || p.ends[j][1] != Plan::Absent || f.lower[t] != r.lower)
				continue;
			if ((ports[v].equal[k] & (1u << t)) && f.rhs[t * 3] == f.rhs[k * 3])
			{
				r.representative = PxMin(r.representative, j);
				++r.count;
				continue;
			}
			const PxU32 x = 3 * k, y = 3 * t;
			if (f.S[x][x] != f.S[x][y] || f.S[y][y] != f.S[x][y])
				continue;
			PxReal diff = f.rhs[x] - f.rhs[y];
			for (PxU32 q = 0; q < 3 * f.n; ++q)
				if (q % 3)
					diff -= (f.S[x][q] - f.S[y][q]) * f.value[q];
			if (diff > 0.0f)
				r.testOpen = true;
		}
	}

	PX_CUDA_CALLABLE bool assemble(const Plan& p, const Port* ports, const PxI32* active, PxU32 i)
	{
		Line& r = lines[i];
		r.diagonal = 0.0f;
		for (PxU32 a = p.start[i]; a < p.start[i + 1]; ++a)
			upper[a] = 0.0f;
		if (r.testOpen || r.representative != i || active[i])
		{
			r.diagonal = 1.0f;
			r.load = (!r.testOpen && r.representative == i && active[i] < 0) ? r.lower : 0.0f;
			return PxIsFinite(r.load);
		}
		PxReal load = 0.0f;
		for (PxU32 side = 0; side < 2; ++side)
		{
			const PxU16 end = p.ends[i][side];
			if (end == Plan::Absent)
				break;
			const PxU32 v = end / 4u, k = 3 * (end % 4u);
			const Interface<4>& f = ports[v].face;
			load += f.rhs[k];
			for (PxU32 t = 0; t < f.n; ++t)
			{
				const PxU32 j = p.stars[v].edge[t];
				const Line& y = lines[j];
				const PxReal* s = f.S[k] + 3 * t;
				load -= s[1] * y.prior[0] + s[2] * y.prior[1];
				if (y.testOpen || y.representative != j)
					continue;
				if (!active[j])
				{
					if (j == i)
						r.diagonal += s[0];
					else if (p.after[i].has(j))
						upper[p.slot(i, j)] += s[0];
				}
				else if (active[j] < 0)
					load -= s[0] * y.lower;
			}
		}
		r.load = load;
		return PxIsFinite(load) && r.diagonal > 0.0f && PxIsFinite(r.diagonal);
	}

	// Left-looking factorization. All dependencies are strictly earlier
	// levels. Read finished pivots and update only this row and its upper
	// coefficients. No scatter and no cross-warp atomic accumulation.
	PX_CUDA_CALLABLE bool factor(const EdgePattern<Limit>& p, PxU32 i)
	{
		Line& r = lines[i];
		for (PxU32 w = 0; w < Plan::Words; ++w)
		{
			for (PxU32 set = p.before[i].word[w]; set; set &= set - 1)
			{
				const PxU32 j = w * 32 + Bits::first(set);
				const PxReal coeff = upper[p.slot(j, i)];
				const PxReal ratio = coeff / lines[j].diagonal;
				r.diagonal -= ratio * coeff;
				r.load -= ratio * lines[j].load;
				for (PxU32 v = 0; v < Plan::Words; ++v)
				{
					for (PxU32 mask = p.after[i].word[v] & p.after[j].word[v]; mask; mask &= mask - 1)
					{
						const PxU32 k = v * 32 + Bits::first(mask);
						upper[p.slot(i, k)] -= ratio * upper[p.slot(j, k)];
					}
				}
			}
		}
		return r.diagonal > 0.0f && PxIsFinite(r.diagonal) && PxIsFinite(r.load);
	}

	PX_CUDA_CALLABLE bool back(const EdgePattern<Limit>& p, PxU32 i)
	{
		Line& r = lines[i];
		PxReal load = r.load;
		PxU32 index = p.start[i];
		for (PxU32 w = 0; w < Plan::Words; ++w)
			for (PxU32 set = p.after[i].word[w]; set; set &= set - 1)
				load -= upper[index++] * lines[w * 32 + Bits::first(set)].raw;
		r.raw = load / r.diagonal;
		return PxIsFinite(r.raw);
	}

	PX_CUDA_CALLABLE bool decide(const Plan& p, const Port* ports, PxU32 i, PxI32& active, PxReal& value) const
	{
		const PxU32 id = lines[i].representative;
		const Line& r = lines[id];
		PxReal diagonal = 0.0f, load = 0.0f;
		for (PxU32 side = 0; side < 2; ++side)
		{
			const PxU16 end = p.ends[id][side];
			if (end == Plan::Absent)
				break;
			const PxU32 v = end / 4u, k = 3 * (end % 4u);
			const Interface<4>& f = ports[v].face;
			load += f.rhs[k];
			for (PxU32 t = 0; t < f.n; ++t)
			{
				const PxU32 j = p.stars[v].edge[t];
				const PxReal* s = f.S[k] + 3 * t;
				const Line& y = lines[j];
				load -= s[1] * y.prior[0] + s[2] * y.prior[1];
				if (j == id)
					diagonal += s[0];
				else
					load -= s[0] * y.raw;
			}
		}
		if (!(diagonal > 0.0f) || !PxIsFinite(diagonal) || !PxIsFinite(load))
			return false;
		active = load > 0.0f ? 1 : (load < r.lower * diagonal ? -1 : 0);
		value = PxClamp(r.raw, r.lower, 0.0f) / PxReal(r.count);
		return true;
	}

	PX_CUDA_CALLABLE bool trial(const Plan& p, const Port* ports, PxU32 i, const PxReal* value, PxReal& bound)
	{
		bound = 0.0f;
		if (lines[i].testOpen)
		{
			const PxU16 end = p.ends[i][0];
			const PxU32 v = end / 4u, k = 3 * (end % 4u);
			const Interface<4>& f = ports[v].face;
			PxReal load = f.rhs[k];
			for (PxU32 t = 0; t < f.n; ++t)
			{
				const PxU32 j = p.stars[v].edge[t];
				const PxReal* s = f.S[k] + 3 * t;
				load -= s[0] * value[3 * j] + s[1] * lines[j].prior[0] + s[2] * lines[j].prior[1];
			}
			if (value[3 * i] != 0.0f || !(load >= 0.0f) || !PxIsFinite(load))
				return false;
		}
		for (PxU32 u = 0; u < 2; ++u)
		{
			PxReal residual = 0.0f, sum = 0.0f;
			for (PxU32 side = 0; side < 2; ++side)
			{
				const PxU16 end = p.ends[i][side];
				if (end == Plan::Absent)
					break;
				const PxU32 v = end / 4u, k = 3 * (end % 4u) + 1 + u;
				const Interface<4>& f = ports[v].face;
				residual += f.rhs[k];
				for (PxU32 t = 0; t < f.n; ++t)
				{
					const PxU32 j = p.stars[v].edge[t];
					const PxReal* s = f.S[k] + 3 * t;
					residual -= s[0] * value[3 * j] + s[1] * lines[j].prior[0] + s[2] * lines[j].prior[1];
					const PxU16 peer = p.ends[i][1 - side];
					PxReal x = s[1], y = s[2];
					if (peer != Plan::Absent)
					{
						const PxU16 farEnd = p.ends[j][p.ends[j][0] / 4u == v ? 1 : 0];
						if (farEnd / 4u == peer / 4u)
						{
							if (side)
								continue;
							const PxReal* other = ports[peer / 4u].face.S[3 * (peer % 4u) + 1 + u] + 3 * (farEnd % 4u);
							x += other[1];
							y += other[2];
						}
					}
					sum += PxAbs(x) + PxAbs(y);
				}
			}
			if (!PxIsFinite(residual) || !PxIsFinite(sum))
				return false;
			lines[i].trial[u] = residual;
			bound = PxMax(bound, sum);
		}
		return true;
	}

	PX_CUDA_CALLABLE bool finish(PxU32 i, PxReal bound, PxReal* value, bool& stick) const
	{
		const Line& r = lines[i];
		const PxReal x = r.prior[0] + (bound > 0.0f ? r.trial[0] / bound : 0.0f);
		const PxReal y = r.prior[1] + (bound > 0.0f ? r.trial[1] / bound : 0.0f);
		return Interface<4>::disk(-r.mu * value[3 * i], x, y, value + 3 * i + 1, stick);
	}

	bool solve(const Plan& p, const Port* ports, PxI32* active, PxReal* value, bool* stick)
	{
		for (PxU32 i = 0; i < p.edges; ++i)
			prepare(p, ports, i);
		for (PxU32 i = 0; i < p.edges; ++i)
			if (!assemble(p, ports, active, i))
				return false;
		for (PxU32 k = 0; k < p.edges; ++k)
			if (!factor(p, p.order[k]))
				return false;
		for (PxU32 k = p.edges; k; --k)
			if (!back(p, p.order[k - 1]))
				return false;
		for (PxU32 i = 0; i < p.edges; ++i)
			if (!decide(p, ports, i, active[i], value[3 * i]))
				return false;
		PxReal bound = 0.0f;
		for (PxU32 i = 0; i < p.edges; ++i)
		{
			PxReal local;
			if (!trial(p, ports, i, value, local))
				return false;
			bound = PxMax(bound, local);
		}
		for (PxU32 i = 0; i < p.edges; ++i)
			if (!finish(i, bound, value, stick[i]))
				return false;
		return true;
	}
};

using EdgePlan = EdgePlanT<32>;
using EdgeFactor = EdgeFactorT<32>;
} // namespace jointLane
} // namespace Dy
} // namespace physx

#endif // DY_AVBD_SUPPORTED_DUAL_H
