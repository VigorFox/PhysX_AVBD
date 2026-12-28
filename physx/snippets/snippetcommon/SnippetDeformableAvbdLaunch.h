// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace Snippets
{
inline bool setProcessOption(const char* name, const char* value)
{
#ifdef _WIN32
	return _putenv_s(name, value) == 0;
#else
	return setenv(name, value, 1) == 0;
#endif
}

struct DeformableAvbdLaunch
{
	enum Model { Particle3 };
	Model model = Particle3;
	std::vector<const char*> args;

	bool parse(int argc, const char* const* argv)
	{
		args.push_back(argv[0]);
		for(int i = 1; i < argc; ++i)
		{
			if(!std::strcmp(argv[i], "--particle3"))
				model = Particle3;
			else if(!std::strcmp(argv[i], "--rigid6") || !std::strcmp(argv[i], "--fem"))
			{
				std::fprintf(stderr, "The %s deformable model has been retired. Use --particle3.\n", argv[i]);
				return false;
			}
			else
				args.push_back(argv[i]);
		}
		return true;
	}

	static bool configureParticle3()
	{
		return setProcessOption("PHYSX_AVBD_COMMON_STEP", "budget") &&
			setProcessOption("PHYSX_AVBD_LOCAL_ITERATIONS", "4") &&
			setProcessOption("PHYSX_NP_GEOMETRY_CERTIFICATES", "2");
	}
};
}
