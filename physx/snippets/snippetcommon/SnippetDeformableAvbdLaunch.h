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
	unsigned iterations = 4;
	std::vector<const char*> args;

	bool parse(int argc, const char* const* argv)
	{
		args.push_back(argv[0]);
		bool supplied = false;
		for(int i = 1; i < argc; ++i)
		{
			if(!std::strncmp(argv[i], "--iterations=", 13))
			{
				const char* value = argv[i] + 13;
				char* end = NULL;
				const unsigned long n = std::strtoul(value, &end, 10);
#if defined(SNIPPET_AVBD_NATIVE_CUDA)
				const unsigned lower = 4, upper = 16;
#else
				const unsigned lower = 1, upper = 128;
#endif
				if(supplied || *value < '0' || *value > '9' || *end || n < lower || n > upper)
				{
					std::fprintf(stderr, "Supply --iterations=N once, in [%u,%u].\n", lower, upper);
					return false;
				}
				iterations = unsigned(n);
				supplied = true;
			}
			else if(!std::strcmp(argv[i], "--particle3"))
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

	bool configureParticle3() const
	{
		char value[16];
		std::snprintf(value, sizeof(value), "%u", iterations);
		return setProcessOption("PHYSX_AVBD_COMMON_STEP", "budget") &&
			setProcessOption("PHYSX_AVBD_LOCAL_ITERATIONS", value) &&
			setProcessOption("PHYSX_NP_GEOMETRY_CERTIFICATES", "2");
	}
};
}
