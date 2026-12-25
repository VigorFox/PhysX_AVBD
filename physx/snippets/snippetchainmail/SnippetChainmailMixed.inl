// Mixed-scene coexistence test: Chainmail point-lock network alongside a
// PxFixedJoint assembly, a PxMaximalArticulation pendulum, and a
// closed 4-bar PxRevoluteJoint loop in the same PxScene.
int runMixed(const Snippets::HeadlessOptions& o)
{
	Fixture f;
	if(!f.init(o, true, false))
		return Snippets::eHEADLESS_GATE_FAILED;

	// 1. FixedJoint pair at x=+30 dropping onto the ground plane.
	PxRigidDynamic* fixA = PxCreateDynamic(*f.physics, PxTransform(PxVec3(30.0f, 3.0f, 0.0f)),
		PxBoxGeometry(0.5f, 0.5f, 0.5f), *f.material, 1.0f);
	PxRigidDynamic* fixB = PxCreateDynamic(*f.physics, PxTransform(PxVec3(31.2f, 3.0f, 0.0f)),
		PxBoxGeometry(0.5f, 0.5f, 0.5f), *f.material, 1.0f);
	if(!fixA || !fixB) return Snippets::eHEADLESS_GATE_FAILED;
	f.scene->addActor(*fixA);
	f.scene->addActor(*fixB);
	PxFixedJoint* fixedJoint = PxFixedJointCreate(*f.physics,
		fixA, PxTransform(PxVec3(0.6f, 0.0f, 0.0f)),
		fixB, PxTransform(PxVec3(-0.6f, 0.0f, 0.0f)));
	if(!fixedJoint) return Snippets::eHEADLESS_GATE_FAILED;

	// 2. 3-link PxMaximalArticulation pendulum at x=-30.
	PxMaximalArticulation* art = PxCreateMaximalArticulation(*f.physics);
	if(!art) return Snippets::eHEADLESS_GATE_FAILED;
	art->setArticulationFlag(PxMaximalArticulationFlag::eFIX_BASE, true);
	art->setArticulationFlag(PxMaximalArticulationFlag::eDISABLE_SELF_COLLISION, true);
	art->setSolverIterationCounts(16, 4);
	PxMaximalArticulationLink* base = art->createLink(NULL, PxTransform(PxVec3(-30.0f, 12.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(base->getRigidDynamic(), PxBoxGeometry(0.3f, 0.3f, 0.3f), *f.material);
	PxRigidBodyExt::updateMassAndInertia(base->getRigidDynamic(), 1.0f);
	PxMaximalArticulationLink* link1 = art->createLink(base, PxTransform(PxVec3(-29.0f, 12.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(link1->getRigidDynamic(), PxBoxGeometry(1.0f, 0.2f, 0.2f), *f.material);
	PxRigidBodyExt::updateMassAndInertia(link1->getRigidDynamic(), 1.0f);
	PxMaximalArticulationJoint* aj1 = link1->getInboundJoint();
	aj1->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
	aj1->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
	aj1->setParentPose(PxTransform(PxVec3(0.0f), PxQuat(PxHalfPi, PxVec3(0.0f, 1.0f, 0.0f))));
	aj1->setChildPose(PxTransform(PxVec3(-1.0f, 0.0f, 0.0f), PxQuat(PxHalfPi, PxVec3(0.0f, 1.0f, 0.0f))));
	PxMaximalArticulationLink* link2 = art->createLink(link1, PxTransform(PxVec3(-27.0f, 12.0f, 0.0f)));
	PxRigidActorExt::createExclusiveShape(link2->getRigidDynamic(), PxBoxGeometry(1.0f, 0.2f, 0.2f), *f.material);
	PxRigidBodyExt::updateMassAndInertia(link2->getRigidDynamic(), 1.0f);
	PxMaximalArticulationJoint* aj2 = link2->getInboundJoint();
	aj2->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
	aj2->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
	aj2->setParentPose(PxTransform(PxVec3(1.0f, 0.0f, 0.0f), PxQuat(PxHalfPi, PxVec3(0.0f, 1.0f, 0.0f))));
	aj2->setChildPose(PxTransform(PxVec3(-1.0f, 0.0f, 0.0f), PxQuat(PxHalfPi, PxVec3(0.0f, 1.0f, 0.0f))));
	if(!art->addToScene(*f.scene))
	{
		art->release();
		return Snippets::eHEADLESS_GATE_FAILED;
	}

	// 3. Closed 4-bar RevoluteJoint loop at z=+30 (exercises compileRigidLoops).
	const PxQuat zAxis(PxHalfPi, PxVec3(0.0f, 1.0f, 0.0f));
	PxRigidDynamic* bar[4] = {};
	const PxVec3 barPos[4] = {
		PxVec3(-1.0f, 8.0f, 30.0f), PxVec3(1.0f, 8.0f, 30.0f),
		PxVec3(1.0f, 6.0f, 30.0f), PxVec3(-1.0f, 6.0f, 30.0f)
	};
	for(PxU32 i = 0; i < 4; ++i)
	{
		bar[i] = PxCreateDynamic(*f.physics, PxTransform(barPos[i]),
			PxBoxGeometry(0.25f, 0.25f, 0.25f), *f.material, 1.0f);
		if(!bar[i]) return Snippets::eHEADLESS_GATE_FAILED;
		f.scene->addActor(*bar[i]);
	}
	PxRevoluteJoint* loopJoints[5] = {};
	loopJoints[0] = PxRevoluteJointCreate(*f.physics,
		NULL, PxTransform(PxVec3(-1.0f, 9.0f, 30.0f), zAxis),
		bar[0], PxTransform(PxVec3(0.0f, 1.0f, 0.0f), zAxis));
	loopJoints[1] = PxRevoluteJointCreate(*f.physics,
		bar[0], PxTransform(PxVec3(1.0f, 0.0f, 0.0f), zAxis),
		bar[1], PxTransform(PxVec3(-1.0f, 0.0f, 0.0f), zAxis));
	loopJoints[2] = PxRevoluteJointCreate(*f.physics,
		bar[1], PxTransform(PxVec3(0.0f, -1.0f, 0.0f), zAxis),
		bar[2], PxTransform(PxVec3(0.0f, 1.0f, 0.0f), zAxis));
	loopJoints[3] = PxRevoluteJointCreate(*f.physics,
		bar[2], PxTransform(PxVec3(-1.0f, 0.0f, 0.0f), zAxis),
		bar[3], PxTransform(PxVec3(1.0f, 0.0f, 0.0f), zAxis));
	loopJoints[4] = PxRevoluteJointCreate(*f.physics,
		bar[3], PxTransform(PxVec3(0.0f, 1.0f, 0.0f), zAxis),
		bar[0], PxTransform(PxVec3(0.0f, -1.0f, 0.0f), zAxis));

	PxReal maxFixedError = 0.0f, maxLoopError = 0.0f, minArtY = PX_MAX_F32;
	bool extraFinite = true;
	bool ok = true;
	for(PxU32 i = 0; ok && i < o.frames; ++i)
	{
		art->preStep();
		ok = f.step(o.dt);
		if(!ok) break;
		const PxVec3 fa = fixA->getGlobalPose().transform(PxVec3(0.6f, 0.0f, 0.0f));
		const PxVec3 fb = fixB->getGlobalPose().transform(PxVec3(-0.6f, 0.0f, 0.0f));
		extraFinite &= fa.isFinite() && fb.isFinite() && link2->getGlobalPose().isFinite();
		maxFixedError = PxMax(maxFixedError, (fa - fb).magnitude());
		minArtY = PxMin(minArtY, link2->getGlobalPose().p.y);
		for(PxU32 k = 1; k < 5; ++k)
		{
			PxRigidActor *a = NULL, *b = NULL;
			loopJoints[k]->getActors(a, b);
			const PxVec3 pa = a->getGlobalPose().transform(loopJoints[k]->getLocalPose(PxJointActorIndex::eACTOR0)).p;
			const PxVec3 pb = b->getGlobalPose().transform(loopJoints[k]->getLocalPose(PxJointActorIndex::eACTOR1)).p;
			extraFinite &= pa.isFinite() && pb.isFinite();
			maxLoopError = PxMax(maxLoopError, (pa - pb).magnitude());
		}
	}

	const PxReal fixFinalY = fixA->getGlobalPose().p.y;
	fixedJoint->release();
	for(PxU32 k = 0; k < 5; ++k) if(loopJoints[k]) loopJoints[k]->release();
	art->release();

	const Metrics& m = f.metrics;
	const bool chainmailOk = m.centerMinY < 30.25f && m.preContactCenterMinY < 31.5f &&
		m.contacts > 0 && m.contactPoints > 0 && m.finalBallY > 20.0f && m.ballMinY > 20.0f &&
		m.finalCenterY > 20.0f && m.maxBallPlanarSeparation == 0.0f &&
		m.maxPostContactBallVy > 7.0f && m.reboundRise > 5.0f &&
		m.maxBallSpeed < 35.0f && m.maxNetSpeed < 60.0f &&
		m.maxJointError < 1.0f && m.maxCornerDrift < 1e-4f;
	const bool fixedOk = maxFixedError < 0.02f && fixFinalY > 0.35f && fixFinalY < 1.5f;
	const bool articOk = minArtY < 10.5f && minArtY > 6.0f;
	const bool loopOk = maxLoopError < 0.05f;
	const bool pass = ok && extraFinite && !m.nonFinite && !f.errors.getFatalCount() &&
		chainmailOk && fixedOk && articOk && loopOk;

	std::printf("[CHAINMAIL_TIMING] workers=%u commonStep=%s npGeometry=%s completed=%u averageStepMs=%.9g maxStepMs=%.9g contactFrames=%u averageContactMs=%.9g averageObserverMs=%.9g\n",
		o.dispatcherThreads, std::getenv("PHYSX_AVBD_COMMON_STEP") ? std::getenv("PHYSX_AVBD_COMMON_STEP") : "default",
		std::getenv("PHYSX_NP_GEOMETRY_CERTIFICATES") ? std::getenv("PHYSX_NP_GEOMETRY_CERTIFICATES") : "off", m.completed,
		m.completed ? m.stepMs / m.completed : 0, m.maxStepMs, m.contactFrames,
		m.contactFrames ? m.contactMs / m.contactFrames : 0, m.completed ? m.observerMs / m.completed : 0);
	std::printf("[AVBD_GATE] schema=1 snippet=SnippetChainmail solver=%s case=mixed frames=%u completedFrames=%u status=%s "
		"chainmailOk=%u fixedOk=%u articOk=%u loopOk=%u maxFixedError=%.6g fixFinalY=%.6g minArtY=%.6g maxLoopError=%.6g "
		"finalCenterY=%.9g centerMinY=%.9g reboundRise=%.9g maxJointError=%.9g\n",
		Snippets::getSolverTypeName(o.solverType), o.frames, m.completed, pass ? "PASS" : "FAIL",
		unsigned(chainmailOk), unsigned(fixedOk), unsigned(articOk), unsigned(loopOk),
		double(maxFixedError), double(fixFinalY), double(minArtY), double(maxLoopError),
		double(m.finalCenterY), double(m.centerMinY), double(m.reboundRise), double(m.maxJointError));
	return pass ? Snippets::eHEADLESS_PASS : Snippets::eHEADLESS_GATE_FAILED;
}

// Multi-island scaling benchmark & correctness gate: 48 independent islands in
// one PxScene (16 closed 4-bar RevoluteJoint loops + 16 3-link maximal articulations
// + 16 FixedJoint box pairs) to verify coarse-grained IslandSolveStage scaling.
int runMultiIsland(const Snippets::HeadlessOptions& o)
{
	Snippets::TrackingErrorCallback errors;
	PxDefaultAllocator allocator;
	PxFoundation* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, allocator, errors);
	if(!foundation) return Snippets::eHEADLESS_GATE_FAILED;
	PxPhysics* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale(), true, NULL);
	if(!physics) { foundation->release(); return Snippets::eHEADLESS_GATE_FAILED; }
	const bool extensions = PxInitExtensions(*physics, NULL);
	PxDefaultCpuDispatcher* dispatcher = PxDefaultCpuDispatcherCreate(o.dispatcherThreads);
	PxSceneDesc d(physics->getTolerancesScale());
	d.gravity = PxVec3(0.0f, -9.81f, 0.0f);
	d.solverType = o.solverType;
	d.cpuDispatcher = dispatcher;
	d.filterShader = PxDefaultSimulationFilterShader;
	PxScene* scene = physics->createScene(d);
	PxMaterial* material = physics->createMaterial(0.5f, 0.5f, 0.2f);
	if(!extensions || !scene || !material)
	{
		PX_RELEASE(scene); PX_RELEASE(material); PX_RELEASE(dispatcher);
		if(extensions) PxCloseExtensions();
		PX_RELEASE(physics); PX_RELEASE(foundation);
		return Snippets::eHEADLESS_GATE_FAILED;
	}
	PxRigidStatic* ground = PxCreatePlane(*physics, PxPlane(0, 1, 0, 0), *material);
	scene->addActor(*ground);

	const PxU32 kCount = 16;
	std::vector<PxJoint*> joints;
	std::vector<PxMaximalArticulation*> artics;
	std::vector<PxRigidDynamic*> fixA(kCount, NULL), fixB(kCount, NULL);
	std::vector<PxMaximalArticulationLink*> artTip(kCount, NULL);
	std::vector<PxRevoluteJoint*> loopCheck;

	const PxQuat zAxis(PxHalfPi, PxVec3(0.0f, 1.0f, 0.0f));
	for(PxU32 idx = 0; idx < kCount; ++idx)
	{
		const PxReal ox = PxReal(idx % 4) * 10.0f - 15.0f;
		const PxReal oz = PxReal(idx / 4) * 10.0f - 15.0f;

		// 1. FixedJoint pair dropping onto ground.
		fixA[idx] = PxCreateDynamic(*physics, PxTransform(PxVec3(ox, 3.0f, oz)), PxBoxGeometry(0.5f, 0.5f, 0.5f), *material, 1.0f);
		fixB[idx] = PxCreateDynamic(*physics, PxTransform(PxVec3(ox + 1.2f, 3.0f, oz)), PxBoxGeometry(0.5f, 0.5f, 0.5f), *material, 1.0f);
		scene->addActor(*fixA[idx]);
		scene->addActor(*fixB[idx]);
		joints.push_back(PxFixedJointCreate(*physics, fixA[idx], PxTransform(PxVec3(0.6f, 0, 0)), fixB[idx], PxTransform(PxVec3(-0.6f, 0, 0))));

		// 2. 3-link PxMaximalArticulation pendulum.
		const PxReal ax = ox + 50.0f;
		PxMaximalArticulation* art = PxCreateMaximalArticulation(*physics);
		art->setArticulationFlag(PxMaximalArticulationFlag::eFIX_BASE, true);
		art->setArticulationFlag(PxMaximalArticulationFlag::eDISABLE_SELF_COLLISION, true);
		art->setSolverIterationCounts(16, 4);
		PxMaximalArticulationLink* base = art->createLink(NULL, PxTransform(PxVec3(ax, 12.0f, oz)));
		PxRigidActorExt::createExclusiveShape(base->getRigidDynamic(), PxBoxGeometry(0.3f, 0.3f, 0.3f), *material);
		PxRigidBodyExt::updateMassAndInertia(base->getRigidDynamic(), 1.0f);
		PxMaximalArticulationLink* l1 = art->createLink(base, PxTransform(PxVec3(ax + 1.0f, 12.0f, oz)));
		PxRigidActorExt::createExclusiveShape(l1->getRigidDynamic(), PxBoxGeometry(1.0f, 0.2f, 0.2f), *material);
		PxRigidBodyExt::updateMassAndInertia(l1->getRigidDynamic(), 1.0f);
		PxMaximalArticulationJoint* j1 = l1->getInboundJoint();
		j1->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
		j1->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
		j1->setParentPose(PxTransform(PxVec3(0), zAxis));
		j1->setChildPose(PxTransform(PxVec3(-1.0f, 0, 0), zAxis));
		PxMaximalArticulationLink* l2 = art->createLink(l1, PxTransform(PxVec3(ax + 3.0f, 12.0f, oz)));
		PxRigidActorExt::createExclusiveShape(l2->getRigidDynamic(), PxBoxGeometry(1.0f, 0.2f, 0.2f), *material);
		PxRigidBodyExt::updateMassAndInertia(l2->getRigidDynamic(), 1.0f);
		PxMaximalArticulationJoint* j2 = l2->getInboundJoint();
		j2->setJointType(PxMaximalArticulationJointType::eREVOLUTE);
		j2->setMotion(PxMaximalArticulationAxis::eTWIST, PxMaximalArticulationMotion::eFREE);
		j2->setParentPose(PxTransform(PxVec3(1.0f, 0, 0), zAxis));
		j2->setChildPose(PxTransform(PxVec3(-1.0f, 0, 0), zAxis));
		art->addToScene(*scene);
		artics.push_back(art);
		artTip[idx] = l2;

		// 3. Closed 4-bar RevoluteJoint loop.
		const PxReal lx = ox - 50.0f;
		PxRigidDynamic* bar[4] = {};
		const PxVec3 bp[4] = {
			PxVec3(lx - 1.0f, 8.0f, oz), PxVec3(lx + 1.0f, 8.0f, oz),
			PxVec3(lx + 1.0f, 6.0f, oz), PxVec3(lx - 1.0f, 6.0f, oz)
		};
		for(PxU32 k = 0; k < 4; ++k)
		{
			bar[k] = PxCreateDynamic(*physics, PxTransform(bp[k]), PxBoxGeometry(0.25f, 0.25f, 0.25f), *material, 1.0f);
			scene->addActor(*bar[k]);
		}
		PxRevoluteJoint* lj[5] = {
			PxRevoluteJointCreate(*physics, NULL, PxTransform(PxVec3(lx - 1.0f, 9.0f, oz), zAxis), bar[0], PxTransform(PxVec3(0, 1.0f, 0), zAxis)),
			PxRevoluteJointCreate(*physics, bar[0], PxTransform(PxVec3(1.0f, 0, 0), zAxis), bar[1], PxTransform(PxVec3(-1.0f, 0, 0), zAxis)),
			PxRevoluteJointCreate(*physics, bar[1], PxTransform(PxVec3(0, -1.0f, 0), zAxis), bar[2], PxTransform(PxVec3(0, 1.0f, 0), zAxis)),
			PxRevoluteJointCreate(*physics, bar[2], PxTransform(PxVec3(-1.0f, 0, 0), zAxis), bar[3], PxTransform(PxVec3(1.0f, 0, 0), zAxis)),
			PxRevoluteJointCreate(*physics, bar[3], PxTransform(PxVec3(0, 1.0f, 0), zAxis), bar[0], PxTransform(PxVec3(0, -1.0f, 0), zAxis))
		};
		for(PxU32 k = 0; k < 5; ++k) joints.push_back(lj[k]);
		for(PxU32 k = 1; k < 5; ++k) loopCheck.push_back(lj[k]);
	}

	double stepMs = 0.0, maxStepMs = 0.0;
	PxReal maxFixedError = 0.0f, maxLoopError = 0.0f, minArtY = PX_MAX_F32;
	bool ok = true, finite = true;
	PxU32 completed = 0;
	for(PxU32 f = 0; ok && f < o.frames; ++f)
	{
		for(PxMaximalArticulation* a : artics) if(a) a->preStep();
		const auto t0 = std::chrono::steady_clock::now();
		if(!scene->simulate(o.dt) || !scene->fetchResults(true)) { ok = false; break; }
		const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		stepMs += ms;
		maxStepMs = PxMax(maxStepMs, ms);
		++completed;
		for(PxU32 idx = 0; idx < kCount; ++idx)
		{
			const PxVec3 fa = fixA[idx]->getGlobalPose().transform(PxVec3(0.6f, 0, 0));
			const PxVec3 fb = fixB[idx]->getGlobalPose().transform(PxVec3(-0.6f, 0, 0));
			finite &= fa.isFinite() && fb.isFinite() && artTip[idx]->getGlobalPose().isFinite();
			maxFixedError = PxMax(maxFixedError, (fa - fb).magnitude());
			minArtY = PxMin(minArtY, artTip[idx]->getGlobalPose().p.y);
		}
		for(PxRevoluteJoint* rj : loopCheck)
		{
			PxRigidActor *a = NULL, *b = NULL;
			rj->getActors(a, b);
			const PxVec3 pa = a->getGlobalPose().transform(rj->getLocalPose(PxJointActorIndex::eACTOR0)).p;
			const PxVec3 pb = b->getGlobalPose().transform(rj->getLocalPose(PxJointActorIndex::eACTOR1)).p;
			finite &= pa.isFinite() && pb.isFinite();
			maxLoopError = PxMax(maxLoopError, (pa - pb).magnitude());
		}
	}

	const PxReal fixFinalY = fixA[0]->getGlobalPose().p.y;
	for(PxJoint* j : joints) if(j) j->release();
	for(PxMaximalArticulation* a : artics) if(a) a->release();
	PX_RELEASE(scene); PX_RELEASE(material); PX_RELEASE(dispatcher);
	PxCloseExtensions();
	PX_RELEASE(physics); PX_RELEASE(foundation);

	const bool fixedOk = maxFixedError < 0.02f && fixFinalY > 0.35f && fixFinalY < 1.5f;
	const bool articOk = minArtY < 10.5f && minArtY > 6.0f;
	const bool loopOk = maxLoopError < 0.05f;
	const bool pass = ok && finite && !errors.getFatalCount() && fixedOk && articOk && loopOk;
	std::printf("[MULTI_ISLAND_TIMING] workers=%u islands=%u completed=%u averageStepMs=%.9g maxStepMs=%.9g\n",
		o.dispatcherThreads, kCount * 3u, completed, completed ? stepMs / completed : 0.0, maxStepMs);
	std::printf("[AVBD_GATE] schema=1 snippet=SnippetChainmail solver=%s case=multi-island frames=%u completedFrames=%u status=%s "
		"islands=%u fixedOk=%u articOk=%u loopOk=%u maxFixedError=%.6g fixFinalY=%.6g minArtY=%.6g maxLoopError=%.6g\n",
		Snippets::getSolverTypeName(o.solverType), o.frames, completed, pass ? "PASS" : "FAIL",
		kCount * 3u, unsigned(fixedOk), unsigned(articOk), unsigned(loopOk),
		double(maxFixedError), double(fixFinalY), double(minArtY), double(maxLoopError));
	return pass ? Snippets::eHEADLESS_PASS : Snippets::eHEADLESS_GATE_FAILED;
}
