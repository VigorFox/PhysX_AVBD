// Only for the static, opt-in WSL 1 test clients. Set Foundation's mutex
// protocol before creating any PhysX objects. Native builds use ClassicMain.
#include <pthread.h>
#include <cstdio>
namespace physx { bool PxSetMutexProtocol(int protocol); }
extern int snippetMain(int argc, const char* const* argv);

int main(int argc, char** argv)
{
    if(!physx::PxSetMutexProtocol(PTHREAD_PRIO_NONE))
        return 2;
    std::fprintf(stderr, "[AVBD_HEADLESS] mutexProtocol=PTHREAD_PRIO_NONE\n");
    return snippetMain(argc, argv);
}
