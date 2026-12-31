#include "execution/Launch.H"
#include "simulation/Check.H"
#ifdef AVWIS_RUN
#include "simulation/Run.H"
#endif

int main(int argc, char** argv)
{
#ifdef AVWIS_RUN
    return avwis::launch(argc, argv, "avwis", avwis::check_simulation, avwis::run_simulation);
#else
    return avwis::launch(argc, argv, "avwis", avwis::check_simulation);
#endif
}
