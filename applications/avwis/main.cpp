#include "execution/Launch.H"
#include "simulation/Check.H"

int main(int argc, char** argv)
{
    return avwis::launch(argc, argv, "avwis", avwis::check_simulation);
}
