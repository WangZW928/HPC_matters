#include "execution/Launch.H"
#include "mesh/Hierarchy.H"

int main(int argc, char** argv)
{
    return avwis::launch(argc, argv, "avwis_mesh", avwis::check_mesh);
}
