#ifndef AVWIS_LEGACY_COLLISION_CASES_H_
#define AVWIS_LEGACY_COLLISION_CASES_H_

#include "AVWiSIBLegacyCollision.H"

namespace collision_cases {

using namespace avwis::ibm;

struct Case {
    char const* name;
    std::vector<LegacyCylinder> input;
};

inline LegacyCylinder body(Vec center, Vec velocity, Vec displacement = {})
{
    return {center,{displacement,velocity,.25,-.5}};
}

inline std::vector<Case> samples()
{
    auto const a = body({0,0,0},{0,2,3});
    auto const b = body({0,.5,0},{0,-1,4});
    auto const c = body({0,1.25,0},{0,.25,-3});
    return {
        {"single",{a}},
        {"apart",{a,c}},
        {"touching",{a,body({0,1,0},{0,-2,3})}},
        {"inside_ulp",{a,body({0,std::nextafter(1.,0.),0},{0,-2,3})}},
        {"outside_ulp",{a,body({0,std::nextafter(1.,2.),0},{0,-2,3})}},
        {"approaching",{a,b}},
        {"swapped",{b,a}},
        {"separating",{body({0,0,0},{0,-2,3}),body({0,.5,0},{0,1,4})}},
        {"tangent",{body({0,0,0},{0,0,3}),body({0,.5,0},{0,0,4})}},
        {"oblique",{a,body({0,.3,.4},{0,-1,4})}},
        {"axial_speed",{body({0,0,0},{3,2,3}),body({0,.5,0},{-4,-1,4})}},
        {"axial_offset",{a,body({.3,.4,0},{0,-1,4})}},
        {"miss_yz",{a,body({1,.4,0},{0,-1,4})}},
        {"stale_far",{a,body({0,1.25,0},{0,-1,4},{0,-.75,0})}},
        {"stale_close",{a,body({0,.5,0},{0,-1,4},{0,1,0})}},
        {"ordered",{a,b,c}},
        {"reversed",{c,b,a}},
        {"two_contacts",{a,b,body({0,-.5,0},{0,1,0})}}
    };
}

} // namespace collision_cases

#endif
