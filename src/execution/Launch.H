#pragma once

#include <iosfwd>

namespace avwis {

struct Inputs;
using Check = void(const Inputs&, std::ostream&);

int launch(int argc, char** argv, const char* app, Check& check, Check* run = nullptr);

} // namespace avwis
