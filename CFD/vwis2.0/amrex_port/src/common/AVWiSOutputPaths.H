#ifndef AVWIS_OUTPUT_PATHS_H_
#define AVWIS_OUTPUT_PATHS_H_

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace avwis {

inline std::filesystem::path resolved_path(const std::string& name)
{
    namespace fs = std::filesystem;
    fs::path candidate = fs::absolute(name);
    for (int depth = 0; fs::is_symlink(fs::symlink_status(candidate)); ++depth) {
        if (depth >= 40) {
            throw std::runtime_error("Too many symbolic links in path "+name);
        }
        const auto target = fs::read_symlink(candidate);
        candidate = target.is_absolute() ? target : candidate.parent_path()/target;
    }
    // weakly_canonical also resolves aliases in the existing parent path,
    // even when the final destination does not exist yet.
    const auto resolved = fs::weakly_canonical(candidate);
    return resolved.has_filename() || resolved == resolved.root_path() ? resolved : resolved.parent_path();
}

inline bool existing_path_alias(const std::filesystem::path& first, const std::filesystem::path& second)
{
    namespace fs = std::filesystem;
    return fs::exists(first) && fs::exists(second) && fs::equivalent(first,second);
}

inline bool same_path(const std::string& first, const std::string& second)
{
    if (first.empty() || second.empty()) {
        return false;
    }
    const auto a = resolved_path(first);
    const auto b = resolved_path(second);
    return a == b || existing_path_alias(a,b);
}

inline bool paths_overlap(const std::filesystem::path& first, const std::filesystem::path& second)
{
    if (first.empty() || second.empty()) {
        return false;
    }
    const auto [a,b] = std::mismatch(first.begin(),first.end(),second.begin(),second.end());
    return a == first.end() || b == second.end() || existing_path_alias(first,second);
}

} // namespace avwis

#endif
