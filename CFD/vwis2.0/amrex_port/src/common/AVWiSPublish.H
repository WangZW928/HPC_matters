#ifndef AVWIS_PUBLISH_H_
#define AVWIS_PUBLISH_H_

#include <cerrno>
#include <filesystem>
#include <system_error>

#ifdef __linux__
#include <fcntl.h>
#include <linux/fs.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace avwis {

// Publish a complete sibling directory on the I/O rank. Linux can reject a
// competing writer atomically. Other platforms require exclusive ownership
// of the destination name between the status check and the rename.
inline void publish_directory(std::filesystem::path const& staging,
                              std::filesystem::path const& target)
{
    namespace fs = std::filesystem;
#if defined(__linux__) && defined(SYS_renameat2) && defined(RENAME_NOREPLACE)
    if (::syscall(SYS_renameat2, AT_FDCWD, staging.c_str(), AT_FDCWD, target.c_str(),
                  RENAME_NOREPLACE) != 0) {
        throw fs::filesystem_error("cannot publish directory", staging, target,
                                   std::error_code(errno, std::generic_category()));
    }
#else
    if (fs::exists(fs::symlink_status(target))) {
        throw fs::filesystem_error("destination already exists", target,
                                   std::make_error_code(std::errc::file_exists));
    }
    fs::rename(staging, target);
#endif
}

} // namespace avwis
#endif
