#ifndef AVWIS_JSON_H_
#define AVWIS_JSON_H_

#include <string>
#include <string_view>

namespace avwis {

// Quote a UTF-8 string for JSON, including control characters in file names.
inline std::string json_string(std::string_view text)
{
    constexpr char hex[] = "0123456789abcdef";
    std::string result;
    result.reserve(text.size() + 2);
    result += '"';
    for (unsigned char c : text) {
        if (c == '"' || c == '\\') {
            result += '\\';
            result += c;
        } else if (c < 0x20) {
            result += "\\u00";
            result += hex[c >> 4];
            result += hex[c & 15];
        } else {
            result += c;
        }
    }
    result += '"';
    return result;
}

} // namespace avwis
#endif
