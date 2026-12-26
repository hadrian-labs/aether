// include/basalt/product.hpp - the name people see.
//
// This engine is Aether, built on Basalt. The code keeps Basalt's names, so a new Basalt version can be taken over; what a person
// reads or types (the programs, their messages and help, the model files) carries Aether's, and takes it from here.
#pragma once

#include <cstddef>
#include <string>

namespace basalt::product {

inline constexpr const char* kName = "Aether";
inline constexpr const char* kCommand = "aether";   ///< the program, the source of its log lines, the suffix of its model files

/// A log tag as it is written: "basalt load" as "aether load".
inline std::string tag(const char* t) {
    const std::string s = t;
    return s.compare(0, 6, "basalt") == 0 ? kCommand + s.substr(6) : s;
}

/// A log line of this engine, read back, with the tag the code gives it: "aether load: ..." as "basalt load: ...".
inline std::string code_line(const std::string& line) {
    const std::string own = kCommand;
    return line.compare(0, own.size(), own) == 0 ? "basalt" + line.substr(own.size()) : line;
}

/// A help text with the name in it, as it is printed: the word "basalt" in each of its spellings, "BASALT_" variables apart.
inline std::string text(std::string s) {
    for (size_t i = 0; i + 6 <= s.size(); ++i) {
        const bool lower = s.compare(i, 6, "basalt") == 0;
        if (lower || s.compare(i, 6, "Basalt") == 0) s.replace(i, 6, lower ? kCommand : kName);
    }
    return s;
}

}  // namespace basalt::product
