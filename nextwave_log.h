// Logging shared between engine.exe and the plugin DLLs.
//
// The engine owns the real logger (console + logs/engine_<date>_<time>.log). Each plugin DLL has
// its own copy of spdlog, so after loading a plugin the engine calls the plugin's exported
// set_log_callback(fn, name). From then on the plugin's spdlog calls (and anything it writes
// to std::cout) are forwarded to the engine's logger under the plugin's name, e.g. [flir].
//
// Only plain C types cross the DLL boundary, which keeps this safe even though each module
// has its own C runtime (/MT).
#pragma once

// level: an spdlog::level::level_enum value. name: short plugin name. msg: one formatted line.
typedef void (*nw_log_fn)(int level, const char* name, const char* msg);

#define NW_SET_LOG_CALLBACK "set_log_callback"
typedef void (*nw_set_log_callback_fn)(nw_log_fn fn, const char* name);

// Not logging, but also shared by the engine and plugins: the engine puts the config folder
// (its command-line argument) in this environment variable before loading the plugins.
#define NEXTWAVE_CONFIG_DIR_ENV "NEXTWAVE_CONFIG_DIR"
