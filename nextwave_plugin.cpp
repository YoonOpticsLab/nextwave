#include <json.hpp>
using json=nlohmann::json;
#include "spdlog/spdlog.h"
#include "spdlog/sinks/base_sink.h"
#include <iostream>
#include <mutex>
#include <streambuf>
#include <string>
#include "nextwave_log.h"

// ---- Logging: forward this plugin's spdlog output (and std::cout) to the engine's logger ----

// spdlog sink that hands each formatted message to the engine's callback.
class nw_forward_sink : public spdlog::sinks::base_sink<std::mutex> {
public:
  nw_forward_sink(nw_log_fn fn, const char* name) : fn_(fn), name_(name) {}
protected:
  void sink_it_(const spdlog::details::log_msg& msg) override {
    std::string text(msg.payload.data(), msg.payload.size());
    fn_((int)msg.level, name_.c_str(), text.c_str());
  }
  void flush_() override {}
private:
  nw_log_fn fn_;
  std::string name_;
};

// Turns std::cout output into one log line per line (info level), so leftover cout calls
// (e.g. from vendor sample code) still land in the log with a timestamp.
class nw_cout_to_log : public std::streambuf {
protected:
  int overflow(int c) override {
    std::lock_guard<std::mutex> lock(mutex_);
    if (c == '\n' || c == EOF) {
      emit();
    } else {
      line_ += (char)c;
    }
    return c == EOF ? 0 : c;
  }
  int sync() override {
    std::lock_guard<std::mutex> lock(mutex_);
    emit();
    return 0;
  }
private:
  void emit() {
    // Drop blank lines and trailing whitespace (the Spinnaker sample code prints lots of "endl << endl").
    size_t end = line_.find_last_not_of(" \t\r");
    if (end != std::string::npos)
      spdlog::info("{}", line_.substr(0, end + 1));
    line_.clear();
  }
  std::string line_;
  std::mutex mutex_;
};

// Called by the engine right after loading this plugin, before init().
#if _WIN64
extern "C" __declspec(dllexport) void set_log_callback(nw_log_fn fn, const char* name)
#else
extern "C" void set_log_callback(nw_log_fn fn, const char* name)
#endif
{
  auto logger = std::make_shared<spdlog::logger>(name, std::make_shared<nw_forward_sink>(fn, name));
  logger->set_level(spdlog::level::trace); // The engine's logger decides what's shown
  spdlog::set_default_logger(logger);

  static nw_cout_to_log cout_buf;
  std::cout.rdbuf(&cout_buf);
}

#if _WIN64
#include <windows.h>
#include <strsafe.h>
#include "boost/interprocess/windows_shared_memory.hpp"
#else
#include <boost/interprocess/shared_memory_object.hpp>
// On unix, for dl* functions:
#include <dlfcn.h>
#endif

#include <boost/interprocess/mapped_region.hpp>

using namespace boost::interprocess;

// Put this in a file in order to declare local vars to access shmem
#if _WIN64
windows_shared_memory shmem1;
windows_shared_memory shmem2;
windows_shared_memory shmem3;
windows_shared_memory shmem4;
#else
shared_memory_object shmem1;
shared_memory_object shmem2;
shared_memory_object shmem3;
shared_memory_object shmem4;
#endif
mapped_region shmem_region1;
mapped_region shmem_region2;
mapped_region shmem_region3;
mapped_region shmem_region4;

struct shmem_header* gpShmemHeader;
void* gpShmemImages;
struct shmem_boxes_header* gpShmemBoxes;
struct shmem_log_entry* gpShmemLog;

// For NextWave Plugin
#pragma pack(push,1)
#include "memory_layout.h"
#include "layout_boxes.h"
#include "layout_log.h"
#pragma pack(pop) // restore previous setting

#if _WIN64
// Windows: statically link module into .EXE
#include <windows.h>
#define PLUGIN_API(prefix,which,params) extern "C"  __declspec(dllexport) int prefix##_##which(params)
//#define PLUGIN_API(prefix,which,params) extern "C"  __declspec(dllexport) int which(params)
#else
// Linux: Put in .DLL/.SO
#define PLUGIN_API(prefix,which,params) extern "C" int which(params)
#endif

static void plugin_access_shmem( void ) {
#if _WIN64
  shmem1=windows_shared_memory(open_or_create, SHMEM_HEADER_NAME, read_write, (size_t)SHMEM_HEADER_SIZE);
  shmem2=windows_shared_memory(open_or_create, SHMEM_BUFFER_NAME, read_write, (size_t)SHMEM_BUFFER_SIZE);
  shmem3=windows_shared_memory(open_or_create, SHMEM_BUFFER_NAME_BOXES, read_write, (size_t)sizeof(shmem_boxes_header));
  shmem4=windows_shared_memory(open_or_create, SHMEM_LOG_NAME, read_write, (size_t)(sizeof(struct shmem_log_entry)*SHMEM_LOG_MAX));
#else
  shmem1=shared_memory_object(open_or_create, SHMEM_HEADER_NAME, read_write);
  shmem2=shared_memory_object(open_or_create, SHMEM_BUFFER_NAME, read_write);
  shmem3=shared_memory_object(open_or_create, SHMEM_BUFFER_NAME_BOXES, read_write);
  shmem4=shared_memory_object(open_or_create, SHMEM_LOG_NAME, read_write);
#endif

  shmem_region1=mapped_region(shmem1, read_write);
  shmem_region2=mapped_region(shmem2, read_write);
  shmem_region3=mapped_region(shmem3, read_write);
  shmem_region4=mapped_region(shmem4, read_write);

#if _WIN64
#else
  shmem1.truncate((size_t)SHMEM_HEADER_SIZE);
  shmem2.truncate((size_t)SHMEM_BUFFER_SIZE);
  shmem3.truncate((size_t)sizeof(shmem_boxes_header));
  shmem4.truncate((size_t) (sizeof(struct shmem_log_entry)*SHMEM_LOG_MAX));
#endif

  gpShmemHeader= (struct shmem_header*) shmem_region1.get_address();
  gpShmemImages = (void*) shmem_region2.get_address(); //TODO: depends on image type?
  gpShmemBoxes = (struct shmem_boxes_header*) shmem_region3.get_address();
  gpShmemLog = (struct shmem_log_entry*) shmem_region4.get_address();
}
