// # List of plugins
// #Processing_chain:
//- Camera -> centroids -> Zernikes -> AO


// #During each plugin, only change parameters when not processing. (i.e., between frames)

//#Closed loop

// https://stackoverflow.com/questions/11741580/dlopen-loadlibrary-on-same-application

#if 0
#include <thread>

void thread_entry(int foo, int bar)
{
  int result = foo + bar;
  // Do something with that, I guess
}


// Elsewhere in some part of the galaxy
std::thread thread(thread_entry, 5, 10);
// And probably
thread.detach();

// Or
std::thread(thread_entry).detach();
#endif //0

#include <iostream>
#include <fstream>
#include <list>

#include <chrono>
#include <thread>

#if _WIN64
  #include <windows.h>
  #include <strsafe.h>
  #include "boost/interprocess/windows_shared_memory.hpp"
  
  #define PLUGIN_API(prefix,which,params) extern "C"  __declspec(dllexport) int prefix##_##which(params)
  PLUGIN_API(centroiding,process,char *params); // TODO: test
#else
  #include <boost/interprocess/shared_memory_object.hpp>
  // On unix, for dl* functions:
  #include <dlfcn.h>
#endif
#include <boost/interprocess/mapped_region.hpp>

// For timing stuff:
#define BOOST_CHRONO_HEADER_ONLY
#include "boost/chrono.hpp"
using namespace std::chrono;

#include "spdlog/spdlog.h"
#include "spdlog/sinks/stdout_color_sinks.h"
#include "spdlog/sinks/basic_file_sink.h"
#include <ctime>
#include <mutex>
#include "nextwave_log.h"
#include <sys/stat.h>

// ---- Logging ----
// Console + output/logs/engine_<date>_<time>.log. Plugins log through this too (see nextwave_log.h),
// each under its own name, e.g. [flir], [alpao].
#define NW_LOG_PATTERN "[%Y-%m-%d %H:%M:%S.%e] [%-11n] [%^%l%$] %v"

static void setup_logging(void)
{
  char stamp[32];
  std::time_t now = std::time(nullptr);
  std::strftime(stamp, sizeof(stamp), "%Y-%m-%d_%H-%M-%S", std::localtime(&now));
  std::string filename = std::string("output/logs/engine_") + stamp + ".log";

  auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
  std::vector<spdlog::sink_ptr> sinks{ console_sink };
  try {
    sinks.push_back(std::make_shared<spdlog::sinks::basic_file_sink_mt>(filename)); // Creates output/logs/ if needed
  } catch (const spdlog::spdlog_ex& e) {
    std::cerr << "Can't open log file " << filename << ": " << e.what() << "\n"; // Console logging still works
  }

  auto logger = std::make_shared<spdlog::logger>("engine", sinks.begin(), sinks.end());
  logger->set_pattern(NW_LOG_PATTERN);
  logger->set_level(spdlog::level::debug);
  logger->flush_on(spdlog::level::info); // Every line reaches the file at once, so a crash loses nothing
  spdlog::set_default_logger(logger);
  spdlog::info("Logging to {}", filename);
}

// Plugins call this (through their set_log_callback) for every message they log.
static void log_from_plugin(int level, const char* name, const char* msg)
{
  static std::mutex mutex;
  std::shared_ptr<spdlog::logger> logger;
  {
    std::lock_guard<std::mutex> lock(mutex);
    logger = spdlog::get(name);
    if (!logger) {
      logger = spdlog::default_logger()->clone(name); // Same console + file sinks, different name
      spdlog::register_logger(logger);
    }
  }
  logger->log((spdlog::level::level_enum)level, "{}", msg);
}

// Hints: https://stackoverflow.com/questions/11741580/dlopen-loadlibrary-on-same-application

#if _WIN64
void ErrorExit(LPTSTR lpszFunction) 
{ 
    // Retrieve the system error message for the last-error code

    LPVOID lpMsgBuf;
    LPVOID lpDisplayBuf;
    DWORD dw = GetLastError(); 

    if (dw==0) {
      return;
    }

    FormatMessage(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | 
        FORMAT_MESSAGE_FROM_SYSTEM |
        FORMAT_MESSAGE_IGNORE_INSERTS,
        NULL,
        dw,
        MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        (LPTSTR) &lpMsgBuf,
        0, NULL );

    // Display the error message and exit the process

    lpDisplayBuf = (LPVOID)LocalAlloc(LMEM_ZEROINIT, 
        (lstrlen((LPCTSTR)lpMsgBuf) + lstrlen((LPCTSTR)lpszFunction) + 40) * sizeof(TCHAR)); 
    StringCchPrintf((LPTSTR)lpDisplayBuf, 
        LocalSize(lpDisplayBuf) / sizeof(TCHAR),
        TEXT("%s failed with error %d: %s"), 
        lpszFunction, dw, lpMsgBuf);
    spdlog::error("{}", (const char*)lpDisplayBuf);
    MessageBox(NULL, (LPCTSTR)lpDisplayBuf, TEXT("Error"), MB_OK); 

    LocalFree(lpMsgBuf);
    LocalFree(lpDisplayBuf);
    //ExitProcess(dw); 
}
#endif

void chkerr(void)
{
#if _WIN64
	ErrorExit("");
#else
  char *errstr = dlerror();
  if (errstr != NULL) {
    spdlog::error("{}", errstr);
  }
#endif
}

#define PLUGIN_API(prefix,which,params) int prefix##which(params)
PLUGIN_API(centroiding,init,char *params);

#include <json.hpp>
using json=nlohmann::ordered_json;

#pragma pack(push,1)
#include "memory_layout.h"
#include "layout_boxes.h"
#include "layout_log.h"
#pragma pack(pop) // restore previous setting

struct module {
public:
  std::string name;
  // TODO: port # for pipe comm
  void *handle; // Does this work for Windows also?
  int (*fp_init)(const char*);
  int (*fp_close)(const char*);
  int (*fp_do_process)(const char*);
  int (*fp_set_params)(const char*);
  int (*fp_get_params)(const char*);
};

int load_module(std::string name, std::string params, std::list<struct module> &listModules)
{
#if _WIN64
  void *handle=0;
#else
  void *handle=0;
#endif

  struct module aModule;

  // If name does NOT begin with plugin, bail.
  if (name.find("plugin") != 0) {
    return -1;
  };

  spdlog::info("Name: {}", name);
  std::string short_name = name.substr(std::string("plugin_").size()); // Log name, e.g. "flir"
  bool in_exe = false; // Centroiding is linked into the exe and already uses the engine's logger
#if _WIN64
  if (name=="plugin_centroiding") {
    in_exe = true;
    spdlog::info("Local exe override");
    // Centroiding need to live in the EXE (I think linking with the AF DLL problematic)
    handle=GetModuleHandle(NULL);
  } else {
    name += std::string(".dll");
    handle=LoadLibrary(name.c_str());
  }
#else
  name = std::string("./lib") + name + std::string(".so");
  handle=dlopen(name.c_str(), RTLD_NOW|RTLD_LOCAL);
#endif

  if (handle==0) { // LoadLibrary/dlopen return NULL on failure
#if _WIN64
    // 126 = the DLL or one of ITS dependencies (e.g. a vendor SDK DLL not on PATH) wasn't found
    spdlog::error("Couldn't load '{}' (Windows error {}). Are the SDK folders on PATH (runonce.bat)?",
                  name, (unsigned long)GetLastError());
#else
    spdlog::error("Couldn't load '{}': {}", name, dlerror());
#endif
    return -1;
  };

  // Route the plugin's logging through ours, before its init() runs.
  if (!in_exe) {
    nw_set_log_callback_fn set_log_callback;
#if _WIN64
    *(void **)(&set_log_callback) = (void *)GetProcAddress((HMODULE)handle, NW_SET_LOG_CALLBACK);
#else
    *(void **)(&set_log_callback) = dlsym(handle, NW_SET_LOG_CALLBACK);
#endif
    if (set_log_callback)
      set_log_callback(log_from_plugin, short_name.c_str());
    else
      spdlog::warn("{} has no {}(): its messages won't be in the log", name, NW_SET_LOG_CALLBACK);
  }

  // Error check. What to do if can't load?
  //chkerr();

  int (*fptr1)(const char*);
  int (*fptr2)(const char*);
  int (*fptr3)(const char*);

#if _WIN64
  std::string prefix="";
  if (name=="plugin_centroiding") {
    prefix="centroiding_";
  }
  std::string name1=prefix+"init";
  spdlog::info("trying: {}", name1 );
  *(int **)(&fptr1)=(int *)GetProcAddress((HMODULE)handle,name1.c_str());
  std::string name2=prefix+"process";
  *(int **)(&fptr2)=(int *)GetProcAddress((HMODULE)handle,name2.c_str());
  std::string name3=prefix+"plugin_close";
  *(int **)(&fptr3)=(int *)GetProcAddress((HMODULE)handle,name3.c_str());
#else
  *(int **)(&fptr1) = (int *)dlsym(handle,"init");
  *(int **)(&fptr2) = (int *)dlsym(handle,"process");
  *(int **)(&fptr3) = (int *)dlsym(handle,"plugin_close");
#endif
 
  aModule.handle=handle;
  aModule.name = name;
  aModule.fp_init=fptr1;
  aModule.fp_do_process=fptr2;
  aModule.fp_close=fptr3;

 //chkerr(); // I think this is the one that was failing on the first module

 if (aModule.fp_init==NULL || aModule.fp_do_process==NULL || aModule.fp_close==NULL) {
   spdlog::error("{} is missing init/process/plugin_close", name);
   return -1;
 }

 spdlog::info("Loaded {} {}", name, handle);
 int result=(**aModule.fp_init)(params.c_str());
 if (result != 0)
   spdlog::error("{} init failed (returned {})", name, result);
 else
   spdlog::info("Inited {} {}", name, handle);

 listModules.push_back(aModule);
 return 0; // OK
}

using std::to_string;

int main(int argc, char** argv)
{
  setup_logging();

  if (argc<2) {
    spdlog::error("Usage: engine <config folder>   (the folder holding config.json, DM files, etc.)");
    exit(-1);
  };

  // The argument is the config folder (holding config.json, the DM files, ...).
  // A path to a .json file still works: its folder is then the config folder.
  std::string config_dir = argv[1];
  std::string filename_config;
  struct stat st;
  if (stat(config_dir.c_str(), &st)==0 && (st.st_mode & S_IFDIR)) {
    filename_config = config_dir + "/config.json";
  } else {
    filename_config = config_dir;
    size_t slash = config_dir.find_last_of("/\\");
    config_dir = (slash==std::string::npos) ? "." : config_dir.substr(0, slash);
  }
  // Plugins (e.g. the Alpao DM files) find the config folder through this variable.
#if _WIN32
  _putenv_s(NEXTWAVE_CONFIG_DIR_ENV, config_dir.c_str());
#else
  setenv(NEXTWAVE_CONFIG_DIR_ENV, config_dir.c_str(), 1);
#endif

  spdlog::info("Config folder {}, config file {}", config_dir, filename_config);
  {
    std::ifstream test(filename_config);
    if (!test.good()) {
      spdlog::error("Cannot open config file {}", filename_config);
      exit(-1);
    }
  }

  using namespace boost::interprocess;
#if _WIN64
    windows_shared_memory shmem1(open_or_create, SHMEM_HEADER_NAME, read_write, (size_t)SHMEM_HEADER_SIZE);
    windows_shared_memory shmem2(open_or_create, SHMEM_BUFFER_NAME, read_write, (size_t)SHMEM_BUFFER_SIZE);
    windows_shared_memory shmem3(open_or_create, SHMEM_BUFFER_NAME_BOXES, read_write, (size_t)sizeof(shmem_boxes_header));
    windows_shared_memory shmem4(open_or_create, SHMEM_LOG_NAME, read_write, (size_t)(sizeof(shmem_log_entry)*SHMEM_LOG_MAX));
#else
    struct shm_remove
    {
      shm_remove() {
        shared_memory_object::remove(SHMEM_HEADER_NAME);
        shared_memory_object::remove(SHMEM_BUFFER_NAME);
        shared_memory_object::remove(SHMEM_BUFFER_NAME_BOXES);
        shared_memory_object::remove(SHMEM_LOG_NAME);
        spdlog::info("Ok. removed");
      }
      ~shm_remove() {
        shared_memory_object::remove(SHMEM_HEADER_NAME);
        shared_memory_object::remove(SHMEM_BUFFER_NAME);
        shared_memory_object::remove(SHMEM_BUFFER_NAME_BOXES);
        shared_memory_object::remove(SHMEM_LOG_NAME);
        spdlog::info("Removed"); }
    } remover;

    shared_memory_object shmem1(open_or_create, SHMEM_HEADER_NAME, read_write);
    shmem1.truncate((size_t)SHMEM_HEADER_SIZE);
    shared_memory_object shmem2(open_or_create, SHMEM_BUFFER_NAME, read_write);
    shmem2.truncate((size_t)SHMEM_BUFFER_SIZE);
    shared_memory_object shmem3(open_or_create, SHMEM_BUFFER_NAME_BOXES, read_write);
    shmem3.truncate((size_t)sizeof(shmem_boxes_header));
    shared_memory_object shmem4(open_or_create, SHMEM_LOG_NAME, read_write);
    shmem4.truncate((size_t)(sizeof(shmem_log_entry)*SHMEM_LOG_MAX));
    //spdlog::info("Siz: {}",sizeof(shmem_boxes_header) );
#endif

    // Common to both OSes:
    mapped_region shmem_region1{ shmem1, read_write };
    mapped_region shmem_region2{ shmem2, read_write };
    mapped_region shmem_region3{ shmem3, read_write };
    mapped_region shmem_region4{ shmem4, read_write };

  struct shmem_header* pShmem1 = (struct shmem_header*) shmem_region1.get_address();
  struct shmem_boxes_header* pShmemBoxes = (struct shmem_boxes_header*) shmem_region3.get_address();
  struct shmem_log_entry* pShmemLog = (struct shmem_log_entry*) shmem_region4.get_address();

  // Clear these before anything else, since num_boxes is the sentinel for "UI is ready".
  // This must happen BEFORE loading plugins: camera init can take seconds, and the UI
  // (started at the same time) may already have written its boxes by then.
  pShmemBoxes->num_boxes=0;
  pShmem1->log_index=0;
  pShmem1->ui_heartbeat=0; // The UI adds 1 every 0.5 s; see UI_HEARTBEAT_TIMEOUT_S

  // Read config file with modules
  std::list<struct module> listModules;
  std::ifstream fil(filename_config);
  json jdata = json::parse(fil);
  for (json::iterator it = jdata.begin(); it != jdata.end(); ++it) {

    std::string name=it.key();
    std::string value=to_string(it.value());

    if (name.find("plugin") != 0)
      continue; // Not a plugin (e.g. "params"): nothing to load

    spdlog::info("{} About to load", name);

    int err=load_module(name, value, listModules);
    if (err==0)
      spdlog::info("{} Loaded OK", name);
  }
	spdlog::info("Before Q");
	spdlog::info("{} modules", listModules.size());

  pShmem1->total_frames=0;
  pShmem1->recording=0;

#define REP_LOG 10

#define CLOCK_MULT 1e5
  typedef boost::chrono::duration<long long, boost::micro> microseconds_type;
  typedef boost::chrono::seconds mst;

  pShmem1->frames_left=-1; // Since unsigned, this will actually be a huge number

// Automatically stop if the UI hasn't set a mode and search boxes within this many seconds.
// The UI and engine start together (run_nextwave.bat) and UI startup can take well over 10 s
// on a cold start, so this needs plenty of slack.
#define START_TIMEOUT 60
  spdlog::info("Waiting up to {} s for UI", START_TIMEOUT);
  boost::chrono::high_resolution_clock::time_point time_wait_sync = boost::chrono::high_resolution_clock::now();
  while ( pShmem1->mode==MODE_OFF || pShmemBoxes->num_boxes==0 ) {
    // sleep until the UI is ready to tell us to do something
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    boost::chrono::high_resolution_clock::time_point time_now = boost::chrono::high_resolution_clock::now();
	boost::chrono::duration<double>time_waiting = (time_now - time_wait_sync);
	if (time_waiting.count() > START_TIMEOUT) {
		spdlog::error("Timeout waiting for UI ({} s): mode={}, num_boxes={}", START_TIMEOUT, (int)pShmem1->mode, (int)pShmemBoxes->num_boxes);
		goto exit;
	}
  }

  // TODO: Call proper init here somehow?

  double times_total[10]; //TODO

  uint16_t ns[REP_LOG*4]; //TODO
  char str_message[64] = "    "; //.c_str();
  long int pipeline_count=0;
  uint8_t bRunning=0;
  uint8_t nAOSkipFrames=0;
  boost::chrono::high_resolution_clock::time_point time_start = boost::chrono::high_resolution_clock::now();

  uint8_t last_mode_logged = 0xFE; // Not a real mode, so the first mode gets logged

// UI heartbeat: the UI adds 1 to ui_heartbeat every 0.5 s. If it stops changing for this long,
// the UI has crashed, been killed or frozen, so shut down normally (plugins close: the mirror
// is zeroed and released, the camera freed) rather than run on, possibly in closed loop.
// Only enforced once a heartbeat has been seen, so a UI without one still works.
#define UI_HEARTBEAT_TIMEOUT_S 15
  uint64_t heartbeat_last = pShmem1->ui_heartbeat;
  bool heartbeat_seen = false;
  auto heartbeat_time = std::chrono::steady_clock::now();

  while ( pShmem1->mode!=MODE_QUIT  ) {

    {
      uint64_t heartbeat_now = pShmem1->ui_heartbeat;
      auto now = std::chrono::steady_clock::now();
      if (heartbeat_now != heartbeat_last) {
        if (!heartbeat_seen)
          spdlog::info("UI heartbeat OK: the engine will stop if the UI stops for {} s", UI_HEARTBEAT_TIMEOUT_S);
        heartbeat_seen = true;
        heartbeat_last = heartbeat_now;
        heartbeat_time = now;
      } else if (heartbeat_seen && now - heartbeat_time > std::chrono::seconds(UI_HEARTBEAT_TIMEOUT_S)) {
        spdlog::error("No UI heartbeat for {} s: the UI has stopped (crashed, killed or frozen). Shutting down.",
                      UI_HEARTBEAT_TIMEOUT_S);
        break;
      }
    }

    // Log every mode change from the UI (e.g. whether closed loop / AO is ever switched on)
    uint8_t mode_now = pShmem1->mode;
    if (mode_now != last_mode_logged) {
      spdlog::info("Mode 0x{:02x}:{}{}{}{}{}", mode_now,
                   (mode_now & MODE_READY) ? " READY" : "",
                   (mode_now & MODE_SNAP) ? " SNAP" : "",
                   (mode_now & MODE_AO) ? " AO(closed loop)" : "",
                   (mode_now & MODE_FORCE_AO_START) ? " FORCE_AO_START" : "",
                   (mode_now & MODE_FORCE_AO_DURING) ? " FORCE_AO_DURING" : "");
      last_mode_logged = mode_now;
    }

    //spdlog::info("Mode: {}, Frames lefT: {}", pShmem1->mode, pShmem1->frames_left);

    if (pShmem1->mode > MODE_READY ) {

      if (pShmem1->mode & MODE_FORCE_AO_START )  {
        nAOSkipFrames=2; // Fall immediately into next block, dec, then done. So 1 iter. of AO
        pShmem1->mode ^= MODE_FORCE_AO_START;
        pShmem1->mode |= MODE_FORCE_AO_DURING;
        spdlog::info("Force Start");
      }
	  
      if (pShmem1->mode & MODE_FORCE_AO_DURING )  { // During this, centroiding will not write mirrors
        nAOSkipFrames--;
        spdlog::info("Force During");
        if (nAOSkipFrames==0) {
          pShmem1->mode ^= MODE_FORCE_AO_DURING;
          spdlog::info("Force Out");
        }
      }

      if ( ( (pShmem1->mode&MODE_AO) && (pShmem1->mode&MODE_SNAP)) || (pShmem1->mode & MODE_FORCE_AO_DURING) ) {
        str_message[0]='I'; // Re-init on "snap"
        str_message[1]='C'; // Closed loop
        bRunning=0;
      } else if ( pShmem1->mode&MODE_SNAP ) {
        str_message[0]='I'; // Re-init on "snap"
        str_message[1]=' '; // 
        bRunning=0;
      } else if (pShmem1->mode & MODE_AO) {
        str_message[0]=' ';
        str_message[1]='C'; //"closed loop" (==apply AO)
        bRunning=0;			
      } else {
        str_message[0]=' ';
        str_message[1]=' ';

        if (!bRunning) { // If not running before, i.e. (re)-started
          pShmem1->total_frames=0;
          bRunning=1;
          time_start = boost::chrono::high_resolution_clock::now();
        }
      }

      boost::chrono::high_resolution_clock::time_point time_total_before = boost::chrono::high_resolution_clock::now();
      boost::chrono::high_resolution_clock::time_point time_start_frame = boost::chrono::high_resolution_clock::now();

      int modnum=0;
      int logidx_ns=pipeline_count % REP_LOG;

      uint16_t times_local[4]; //TODO
      double dur;
      uint16_t ms_times_100;
      double times_before[4]; //TODO
      for (struct module it: listModules) {
			//spdlog::info("Before {} {} {}", pShmem1->total_frames, modnum, it.name );
			boost::chrono::high_resolution_clock::time_point time_before = boost::chrono::high_resolution_clock::now();

			int result=0;
			
			result=(*it.fp_do_process)((const char*)str_message);

			boost::chrono::high_resolution_clock::time_point time_after = boost::chrono::high_resolution_clock::now();
			boost::chrono::duration<double>micros = time_after - time_before;

			dur = micros.count();
			ms_times_100 = (uint16_t)(dur*CLOCK_MULT);

			ns[logidx_ns*3+modnum] = ms_times_100;
			times_local[modnum] = ms_times_100;

			boost::chrono::duration<double>time_since_start = time_before - time_start;
			times_before[modnum] = time_since_start.count();

			//spdlog::info("After {} {} {}", pShmem1->total_frames, modnum, it.name );

			modnum++;
        }

		int logidx = pShmem1->log_index;
        pShmemLog[logidx].frame_number=pShmem1->current_frame;
        pShmemLog[logidx].total_frame_number=pShmem1->total_frames;
        pShmemLog[logidx].time0=times_before[0];
        pShmemLog[logidx].time1=times_before[1];
        pShmemLog[logidx].time2=times_before[2];
  		if ( pShmem1->recording) {
			pShmem1->log_index = (pShmem1->log_index + 1 ) % SHMEM_LOG_MAX;
		};	

        boost::chrono::high_resolution_clock::time_point time_now = boost::chrono::high_resolution_clock::now();
        //boost::chrono::duration<double> time_span = duration_cast<duration<double>>(time_now - time_total_before);
        boost::chrono::duration<double> time_span = time_now - time_total_before;
        times_total[pipeline_count % 10] = time_span.count();
        pShmem1->fps[0]=(uint16_t)(CLOCK_MULT*time_span.count()); // TODO: take mean

        pShmem1->fps[1]=times_local[0];
        pShmem1->fps[2]=times_local[1];
        //pShmem1->fps[1]=(uint16_t)(ns[logidx*2]);
        //pShmem1->fps[2]=(uint16_t)(ns[logidx*2+1]);

        pShmem1->total_frames++;

        if ( pShmem1->header_version==99 || pShmem1->mode==MODE_QUIT ) {
          break;
        };

        pipeline_count += 1;

        pShmem1->frames_left--;
        //spdlog::info("Frames lefT: {}", pShmem1->frames_left);

      // Ran once, unarm
        if ( (pShmem1->mode & MODE_SNAP) ||
			(pShmem1->mode == MODE_CALIBRATING) || // Run calibration one-by-one (1 iteration per mirror)
			(pShmem1->frames_left<1)
			) {
          pShmem1->mode = MODE_READY;
        } else {

          // Normal mode: continue processing...
			// TODO: Some kind of problems in closed loop... going too fast? 
			//std::this_thread::sleep_for(std::chrono::milliseconds(50));
		}

    } else { // Not running at all. Sleep a bit until summoned.

     // if (pShmem1->mode == MODE_OFF)
     //   pShmem1->total_frames=0; // TODO: not sure if we want this long-term

      bRunning=0;
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

  }

	spdlog::info("Quit");
	for (int pipeline_count=0; pipeline_count<REP_LOG; pipeline_count++)
    {
      //int modnum=0;
      //for (struct module it: listModules) {
        spdlog::info("{} {} {}",ns[pipeline_count*3+0],ns[pipeline_count*3+1],ns[pipeline_count*3+2]);
        //modnum++;
      //}
    }

exit:
  // iterate the array
  for (struct module it: listModules) {
	char str_nothing[64] = ""; //.c_str();
	spdlog::info("Closing {}", it.name);
	int result=(*it.fp_close)(str_nothing);
	#if _WIN64
		FreeLibrary( (HMODULE)it.handle);
	#else
		dlclose(it.handle);
	#endif

		std::string name = it.name;
		spdlog::info("Freed {}", name);
	}

  chkerr();
}

