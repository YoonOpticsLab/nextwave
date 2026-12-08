#include <stdio.h>

#include <fstream>
#include <iostream>

#pragma warning( disable : 4996)

//using namespace std;
#include "nextwave_plugin.hpp"
#include "nextwave_plugin.cpp"

// UI Socket communication
#include <cstring>
#define ALPAO_SOCKET 50010
#include "socket.cpp"

#define VERBOSE 0

#undef _MSC_VER //: asdkDMTypes inside AlpaoSDK tries to redefine uint8_t, which fails
#include "asdkDM.h"

acs::DM* dm;
int num_act;
acs::Scalar *data;

int mode=-1;
int loop=0;

#define REAL_AO 1

#define CLAMP_VAL 0.9

#include <chrono>
#include <sys/stat.h>

// The Alpao SDK reports errors through return codes and GetLastError(), not exceptions.
static std::string alpao_last_error(void)
{
  char buf[512] = "";
  acs::UInt code = acs::DM::GetLastError(buf, sizeof(buf));
  return std::string(buf) + " (code " + std::to_string(code) + ")";
}

// Send failures: log the first one with its message, then a count every few seconds (not every frame).
static int send_failures = 0;
static int send_failures_total = 0;

// The mirror is opened when the UI sends its serial ("M BAX581", read from the XML's
// MirrorDriver), not in init(): only the UI reads the XML, and it isn't up yet when plugins load.
static std::string dm_serial; // Serial of the open mirror; empty until opened

// Open the mirror <serial> from the config folder. The SDK opens <serial>.acfg and <serial>
// (binary) from the CURRENT directory and won't take a path, so switch to the config folder the
// engine was started with (NEXTWAVE_CONFIG_DIR_ENV) just while opening, then switch back.
static bool open_dm(const std::string& serial)
{
#if REAL_AO
  char config_dir[1024] = ".";
  GetEnvironmentVariableA(NEXTWAVE_CONFIG_DIR_ENV, config_dir, sizeof(config_dir));
  std::string acfg = std::string(config_dir) + "/" + serial + ".acfg";
  struct stat st;
  if (stat(acfg.c_str(), &st) != 0) {
	spdlog::error("ALPAO: the XML names mirror {}, but {} doesn't exist. Check MirrorDriver in the XML.", serial, acfg);
	return false;
  }
  char old_dir[1024] = "";
  GetCurrentDirectoryA(sizeof(old_dir), old_dir);
  if (!SetCurrentDirectoryA(config_dir))
	spdlog::error("ALPAO: cannot change to config folder {}", config_dir);
  acs::DM* newdm = new acs::DM( serial.c_str() );
  bool ok = (newdm!=NULL && acs::DM::Check());
  std::string err = ok ? "" : alpao_last_error();
  SetCurrentDirectoryA(old_dir);

  if (!ok) {
	spdlog::error("ALPAO DM {} (in {}) failed to open: {}", serial, config_dir, err);
	delete newdm;
	return false;
  }
  dm = newdm;
  num_act = (int)dm->Get( "NbOfActuator" );
  spdlog::info("ALPAO DM {} (in {}) opened, {} actuators", serial, config_dir, num_act);
#else
  num_act=97;
#endif

  if (num_act<=0 || num_act>MAX_MIRROR_VOLTAGES) {
	spdlog::error("DM reports {} actuators.", num_act);
	num_act=0;
	return false;
  }

  data = new acs::Scalar[num_act];
  for( int i=0; i<num_act; i++) {
	  data[i] = (acs::Scalar)0;
  }
#if REAL_AO
  dm->Send(data);
#endif

  // Also clear out the values in shared memory structure
  for (auto i=0; i<num_act; i++) {
	  gpShmemBoxes->mirror_voltages[i]=0;
	  gpShmemBoxes->mirror_voltages_offsets[i]=0;
	  gpShmemBoxes->mirror_relax[i]=0;
  }
  dm_serial = serial;
  return true;
}

// "M <serial>" from the UI (each time it loads an XML).
static void handle_mirror_message(const char* msg)
{
  std::string serial(msg+1);
  serial.erase(0, serial.find_first_not_of(" \t"));
  serial.erase(serial.find_last_not_of(" \t\r\n")+1);
  if (serial.empty()) {
	spdlog::error("ALPAO: got an empty mirror serial from the UI (MirrorDriver in the XML?)");
	return;
  }
  if (dm_serial.empty()) {
	static std::string failed_serial;
	if (serial == failed_serial) return; // Already reported
	if (!open_dm(serial)) failed_serial = serial;
  } else if (serial != dm_serial) {
	spdlog::warn("ALPAO: the XML names mirror {}, but {} is open. Restart NextWave to switch mirrors.", serial, dm_serial);
  }
}

//PLUGIN_API(alpao,init,char *params)
DECL init(void)
{
  plugin_access_shmem();
  dm = NULL;
  num_act = 0;
  spdlog::info("ALPAO: waiting for the mirror serial from the UI (MirrorDriver in the XML)");
  return 0;
}

DECL process(char *commands)
//PLUGIN_API(alpao,process,char *params)
{
  char *msg=socket_check(ALPAO_SOCKET);
  if (msg!=NULL && msg[0]=='M')
	handle_mirror_message(msg);

  if (num_act==0)
	return 0; // Mirror not open yet (or failed to open): nothing to send
  //if (commands[0]=='I')
  if (commands[1]=='C')
	  loop=1;
  else
	  loop=0;
  
  //return 0;

  // TODO: is dynamically changing the size allowed?
	uint16_t nCurrRing = gpShmemHeader->current_frame;
	uint16_t height = gpShmemHeader->dimensions[0];
	uint16_t width = gpShmemHeader->dimensions[1];

   //wait_for_lock(&pShmemBoxes->lock);

  float mymin=10, mymax=-10, mymean=0;
  struct shmem_boxes_header* pShmemBoxes = (struct shmem_boxes_header*) shmem_region3.get_address();

  double val;
  for( int i=0; i<num_act; i++) {
	  val= pShmemBoxes->mirror_voltages[i] + pShmemBoxes->mirror_voltages_offsets[i];
	  
	  if (val<mymin) mymin=val;
	  if (val>mymax) mymax=val;
	  mymean += val;

	  // CLAMP
	  if (val > CLAMP_VAL)
		val=CLAMP_VAL;
	  if (val < -CLAMP_VAL)
		val=-CLAMP_VAL;
	  if (!std::isfinite(val) ) {
		val=0; // ? TODO . Shouldn't happen. Interpolate elsewhere. Error MSg.
	  }

	  data[i] = (acs::Scalar)val;	  
  };
  
  mymean /= num_act;
  
  //spdlog::info("DM Loop:{} #{}:{}x{} {}{} min:{:0.4f} max:{:0.4f}, mean:{:0.4f} 0:{:0.4f} 1:{:0.4f} {}", loop, nCurrRing, height, width,
	//	commands[0], commands[1], mymin, mymax, mymean, data[0], data[1], val );
  
  if (loop||1) { // Always do this for now
#if REAL_AO	 
	// Copied from documentation in ALPAO SDK3 Programmer's Guide  (pg 13/18)
	// Not sure why/if Stop() is needed.. (drc 06/2024)
	try
	{
	 if (dm->Send( data ) != acs::SUCCESS) {
	   if (send_failures_total == 0)
	     spdlog::error("ALPAO DM Send failed: {}", alpao_last_error());
	   send_failures++;
	   send_failures_total++;
	 }
	 dm->Stop();
	}
	catch (std::exception e)
	{
		spdlog::error("ALPAO DM error: {}",e.what() );
	}
#endif
  };

  // Summary every 2 s: is the loop closed, and what is actually being sent to the mirror?
  {
    static auto last_summary = std::chrono::steady_clock::now() - std::chrono::seconds(10);
    auto now = std::chrono::steady_clock::now();
    if (now - last_summary > std::chrono::seconds(2)) {
      last_summary = now;
      double max_offset = 0;
      for (int i=0; i<num_act; i++) {
        double o = std::fabs(pShmemBoxes->mirror_voltages_offsets[i]);
        if (std::isfinite(o) && o > max_offset) max_offset = o;
      }
      spdlog::info("DM {} | sent min={:.4f} max={:.4f} mean={:.4f} | max |offset|={:.4f} | send failures: {} (total {})",
                   loop ? "closed loop" : "open loop", mymin, mymax, mymean, max_offset,
                   send_failures, send_failures_total);
      send_failures = 0;
    }
  }
  
  //unlock(&pShmemBoxes->lock);
  return 0;
};

DECL plugin_close(char *params)
//PLUGIN_API(alpao,plugin_close,char *params)
{
  spdlog::info("close");
  
  //TODO: Zero mirror (?)
  delete [] data;
#if REAL_AO
  delete dm; // NULL if never opened
#endif  
  return 0;
};

PLUGIN_API(alpao,set_params,char *settings)
{
  spdlog::info("set_params {}", settings);
  return 0;
};

PLUGIN_API(alpao,get_info,char *which)
{
  spdlog::info("get_info");
  return 0;
};



