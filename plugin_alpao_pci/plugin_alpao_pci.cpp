// plugin_alpao_pci: Alpao mirror on the older DEV5 PCI card (PCI-DASK), e.g. BAL112.
//
// Same job as plugin_alpao (send mirror_voltages + offsets each frame, mirror serial from the UI),
// but Alpao's DEV5 DLLs are 32-bit and can't be loaded into the 64-bit engine. So this plugin
// starts alpao_pci_server.exe (32-bit, next to this DLL), which opens NextWave's shared memory
// itself. Each frame the plugin only signals it; the server reads mirror_voltages + offsets,
// clamps and calls acedev5Send. alpao_pci_shm.h is the small control block between the two.
#include <stdio.h>

#include <fstream>
#include <iostream>

#pragma warning( disable : 4996)

#include "nextwave_plugin.hpp"
#include "nextwave_plugin.cpp"

// UI Socket communication: same port and messages as plugin_alpao ("M <serial>")
#include <cstring>
#define ALPAO_SOCKET 50010
#include "socket.cpp"

#include "alpao_pci_shm.h"

#include <chrono>
#include <sys/stat.h>

#define CLAMP_VAL 0.9
#define SERVER_EXE "alpao_pci_server.exe"

static HANDLE hMap = NULL;
static HANDLE hEvent = NULL;
static HANDLE hServer = NULL;   // Server process
static struct alpao_pci_shm* shm = NULL;

static int num_act = 0;         // 0 until the server reports the mirror is open
static int loop = 0;
static std::string dm_serial;   // Serial handed to the server; empty until then
static int reported_failures = 0;

// Folder holding this DLL (and alpao_pci_server.exe + the Alpao DLLs)
static std::string plugin_dir(void)
{
  HMODULE self = NULL;
  GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                     (LPCSTR)&plugin_dir, &self);
  char path[MAX_PATH] = "";
  GetModuleFileNameA(self, path, MAX_PATH);
  std::string s(path);
  size_t slash = s.find_last_of("\\/");
  return slash == std::string::npos ? "." : s.substr(0, slash);
}

static bool create_shm(void)
{
  hMap = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0,
                            (DWORD)sizeof(struct alpao_pci_shm), ALPAO_PCI_SHM_NAME);
  if (!hMap) {
    spdlog::error("ALPAO PCI: cannot create shared memory (error {})", GetLastError());
    return false;
  }
  shm = (struct alpao_pci_shm*)MapViewOfFile(hMap, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(struct alpao_pci_shm));
  hEvent = CreateEventA(NULL, FALSE, FALSE, ALPAO_PCI_EVENT_NAME);
  if (!shm || !hEvent) {
    spdlog::error("ALPAO PCI: cannot map shared memory / create event (error {})", GetLastError());
    return false;
  }
  memset((void*)shm, 0, sizeof(*shm));
  shm->magic = ALPAO_PCI_MAGIC;
  shm->version = ALPAO_PCI_VERSION;
  shm->state = ALPAO_PCI_STARTING;
  shm->clamp = CLAMP_VAL;
  shm->boxes_size = (int32_t)sizeof(struct shmem_boxes_header);
  shm->boxes_voltages_at = (int32_t)offsetof(struct shmem_boxes_header, mirror_voltages);
  return true;
}

// Start the 32-bit server for mirror <serial>, in the config folder (where <serial> and
// <serial>.acfg are). Doesn't wait: process() picks up the result once the server is READY.
static bool start_server(const std::string& serial)
{
  char config_dir[1024] = ".";
  GetEnvironmentVariableA(NEXTWAVE_CONFIG_DIR_ENV, config_dir, sizeof(config_dir));
  std::string acfg = std::string(config_dir) + "/" + serial + ".acfg";
  struct stat st;
  if (stat(acfg.c_str(), &st) != 0) {
    spdlog::error("ALPAO PCI: the XML names mirror {}, but {} doesn't exist. Check MirrorDriver in the XML.", serial, acfg);
    return false;
  }
  if (serial.size() >= sizeof(shm->serial)) {
    spdlog::error("ALPAO PCI: mirror serial '{}' is too long", serial);
    return false;
  }

  std::string exe = plugin_dir() + "\\" + SERVER_EXE;
  if (stat(exe.c_str(), &st) != 0) {
    spdlog::error("ALPAO PCI: {} not found (it is built with plugin_alpao_pci)", exe);
    return false;
  }

  shm->state = ALPAO_PCI_STARTING;
  shm->error[0] = 0;
  shm->quit = 0;
  strcpy(shm->serial, serial.c_str());

  std::string cmdline = "\"" + exe + "\" " + std::to_string(GetCurrentProcessId());
  STARTUPINFOA si = { sizeof(si) };
  PROCESS_INFORMATION pi = {};
  if (!CreateProcessA(exe.c_str(), &cmdline[0], NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL,
                      config_dir, &si, &pi)) {
    spdlog::error("ALPAO PCI: cannot start {} (error {})", exe, GetLastError());
    return false;
  }
  CloseHandle(pi.hThread);
  hServer = pi.hProcess;
  dm_serial = serial;
  spdlog::info("ALPAO PCI: started {} for mirror {} (in {})", SERVER_EXE, serial, config_dir);
  return true;
}

// Has the server opened the mirror (or failed) since we started it?
static void check_server(void)
{
  if (!hServer || num_act > 0)
    return;
  if (shm->state == ALPAO_PCI_READY) {
    num_act = shm->n_act;
    if (num_act <= 0 || num_act > MAX_MIRROR_VOLTAGES) {
      spdlog::error("ALPAO PCI: DM reports {} actuators.", num_act);
      num_act = 0;
      return;
    }
    spdlog::info("ALPAO PCI DM {} opened, {} actuators", dm_serial, num_act);
    // Clear out the values in the shared memory structure, as plugin_alpao does
    for (int i = 0; i < num_act; i++) {
      gpShmemBoxes->mirror_voltages[i] = 0;
      gpShmemBoxes->mirror_voltages_offsets[i] = 0;
      gpShmemBoxes->mirror_relax[i] = 0;
    }
    return;
  }
  DWORD code = STILL_ACTIVE;
  GetExitCodeProcess(hServer, &code);
  if (shm->state == ALPAO_PCI_FAILED || code != STILL_ACTIVE) {
    spdlog::error("ALPAO PCI DM {} failed to open: {} (server exit code {})", dm_serial,
                  shm->error[0] ? shm->error : "no message", code == STILL_ACTIVE ? 0 : (int)code);
    CloseHandle(hServer);
    hServer = NULL;
  }
}

// "M <serial>" from the UI (each time it loads an XML).
static void handle_mirror_message(const char* msg)
{
  std::string serial(msg+1);
  serial.erase(0, serial.find_first_not_of(" \t"));
  serial.erase(serial.find_last_not_of(" \t\r\n")+1);
  if (serial.empty()) {
    spdlog::error("ALPAO PCI: got an empty mirror serial from the UI (MirrorDriver in the XML?)");
    return;
  }
  if (dm_serial.empty()) {
    static std::string failed_serial;
    if (serial == failed_serial) return; // Already reported
    if (!start_server(serial)) failed_serial = serial;
  } else if (serial != dm_serial) {
    spdlog::warn("ALPAO PCI: the XML names mirror {}, but {} is open. Restart NextWave to switch mirrors.", serial, dm_serial);
  }
}

DECL init(void)
{
  plugin_access_shmem();
  num_act = 0;
  if (!create_shm())
    return -1;
  spdlog::info("ALPAO PCI: waiting for the mirror serial from the UI (MirrorDriver in the XML)");
  return 0;
}

DECL process(char *commands)
{
  char *msg=socket_check(ALPAO_SOCKET);
  if (msg!=NULL && msg[0]=='M')
    handle_mirror_message(msg);

  check_server();
  if (num_act==0)
    return 0; // Mirror not open yet (or failed to open): nothing to send

  loop = (commands[1]=='C');

  // New frame: the server reads mirror_voltages + offsets from NextWave's shared memory and sends.
  InterlockedIncrement((volatile LONG*)&shm->frame);
  SetEvent(hEvent);

  if (shm->send_failures > 0 && reported_failures == 0)
    spdlog::error("ALPAO PCI: {}", shm->error);

  // Summary every 2 s, as plugin_alpao
  static auto last_summary = std::chrono::steady_clock::now() - std::chrono::seconds(10);
  auto now = std::chrono::steady_clock::now();
  if (now - last_summary > std::chrono::seconds(2)) {
    last_summary = now;
    // What the server is sending (same sum and clamp), for the log only
    double mymin=10, mymax=-10, mymean=0, max_offset=0;
    for (int i=0; i<num_act; i++) {
      double val = gpShmemBoxes->mirror_voltages[i] + gpShmemBoxes->mirror_voltages_offsets[i];
      if (!std::isfinite(val)) val = 0;
      if (val > CLAMP_VAL) val = CLAMP_VAL;
      if (val < -CLAMP_VAL) val = -CLAMP_VAL;
      if (val<mymin) mymin=val;
      if (val>mymax) mymax=val;
      mymean += val;
      double o = std::fabs(gpShmemBoxes->mirror_voltages_offsets[i]);
      if (std::isfinite(o) && o > max_offset) max_offset = o;
    }
    mymean /= num_act;
    DWORD code = STILL_ACTIVE;
    GetExitCodeProcess(hServer, &code);
    spdlog::info("DM {} | sent min={:.4f} max={:.4f} mean={:.4f} | max |offset|={:.4f} | frames behind: {} | send failures: {} (total {}){}",
                 loop ? "closed loop" : "open loop", mymin, mymax, mymean, max_offset,
                 shm->frame - shm->sent_frame, shm->send_failures - reported_failures, shm->send_failures,
                 code == STILL_ACTIVE ? "" : " | SERVER NOT RUNNING");
    reported_failures = shm->send_failures;
  }
  return 0;
}

DECL plugin_close(char *params)
{
  spdlog::info("close");
  if (hServer) {
    // Server zeroes, resets and releases the mirror, then exits.
    shm->quit = 1;
    SetEvent(hEvent);
    if (WaitForSingleObject(hServer, 5000) != WAIT_OBJECT_0) {
      spdlog::warn("ALPAO PCI: server didn't exit, terminating it");
      TerminateProcess(hServer, 1);
    } else if (shm->state != ALPAO_PCI_EXITED && shm->error[0]) {
      spdlog::warn("ALPAO PCI: {}", shm->error);
    }
    CloseHandle(hServer);
    hServer = NULL;
  }
  if (shm) UnmapViewOfFile((void*)shm);
  if (hMap) CloseHandle(hMap);
  if (hEvent) CloseHandle(hEvent);
  shm = NULL; hMap = NULL; hEvent = NULL;
  return 0;
}

PLUGIN_API(alpao_pci,set_params,char *settings)
{
  spdlog::info("set_params {}", settings);
  return 0;
}

PLUGIN_API(alpao_pci,get_info,char *which)
{
  spdlog::info("get_info");
  return 0;
}
