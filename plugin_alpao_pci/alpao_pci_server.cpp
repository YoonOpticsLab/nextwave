// alpao_pci_server.exe: dmExample.c (Alpao DEV5 / PCI-DASK), fed from NextWave's shared memory.
//
// Must be built 32-bit: Alpao's acedev5.dll / acecs.dll (and PCI-Dask.dll behind them) are 32-bit,
// and a 64-bit process (the NextWave engine) can't load them. plugin_alpao_pci.dll starts this
// program, with the config folder as its current directory (acedev5Init reads <serial> and
// <serial>.acfg from there). Each frame the plugin sets ALPAO_PCI_EVENT_NAME; this program then
// reads mirror_voltages + mirror_voltages_offsets from NextWave's boxes block, clamps, and sends.
//
// Usage: alpao_pci_server <engine pid>
//   Exits (zeroing and releasing the mirror) when the plugin sets quit, or when the engine dies.
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "alpao_pci_shm.h"

// NextWave's layout, packed exactly as nextwave_plugin.cpp includes it
#pragma pack(push,1)
#include "memory_layout.h"
#include "layout_boxes.h"
#pragma pack(pop)

typedef void (__cdecl *ACECSLOGSET)(int enabled, int level, int printDetails);
typedef int  (__cdecl *ACECSERRGETSTATUS)(int *errorId, char errMsg[1024]);
typedef int  (__cdecl *ACEDEV5INIT)(int, int *, char *, ...);
typedef int  (__cdecl *ACEDEV5NBACT)(int, int *, int *);
typedef int  (__cdecl *ACEDEV5SEND)(int, int *, double *);
typedef int  (__cdecl *ACEDEV5DEV)(int, int *);

static ACECSERRGETSTATUS errGet;
static struct alpao_pci_shm *shm;

// Error text goes into the control block, where the plugin logs it.
static void set_error_text(const char *text)
{
  _snprintf(shm->error, sizeof(shm->error) - 1, "%s", text);
  shm->error[sizeof(shm->error) - 1] = 0;
  fprintf(stderr, "%s\n", shm->error);
}

// <what>: Alpao's last error (what acecsErrDisplay would print)
static void set_error(const char *what)
{
  char msg[1024] = "";
  int id = 0;
  if (errGet) errGet(&id, msg);
  char buf[1300];
  _snprintf(buf, sizeof(buf) - 1, "%s%s%s", what, msg[0] ? ": " : "", msg);
  buf[sizeof(buf) - 1] = 0;
  set_error_text(buf);
}

static int fail(const char *what)
{
  set_error(what);
  shm->state = ALPAO_PCI_FAILED;
  return 1;
}

static FARPROC need(HMODULE h, const char *name)
{
  FARPROC p = h ? GetProcAddress(h, name) : NULL;
  if (!p) {
    char buf[128];
    _snprintf(buf, sizeof(buf) - 1, "Missing function %s in Alpao DLL", name);
    buf[sizeof(buf) - 1] = 0;
    set_error_text(buf);
    shm->state = ALPAO_PCI_FAILED;
  }
  return p;
}

int main(int argc, char **argv)
{
  // Control block and frame event (created by the plugin)
  HANDLE hMap = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, ALPAO_PCI_SHM_NAME);
  HANDLE hEvent = OpenEventA(SYNCHRONIZE, FALSE, ALPAO_PCI_EVENT_NAME);
  if (!hMap || !hEvent) {
    fprintf(stderr, "alpao_pci_server: control block not found (NextWave starts this with plugin_alpao_pci)\n");
    return 1;
  }
  shm = (struct alpao_pci_shm *)MapViewOfFile(hMap, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(struct alpao_pci_shm));
  if (!shm || shm->magic != ALPAO_PCI_MAGIC || shm->version != ALPAO_PCI_VERSION) {
    fprintf(stderr, "alpao_pci_server: control block has the wrong version (rebuild NextWave)\n");
    return 1;
  }

  // NextWave's boxes block (created by the engine), read-only
  if (shm->boxes_size != (int32_t)sizeof(struct shmem_boxes_header) ||
      shm->boxes_voltages_at != (int32_t)offsetof(struct shmem_boxes_header, mirror_voltages)) {
    char buf[200];
    _snprintf(buf, sizeof(buf) - 1, "NextWave memory layout differs in 32-bit (size %d vs %d, voltages at %d vs %d)",
              shm->boxes_size, (int)sizeof(struct shmem_boxes_header),
              shm->boxes_voltages_at, (int)offsetof(struct shmem_boxes_header, mirror_voltages));
    buf[sizeof(buf) - 1] = 0;
    set_error_text(buf);
    shm->state = ALPAO_PCI_FAILED;
    return 1;
  }
  HANDLE hBoxes = OpenFileMappingA(FILE_MAP_READ, FALSE, SHMEM_BUFFER_NAME_BOXES);
  const struct shmem_boxes_header *boxes = hBoxes ?
    (const struct shmem_boxes_header *)MapViewOfFile(hBoxes, FILE_MAP_READ, 0, 0, sizeof(struct shmem_boxes_header)) : NULL;
  if (!boxes) {
    char buf[200];
    _snprintf(buf, sizeof(buf) - 1, "Cannot open NextWave shared memory %s (error %lu)", SHMEM_BUFFER_NAME_BOXES, GetLastError());
    buf[sizeof(buf) - 1] = 0;
    set_error_text(buf);
    shm->state = ALPAO_PCI_FAILED;
    return 1;
  }

  HANDLE hParent = NULL;
  if (argc > 1)
    hParent = OpenProcess(SYNCHRONIZE, FALSE, (DWORD)atoi(argv[1]));

  // The Alpao DLLs sit next to this exe. PCI-Dask.dll is not copied: the system's (SysWOW64)
  // copy matches the installed driver, and LoadLibrary finds it there.
  char dir[MAX_PATH];
  GetModuleFileNameA(NULL, dir, MAX_PATH);
  char *slash = strrchr(dir, '\\');
  if (slash) *slash = 0;
  SetDllDirectoryA(dir);

  HMODULE cs = LoadLibraryA("acecs.dll");
  HMODULE d5 = LoadLibraryA("acedev5.dll");
  if (!cs || !d5) {
    char buf[MAX_PATH + 100];
    _snprintf(buf, sizeof(buf) - 1, "Could not load acecs.dll / acedev5.dll from %s (error %lu)", dir, GetLastError());
    buf[sizeof(buf) - 1] = 0;
    set_error_text(buf);
    shm->state = ALPAO_PCI_FAILED;
    return 1;
  }

  ACECSLOGSET  logSet  = (ACECSLOGSET)need(cs, "acecsLogSet");
  errGet               = (ACECSERRGETSTATUS)need(cs, "acecsErrGetStatus");
  ACEDEV5INIT  dmInit  = (ACEDEV5INIT)need(d5, "acedev5Init");
  ACEDEV5NBACT dmNbAct = (ACEDEV5NBACT)need(d5, "acedev5GetNbActuator");
  ACEDEV5SEND  dmSend  = (ACEDEV5SEND)need(d5, "acedev5Send");
  ACEDEV5DEV   dmReset = (ACEDEV5DEV)need(d5, "acedev5SoftwareDACReset");
  ACEDEV5DEV   dmRel   = (ACEDEV5DEV)need(d5, "acedev5Release");
  if (shm->state == ALPAO_PCI_FAILED)
    return 1;

  logSet(0, 0, 0); // Quiet: errors are read with acecsErrGetStatus

  // 1. Open the mirror (as dmExample.c)
  char serial[64];
  memcpy(serial, shm->serial, sizeof(serial));
  serial[sizeof(serial) - 1] = 0;
  int dmId = 0;
  if (dmInit(1, &dmId, serial) == -1) {
    char buf[128];
    _snprintf(buf, sizeof(buf) - 1, "acedev5Init(%s) failed", serial);
    buf[sizeof(buf) - 1] = 0;
    return fail(buf);
  }
  int nAct = 0;
  if (dmNbAct(1, &dmId, &nAct) == -1 || nAct <= 0 || nAct > MAX_MIRROR_VOLTAGES) {
    int r = fail("acedev5GetNbActuator failed (or too many actuators)");
    dmRel(1, &dmId);
    return r;
  }

  static double cmd[MAX_MIRROR_VOLTAGES];
  dmSend(1, &dmId, cmd); // Start flat (all zero)
  shm->n_act = nAct;
  shm->state = ALPAO_PCI_READY;

  // 2. Each frame: read NextWave's voltages + offsets, clamp, send
  HANDLE waits[2] = { hEvent, hParent };
  DWORD nWaits = hParent ? 2 : 1;
  while (!shm->quit) {
    DWORD w = WaitForMultipleObjects(nWaits, waits, FALSE, 200);
    if (w == WAIT_OBJECT_0 + 1)
      break; // Engine is gone
    if (w != WAIT_OBJECT_0 || shm->quit)
      continue; // Timeout: just check quit

    int32_t frame = shm->frame;
    double clamp = shm->clamp;
    for (int i = 0; i < nAct; i++) {
      double val = boxes->mirror_voltages[i] + boxes->mirror_voltages_offsets[i];
      if (!isfinite(val)) val = 0;
      if (val > clamp) val = clamp;
      if (val < -clamp) val = -clamp;
      cmd[i] = val;
    }
    if (dmSend(1, &dmId, cmd) == -1) {
      if (shm->send_failures == 0)
        set_error("acedev5Send failed");
      shm->send_failures++;
    }
    shm->sent_frame = frame;
  }

  // 3. Zero, reset and release (as dmExample.c)
  memset(cmd, 0, sizeof(cmd));
  dmSend(1, &dmId, cmd);
  dmReset(1, &dmId);
  if (dmRel(1, &dmId) == -1)
    set_error("acedev5Release failed");
  shm->state = ALPAO_PCI_EXITED;

  FreeLibrary(d5);
  FreeLibrary(cs);
  UnmapViewOfFile(boxes);
  CloseHandle(hBoxes);
  UnmapViewOfFile(shm);
  CloseHandle(hMap);
  return 0;
}
