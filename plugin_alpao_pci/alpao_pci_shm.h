// Control block between plugin_alpao_pci.dll (64-bit, inside the engine) and
// alpao_pci_server.exe (32-bit, because Alpao's acedev5.dll / acecs.dll / PCI-Dask.dll are 32-bit).
//
// The actuator values are NOT in here: the server reads mirror_voltages + mirror_voltages_offsets
// straight from NextWave's own shared memory (SHMEM_BUFFER_NAME_BOXES, layout_boxes.h).
// This block only carries the mirror serial, the "new frame" counter and the server's status.
// Both sides include this file, so it uses fixed-size fields only.
#pragma once
#include <stdint.h>
#include <stddef.h>

#define ALPAO_PCI_SHM_NAME   "Local\\NextWave_AlpaoPCI"
#define ALPAO_PCI_EVENT_NAME "Local\\NextWave_AlpaoPCI_frame" // Auto-reset: set by the plugin each frame
#define ALPAO_PCI_MAGIC      0x41504349 // "APCI"
#define ALPAO_PCI_VERSION    2

// Server states
#define ALPAO_PCI_STARTING   0
#define ALPAO_PCI_READY      1  // Mirror open: n_act is valid, frames are being sent
#define ALPAO_PCI_FAILED    -1  // Couldn't open: see error[]
#define ALPAO_PCI_EXITED     2  // Mirror zeroed and released

#pragma pack(push, 8)
struct alpao_pci_shm {
  int32_t magic;            // plugin
  int32_t version;          // plugin
  volatile int32_t state;   // server: ALPAO_PCI_*
  volatile int32_t n_act;   // server: number of actuators once READY
  volatile int32_t quit;    // plugin: 1 = zero the mirror, release it and exit
  volatile int32_t send_failures; // server: total acedev5Send failures
  volatile int32_t frame;   // plugin: +1 each process() call (then sets the event)
  volatile int32_t sent_frame; // server: last frame sent to the mirror
  // Layout of NextWave's boxes block as the plugin (64-bit) sees it; the server refuses to
  // run if its own 32-bit build disagrees, rather than send garbage to the mirror.
  int32_t boxes_size;       // plugin: sizeof(shmem_boxes_header)
  int32_t boxes_voltages_at;// plugin: offsetof(shmem_boxes_header, mirror_voltages)
  double clamp;             // plugin: commands are clamped to [-clamp, clamp]
  char serial[64];          // plugin: mirror serial, e.g. BAL112 (files <serial> and <serial>.acfg in the server's cwd)
  char error[256];          // server: last error message
};
#pragma pack(pop)

static_assert(sizeof(struct alpao_pci_shm) == 368, "alpao_pci_shm must match in 32/64-bit");
