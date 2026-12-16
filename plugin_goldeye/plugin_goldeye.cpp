// NextWave camera plugin for Allied Vision Goldeye (SWIR/InGaAs) cameras, using the Vimba X C API (VmbC).
//
// Same behaviour as plugin_flir:
//  - init(): open the camera, continuous acquisition with software trigger, manual exposure/gain.
//  - process(): fire one software trigger, wait for that frame, convert to 8-bit mono and copy it into the
//    next slot of NextWave's image ring (NW_SRC0_BUFFER), update NW_SRC0_HDR (dimensions, current_frame,
//    timestamp). The engine itself counts total_frames. Then handle UI messages on the camera socket:
//    "E=<exposure us>" and "G=<gain>".
//  - plugin_close(): stop acquisition, trigger mode off, close the camera, shut Vimba down.
//
// Optional settings, from this plugin's entry in config.json (all may be left out: "plugin_goldeye": {}):
//   "camera_id":    Vimba camera ID or serial number. Default: the first camera whose model name contains
//                   "Goldeye". (Vimba X also lists cameras of other makes through their GenTL producers,
//                   e.g. the FLIR, so without camera_id only a Goldeye is ever opened.)
//   "trigger":      "software" (default: one frame per pipeline iteration, like plugin_flir),
//                   "hardware" (TriggerSource from "trigger_source", default "Line0"),
//                   or "off" (free running: process() takes the newest frame).
//   "exposure_us":  initial exposure time in us (default 10000; the UI sends its own value when it connects).
//   "gain":         initial gain (only if the camera has a float "Gain" feature).
//   "pixel_format": e.g. "Mono8", "Mono12", "Mono14". Default: Mono8 if the camera offers it,
//                   otherwise the deepest of Mono16/14/12/10.
//   "shift":        right shift applied to >8-bit pixels to make 8-bit (default: bits-8, i.e. the top 8 bits).
//   "binning":      binning factor (BinningHorizontal/Vertical), if the camera supports it.
//   "width", "height": ROI size in pixels (after binning). Default: the camera's current size.
//   "offset_x", "offset_y": ROI offset. Default: centred on the sensor.
//   "timeout_ms":   extra time to wait for a frame beyond the exposure time (default 200).

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <algorithm>

#include <Windows.h>

#include <VmbC/VmbC.h>

// For NextWave Plugin
#include "nextwave_plugin.cpp"
#include "nextwave_plugin.hpp" // Just DECL

#include "spdlog/spdlog.h"

// UI Socket communication
#define CAMERA_SOCKET 50007
#include "socket.cpp"

#define NUM_VMB_FRAMES 4 // Buffers queued with Vimba

// ---- Globals ----
static VmbHandle_t gCam = nullptr;
static bool gVmbStarted = false;
static bool gCapturing = false;
static bool gAcquiring = false;
static VmbFrame_t gFrames[NUM_VMB_FRAMES];
static std::vector<std::vector<uint8_t>> gFrameBuffers;

enum TriggerKind { TRIG_SOFTWARE, TRIG_HARDWARE, TRIG_OFF };
static TriggerKind gTrigger = TRIG_SOFTWARE;
static std::string gTriggerSource = "Line0";
static int gShiftOverride = -1;
static double gExposureUs = 10000;
static int gTimeoutExtraMs = 200;

// Latest frame, converted to 8 bits by the frame callback
static std::mutex gMutex;
static std::condition_variable gCond;
static std::vector<uint8_t> gLatest;
static uint32_t gLatestW = 0, gLatestH = 0;
static uint64_t gLatestTimestamp = 0;
static uint64_t gLatestSeq = 0;    // Incremented for every complete frame
static uint64_t gConsumedSeq = 0;  // Last frame handed to NextWave
static uint64_t gIncomplete = 0;

static uint16_t nCurrRing = 0; // persist across calls

static const char* vmb_err(VmbError_t e)
{
  switch (e) {
  case VmbErrorSuccess: return "Success";
  case VmbErrorInternalFault: return "InternalFault";
  case VmbErrorApiNotStarted: return "ApiNotStarted";
  case VmbErrorNotFound: return "NotFound";
  case VmbErrorBadHandle: return "BadHandle";
  case VmbErrorDeviceNotOpen: return "DeviceNotOpen";
  case VmbErrorInvalidAccess: return "InvalidAccess";
  case VmbErrorBadParameter: return "BadParameter";
  case VmbErrorWrongType: return "WrongType";
  case VmbErrorInvalidValue: return "InvalidValue";
  case VmbErrorTimeout: return "Timeout";
  case VmbErrorOther: return "Other";
  case VmbErrorResources: return "Resources";
  case VmbErrorInvalidCall: return "InvalidCall";
  case VmbErrorNoTL: return "NoTL (no GenTL producer found)";
  case VmbErrorNotImplemented: return "NotImplemented";
  case VmbErrorNotSupported: return "NotSupported";
  case VmbErrorIncomplete: return "Incomplete";
  case VmbErrorIO: return "IO";
  case VmbErrorAlready: return "Already";
  default: return "error";
  }
}

#define VMB_CHECK(call, what) do { VmbError_t _e = (call); if (_e != VmbErrorSuccess) { \
    spdlog::error("Goldeye: {} failed: {} ({})", what, vmb_err(_e), (int)_e); return -1; } } while(0)

static bool enum_available(const char* feature, const char* value)
{
  VmbBool_t avail = VmbBoolFalse;
  if (VmbFeatureEnumIsAvailable(gCam, feature, value, &avail) != VmbErrorSuccess)
    return false;
  return avail == VmbBoolTrue;
}

// Set an enum feature, logging (but not failing) if it can't be set.
static bool set_enum(const char* feature, const char* value, bool warn = true)
{
  VmbError_t e = VmbFeatureEnumSet(gCam, feature, value);
  if (e != VmbErrorSuccess && warn)
    spdlog::warn("Goldeye: can't set {}={}: {}", feature, value, vmb_err(e));
  return e == VmbErrorSuccess;
}

// Set a float feature clamped to its range. Returns the value used, or a negative error.
static int set_float_clamped(const char* feature, double value)
{
  double vmin = 0, vmax = 0;
  VmbError_t e = VmbFeatureFloatRangeQuery(gCam, feature, &vmin, &vmax);
  if (e != VmbErrorSuccess) {
    spdlog::error("Goldeye: {} not available: {}", feature, vmb_err(e));
    return -1;
  }
  double clamped = (std::min)((std::max)(value, vmin), vmax);
  if (clamped != value)
    spdlog::warn("Goldeye: {}={} out of range, using {}", feature, value, clamped);
  e = VmbFeatureFloatSet(gCam, feature, clamped);
  if (e != VmbErrorSuccess) {
    spdlog::error("Goldeye: setting {}={} failed: {} (auto mode on?)", feature, clamped, vmb_err(e));
    return -1;
  }
  return 0;
}

// Set an integer feature, clamped to its range and rounded down to its increment.
static int set_int_clamped(const char* feature, VmbInt64_t value)
{
  VmbInt64_t vmin = 0, vmax = 0, inc = 1;
  if (VmbFeatureIntRangeQuery(gCam, feature, &vmin, &vmax) != VmbErrorSuccess) {
    spdlog::warn("Goldeye: {} not available", feature);
    return -1;
  }
  if (VmbFeatureIntIncrementQuery(gCam, feature, &inc) != VmbErrorSuccess || inc < 1)
    inc = 1;
  VmbInt64_t v = (std::min)((std::max)(value, vmin), vmax);
  v = vmin + ((v - vmin) / inc) * inc;
  if (v != value)
    spdlog::warn("Goldeye: {}={} not allowed, using {}", feature, (long long)value, (long long)v);
  VmbError_t e = VmbFeatureIntSet(gCam, feature, v);
  if (e != VmbErrorSuccess) {
    spdlog::warn("Goldeye: setting {}={} failed: {}", feature, (long long)v, vmb_err(e));
    return -1;
  }
  return 0;
}

static VmbInt64_t get_int(const char* feature, VmbInt64_t dflt = 0)
{
  VmbInt64_t v = dflt;
  if (VmbFeatureIntGet(gCam, feature, &v) != VmbErrorSuccess)
    return dflt;
  return v;
}

static int pixel_bits(VmbPixelFormat_t fmt)
{
  switch (fmt) {
  case VmbPixelFormatMono8: return 8;
  case VmbPixelFormatMono10: return 10;
  case VmbPixelFormatMono12: return 12;
  case VmbPixelFormatMono14: return 14;
  case VmbPixelFormatMono16: return 16;
  default: return 0; // Packed or colour formats: not supported
  }
}

// Called by Vimba on its own thread for every received frame.
static void VMB_CALL frame_callback(const VmbHandle_t cameraHandle, const VmbHandle_t streamHandle, VmbFrame_t* frame)
{
  (void)streamHandle;
  if (frame->receiveStatus == VmbFrameStatusComplete && frame->imageData != nullptr) {
    const uint32_t w = frame->width, h = frame->height;
    const int bits = pixel_bits(frame->pixelFormat);
    if (bits > 0 && (size_t)w * h <= MAX_IMAGE_SIZE) {
      std::lock_guard<std::mutex> lock(gMutex);
      gLatest.resize((size_t)w * h);
      if (bits == 8) {
        memcpy(gLatest.data(), frame->imageData, (size_t)w * h);
      } else {
        const uint16_t* src = (const uint16_t*)frame->imageData;
        const int shift = gShiftOverride >= 0 ? gShiftOverride : bits - 8;
        uint8_t* dst = gLatest.data();
        for (size_t i = 0, n = (size_t)w * h; i < n; i++) {
          uint32_t v = (uint32_t)src[i] >> shift;
          dst[i] = (uint8_t)(v > 255 ? 255 : v);
        }
      }
      gLatestW = w;
      gLatestH = h;
      gLatestTimestamp = frame->timestamp;
      gLatestSeq++;
    } else {
      static bool warned = false;
      if (!warned) {
        spdlog::error("Goldeye: unsupported frame (pixel format 0x{:x}, {}x{})", (unsigned)frame->pixelFormat, w, h);
        warned = true;
      }
    }
  } else {
    gIncomplete++;
  }
  gCond.notify_all();

  if (gCapturing)
    VmbCaptureFrameQueue(cameraHandle, frame, frame_callback); // Hand the buffer back to Vimba
}

static int configure_trigger(void)
{
  set_enum("TriggerMode", "Off", false); // Must be off to change the source
  if (gTrigger == TRIG_OFF) {
    spdlog::info("Goldeye: trigger off (free running)");
    return 0;
  }
  set_enum("TriggerSelector", "FrameStart");
  const char* source = (gTrigger == TRIG_SOFTWARE) ? "Software" : gTriggerSource.c_str();
  if (!set_enum("TriggerSource", source)) {
    spdlog::error("Goldeye: can't set trigger source {}", source);
    return -1;
  }
  if (!set_enum("TriggerMode", "On")) {
    spdlog::error("Goldeye: can't turn trigger mode on");
    return -1;
  }
  spdlog::info("Goldeye: trigger source {}", source);
  return 0;
}

static int configure_pixel_format(const std::string& requested)
{
  if (!requested.empty()) {
    if (!set_enum("PixelFormat", requested.c_str()))
      return -1;
  } else if (enum_available("PixelFormat", "Mono8")) {
    set_enum("PixelFormat", "Mono8");
  } else {
    const char* deep[] = { "Mono16", "Mono14", "Mono12", "Mono10" };
    bool ok = false;
    for (const char* f : deep) {
      if (enum_available("PixelFormat", f) && set_enum("PixelFormat", f, false)) {
        ok = true;
        break;
      }
    }
    if (!ok) {
      spdlog::error("Goldeye: no supported (unpacked mono) pixel format");
      return -1;
    }
  }
  const char* fmt = "";
  VmbFeatureEnumGet(gCam, "PixelFormat", &fmt);
  spdlog::info("Goldeye: pixel format {}", fmt ? fmt : "?");
  return 0;
}

static void configure_roi(const json& cfg)
{
  if (cfg.contains("binning")) {
    VmbInt64_t b = cfg["binning"].get<VmbInt64_t>();
    set_int_clamped("BinningHorizontal", b);
    set_int_clamped("BinningVertical", b);
  }

  if (cfg.contains("width") || cfg.contains("height") || cfg.contains("offset_x") || cfg.contains("offset_y")) {
    // Offsets to 0 first, so the full size range is allowed
    VmbFeatureIntSet(gCam, "OffsetX", 0);
    VmbFeatureIntSet(gCam, "OffsetY", 0);
    VmbInt64_t wmax = get_int("WidthMax", get_int("Width"));
    VmbInt64_t hmax = get_int("HeightMax", get_int("Height"));
    if (cfg.contains("width"))
      set_int_clamped("Width", cfg["width"].get<VmbInt64_t>());
    if (cfg.contains("height"))
      set_int_clamped("Height", cfg["height"].get<VmbInt64_t>());
    VmbInt64_t w = get_int("Width"), h = get_int("Height");
    VmbInt64_t ox = cfg.contains("offset_x") ? cfg["offset_x"].get<VmbInt64_t>() : (wmax - w) / 2;
    VmbInt64_t oy = cfg.contains("offset_y") ? cfg["offset_y"].get<VmbInt64_t>() : (hmax - h) / 2;
    set_int_clamped("OffsetX", ox);
    set_int_clamped("OffsetY", oy);
  }

  // NextWave's ring holds at most MAX_IMAGE_SIZE pixels per frame
  VmbInt64_t w = get_int("Width"), h = get_int("Height");
  if (w * h > MAX_IMAGE_SIZE) {
    spdlog::warn("Goldeye: {}x{} is larger than NextWave allows; cropping to 2048x2048", (long long)w, (long long)h);
    set_int_clamped("Width", 2048);
    set_int_clamped("Height", 2048);
  }
  spdlog::info("Goldeye: image {}x{} at ({},{})", (long long)get_int("Width"), (long long)get_int("Height"),
               (long long)get_int("OffsetX"), (long long)get_int("OffsetY"));
}

static void configure_exposure_gain(const json& cfg)
{
  set_enum("ExposureAuto", "Off", false);
  set_enum("GainAuto", "Off", false);
  if (cfg.contains("exposure_us"))
    gExposureUs = cfg["exposure_us"].get<double>();
  if (set_float_clamped("ExposureTime", gExposureUs) == 0)
    VmbFeatureFloatGet(gCam, "ExposureTime", &gExposureUs);
  if (cfg.contains("gain"))
    set_float_clamped("Gain", cfg["gain"].get<double>());
}

static int start_capture(void)
{
  VmbUint32_t payload = 0;
  VMB_CHECK(VmbPayloadSizeGet(gCam, &payload), "PayloadSizeGet");

  gFrameBuffers.assign(NUM_VMB_FRAMES, std::vector<uint8_t>(payload));
  for (int i = 0; i < NUM_VMB_FRAMES; i++) {
    memset(&gFrames[i], 0, sizeof(VmbFrame_t));
    gFrames[i].buffer = gFrameBuffers[i].data();
    gFrames[i].bufferSize = payload;
    VMB_CHECK(VmbFrameAnnounce(gCam, &gFrames[i], sizeof(VmbFrame_t)), "FrameAnnounce");
  }
  VMB_CHECK(VmbCaptureStart(gCam), "CaptureStart");
  gCapturing = true;
  for (int i = 0; i < NUM_VMB_FRAMES; i++)
    VMB_CHECK(VmbCaptureFrameQueue(gCam, &gFrames[i], frame_callback), "CaptureFrameQueue");
  VMB_CHECK(VmbFeatureCommandRun(gCam, "AcquisitionStart"), "AcquisitionStart");
  gAcquiring = true;
  return 0;
}

static void stop_capture(void)
{
  if (gCam == nullptr)
    return;
  if (gAcquiring) {
    VmbFeatureCommandRun(gCam, "AcquisitionStop");
    gAcquiring = false;
  }
  gCapturing = false; // Callback stops re-queueing
  VmbCaptureEnd(gCam);
  VmbCaptureQueueFlush(gCam);
  VmbFrameRevokeAll(gCam);
}

static int open_camera(const std::string& wanted)
{
  VmbUint32_t count = 0;
  VMB_CHECK(VmbCamerasList(nullptr, 0, &count, sizeof(VmbCameraInfo_t)), "CamerasList");
  std::vector<VmbCameraInfo_t> cams(count);
  if (count > 0)
    VMB_CHECK(VmbCamerasList(cams.data(), count, &count, sizeof(VmbCameraInfo_t)), "CamerasList");
  spdlog::info("Goldeye: Vimba X sees {} camera(s)", count);

  const VmbCameraInfo_t* chosen = nullptr;
  for (VmbUint32_t i = 0; i < count; i++) {
    const VmbCameraInfo_t& c = cams[i];
    std::string model = c.modelName ? c.modelName : "";
    spdlog::info("Goldeye:   {} | {} | serial {}", c.cameraIdString ? c.cameraIdString : "?", model,
                 c.serialString ? c.serialString : "?");
    if (chosen != nullptr)
      continue;
    if (!wanted.empty()) {
      if ((c.cameraIdString && wanted == c.cameraIdString) || (c.serialString && wanted == c.serialString) ||
          (c.cameraIdExtended && wanted == c.cameraIdExtended))
        chosen = &c;
    } else if (model.find("Goldeye") != std::string::npos) {
      chosen = &c;
    }
  }
  if (chosen == nullptr) {
    if (wanted.empty())
      spdlog::error("Goldeye: no Goldeye camera found");
    else
      spdlog::error("Goldeye: camera '{}' not found", wanted);
    return -1;
  }

  spdlog::info("Goldeye: opening {} (serial {})", chosen->modelName ? chosen->modelName : "?",
               chosen->serialString ? chosen->serialString : "?");
  VMB_CHECK(VmbCameraOpen(chosen->cameraIdString, VmbAccessModeFull, &gCam), "CameraOpen");
  return 0;
}

static void close_camera(void);

// VmbC.dll is delay-loaded (see CMakeLists.txt): load it here, before any Vmb call, from PATH if it's
// there, otherwise from Vimba X's install folder (VIMBA_X_HOME). Its own DLLs sit beside it in api\bin.
static bool load_vmbc(void)
{
  if (GetModuleHandleA("VmbC.dll") != NULL || LoadLibraryA("VmbC.dll") != NULL)
    return true;
  char home[MAX_PATH] = "";
  DWORD n = GetEnvironmentVariableA("VIMBA_X_HOME", home, MAX_PATH);
  if (n == 0 || n >= MAX_PATH) {
    spdlog::error("Goldeye: VmbC.dll not on PATH and VIMBA_X_HOME is not set. Is Vimba X installed?");
    return false;
  }
  std::string path = std::string(home) + "\\api\\bin\\VmbC.dll";
  if (LoadLibraryExA(path.c_str(), NULL, LOAD_WITH_ALTERED_SEARCH_PATH) == NULL) {
    spdlog::error("Goldeye: can't load {} (Windows error {})", path, (unsigned long)GetLastError());
    return false;
  }
  spdlog::info("Goldeye: loaded {}", path);
  return true;
}

static int init_camera(const char* params);

DECL init(const char* params)
{
  int result = init_camera(params);
  if (result != 0)
    close_camera(); // process() then only serves the UI socket, so the UI still connects
  return result;
}

static int init_camera(const char* params)
{
  plugin_access_shmem();

  json cfg = json::object();
  try {
    if (params != nullptr && params[0] != 0)
      cfg = json::parse(params);
    if (!cfg.is_object())
      cfg = json::object();
  } catch (std::exception& e) {
    spdlog::warn("Goldeye: can't parse settings '{}': {}", params, e.what());
  }

  try {
    std::string trig = cfg.value("trigger", std::string("software"));
    if (trig == "hardware") gTrigger = TRIG_HARDWARE;
    else if (trig == "off") gTrigger = TRIG_OFF;
    else gTrigger = TRIG_SOFTWARE;
    gTriggerSource = cfg.value("trigger_source", std::string("Line0"));
    gShiftOverride = cfg.value("shift", -1);
    gTimeoutExtraMs = cfg.value("timeout_ms", 200);
  } catch (std::exception& e) {
    spdlog::warn("Goldeye: bad setting: {}", e.what());
  }

  if (!load_vmbc())
    return -1;

  VmbVersionInfo_t ver;
  if (VmbVersionQuery(&ver, sizeof(ver)) == VmbErrorSuccess)
    spdlog::info("Goldeye: Vimba X API {}.{}.{}", ver.major, ver.minor, ver.patch);

  VMB_CHECK(VmbStartup(nullptr), "VmbStartup");
  gVmbStarted = true;

  if (open_camera(cfg.value("camera_id", std::string(""))) != 0)
    return -1;

  try {
    set_enum("AcquisitionMode", "Continuous");
    if (configure_pixel_format(cfg.value("pixel_format", std::string(""))) != 0)
      return -1;
    configure_roi(cfg);
    configure_exposure_gain(cfg);
    if (configure_trigger() != 0)
      return -1;
  } catch (std::exception& e) {
    spdlog::error("Goldeye: bad setting: {}", e.what());
    return -1;
  }

  if (start_capture() != 0)
    return -1;

  spdlog::info("Goldeye: acquiring");
  return 0;
}

// Wait for a frame newer than gConsumedSeq; copy it into the next NextWave ring slot.
static int acquire_1_image(void)
{
  const int timeout_ms = (int)(gExposureUs / 1000.0) + gTimeoutExtraMs;
  std::unique_lock<std::mutex> lock(gMutex);
  if (!gCond.wait_for(lock, std::chrono::milliseconds(timeout_ms), [] { return gLatestSeq > gConsumedSeq; }))
    return -1;
  gConsumedSeq = gLatestSeq;

  const uint32_t width = gLatestW, height = gLatestH;

  nCurrRing += 1;
  if (nCurrRing >= NW_MAX_FRAMES) nCurrRing = 0;

  gpShmemHeader->lock = (uint8_t)1; // Everyone keep out until we are done!

  gpShmemHeader->header_version = (uint8_t)NW_HEADER_VERSION;
  gpShmemHeader->dimensions[0] = (uint16_t)height;
  gpShmemHeader->dimensions[1] = (uint16_t)width;
  gpShmemHeader->dimensions[2] = (uint16_t)0;
  gpShmemHeader->dimensions[3] = (uint16_t)0;
  gpShmemHeader->datatype_code = (uint8_t)7;
  gpShmemHeader->max_frames = (uint8_t)NW_MAX_FRAMES;

  gpShmemHeader->current_frame = (uint8_t)nCurrRing;
  gpShmemHeader->statuses[nCurrRing] = (uint64_t)NW_STATUS_READ;
  gpShmemHeader->timestamps[nCurrRing] = gLatestTimestamp;

  memcpy(((uint8_t*)(shmem_region2.get_address()) + (size_t)height * width * nCurrRing),
         gLatest.data(), (size_t)height * width);

  gpShmemHeader->lock = (uint8_t)0;
  return 0;
}

static int acquire_image(void)
{
  uint64_t seq_before;
  {
    std::lock_guard<std::mutex> lock(gMutex);
    seq_before = gLatestSeq;
    if (gTrigger != TRIG_OFF)
      gConsumedSeq = seq_before; // Want the frame from this trigger, not an older one
  }
  if (gTrigger == TRIG_SOFTWARE) {
    VmbError_t e = VmbFeatureCommandRun(gCam, "TriggerSoftware");
    if (e != VmbErrorSuccess) {
      spdlog::error("Goldeye: TriggerSoftware failed: {}", vmb_err(e));
      return -1;
    }
  }

  if (acquire_1_image() == 0)
    return 0;

  if (gTrigger == TRIG_HARDWARE)
    return -1; // No external trigger yet: nothing to recover

  // Some kind of error, try to restart acquisition (like plugin_flir)
  spdlog::warn("Goldeye: no frame (incomplete so far: {}); restarting acquisition", (unsigned long long)gIncomplete);
  VmbFeatureCommandRun(gCam, "AcquisitionStop");
  VmbFeatureCommandRun(gCam, "AcquisitionStart");
  if (gTrigger == TRIG_SOFTWARE)
    VmbFeatureCommandRun(gCam, "TriggerSoftware");
  if (acquire_1_image() == 0) {
    spdlog::info("NW/Goldeye stop/start succeeded.");
    return 0;
  }
  spdlog::error("NW/Goldeye didn't recover.");
  return -1;
}

DECL process(const char* params)
{
  (void)params;
  int result = (gCam != nullptr) ? acquire_image() : -1;

  char* msg = socket_check(CAMERA_SOCKET);
  if (msg != NULL) {
    const char* nodeName = NULL;
    if (msg[0] == 'E')
      nodeName = "ExposureTime";
    else if (msg[0] == 'G')
      nodeName = "Gain";

    if (nodeName != NULL && gCam != nullptr) {
      double dVal = atof(msg + 2);
      if (set_float_clamped(nodeName, dVal) == 0 && msg[0] == 'E')
        VmbFeatureFloatGet(gCam, "ExposureTime", &gExposureUs); // Frame timeout follows exposure
    }
  }

  return result;
}

static void close_camera(void)
{
  if (gCam != nullptr) {
    stop_capture();
    set_enum("TriggerMode", "Off", false);
    VmbCameraClose(gCam);
    gCam = nullptr;
  }
  if (gVmbStarted) {
    VmbShutdown();
    gVmbStarted = false;
  }
}

DECL plugin_close(const char* params)
{
  (void)params;
  close_camera();
  spdlog::info("Goldeye: closed");
  return 0;
}
