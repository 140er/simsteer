// SimSteer device plugin (prototype): an ETS2/ATS SDK plugin that
//  - selects the cab or the device camera through the SDK's semantical input device,
//  - on device frames copies the finished frame to shared memory and does not show it,
// so the screen keeps the cab view while SimSteer reads the device view.
// Control block "Local\\SimSteerDeviceCtl", frames in "Local\\SimSteerDeviceFrame".
#define WIN32_LEAN_AND_MEAN
#define COBJMACROS
#include <windows.h>
#include <d3d11.h>
#include <dxgi.h>
#include <string.h>
#include <stdio.h>
#include "scssdk_input.h"
#include "eurotrucks2/scssdk_eut2.h"
#include "eurotrucks2/scssdk_input_eut2.h"

struct Ctl {            // written by SimSteer, read here (except the stats)
    volatile LONG magic;        // 'SSDC'
    volatile LONG mode;         // 0 pass through, 1 hold device camera, 2 interleave
    volatile LONG period;       // interleave: one device frame every `period` frames (>= 2)
    volatile LONG phase;        // presents between selecting a camera and seeing it
    volatile LONG show_all;     // 1: also show device frames (debug)
    volatile LONG frames;       // stats: rendering frames seen by the input callback
    volatile LONG presents;     // stats: Present calls
    volatile LONG exported;     // stats: device frames written
    volatile LONG last_error;
    volatile LONG copy_us;      // stats: last copy time
};
struct FrameHeader { LONG magic, width, height, stride, seq, cam; LONGLONG qpc; };
static const LONG MAX_BYTES = 3840 * 2160 * 4;

static Ctl *g_ctl; static FrameHeader *g_frame; static HANDLE g_ctl_map, g_frame_map;
static scs_log_t g_log;
static LONG g_frame_no;                    // rendering frame index
static int g_selected = -1;                // 0 cab, 1 device, as last requested
static int g_history[8];                   // camera requested for recent frames
static int g_pending[4], g_pending_n;      // queued input events: index*2+value
static int g_release;
enum { IN_CAB = 0, IN_DEV = 1 };

static volatile LONG g_want = -1;         // camera for the frame being built: -1 none, 0 cab, 1 device

SCSAPI_RESULT input_event(scs_input_event_t *const e, const scs_u32_t flags, const scs_context_t) {
    if (flags & SCS_INPUT_EVENT_CALLBACK_FLAG_first_in_frame) {
        if (g_ctl) InterlockedIncrement(&g_ctl->frames);
        int w = g_want;
        g_pending_n = 0;
        if (w >= 0 && w != g_selected) {
            g_pending[g_pending_n++] = (w ? IN_DEV : IN_CAB) * 2 + 1;
            g_pending[g_pending_n++] = (w ? IN_CAB : IN_DEV) * 2 + 0;
            g_selected = w;
        } else if (g_selected >= 0 && g_release) {
            g_pending[g_pending_n++] = IN_CAB * 2; g_pending[g_pending_n++] = IN_DEV * 2;
            g_release = 0;
            if (w < 0) g_selected = -1;
        } else if (w != g_selected) g_release = 1;
        if (w == g_selected) g_release = 1;
    }
    if (g_pending_n <= 0) return SCS_RESULT_not_found;
    int ev = g_pending[--g_pending_n];
    e->input_index = ev / 2; e->value_bool.value = ev & 1;
    return SCS_RESULT_ok;
}

typedef HRESULT (STDMETHODCALLTYPE *Present_t)(IDXGISwapChain *, UINT, UINT);
static Present_t g_present; static void **g_slot;
static ID3D11Texture2D *g_staging; static UINT g_sw, g_sh; static DXGI_FORMAT g_sf;

static void export_frame(IDXGISwapChain *sc) {
    ID3D11Texture2D *back = NULL; ID3D11Device *dev = NULL; ID3D11DeviceContext *ctx = NULL;
    if (FAILED(sc->GetBuffer(0, __uuidof(ID3D11Texture2D), (void **)&back))) { g_ctl->last_error = 1; return; }
    back->GetDevice(&dev); dev->GetImmediateContext(&ctx);
    D3D11_TEXTURE2D_DESC d; back->GetDesc(&d);
    if (!g_staging || d.Width != g_sw || d.Height != g_sh || d.Format != g_sf) {
        if (g_staging) g_staging->Release();
        D3D11_TEXTURE2D_DESC s = d; s.Usage = D3D11_USAGE_STAGING; s.BindFlags = 0; s.MiscFlags = 0;
        s.CPUAccessFlags = D3D11_CPU_ACCESS_READ; s.SampleDesc.Count = 1; s.SampleDesc.Quality = 0;
        g_staging = NULL;
        if (FAILED(dev->CreateTexture2D(&s, NULL, &g_staging))) g_ctl->last_error = 2;
        g_sw = d.Width; g_sh = d.Height; g_sf = d.Format;
    }
    if (g_staging) {
        LARGE_INTEGER t0, t1, fq; QueryPerformanceCounter(&t0);
        if (d.SampleDesc.Count > 1) ctx->ResolveSubresource(g_staging, 0, back, 0, d.Format);
        else ctx->CopyResource(g_staging, back);
        D3D11_MAPPED_SUBRESOURCE m;
        if (SUCCEEDED(ctx->Map(g_staging, 0, D3D11_MAP_READ, 0, &m))) {
            LONG bytes = (LONG)(m.RowPitch * d.Height);
            if (bytes <= MAX_BYTES) {
                g_frame->seq |= 1;                                   // odd: being written
                memcpy((char *)(g_frame + 1), m.pData, bytes);
                g_frame->width = d.Width; g_frame->height = d.Height; g_frame->stride = m.RowPitch;
                g_frame->cam = (LONG)d.Format; QueryPerformanceCounter(&t1); g_frame->qpc = t1.QuadPart;
                g_frame->seq += 1;                                   // even: complete
                InterlockedIncrement(&g_ctl->exported);
                QueryPerformanceFrequency(&fq); g_ctl->copy_us = (LONG)((t1.QuadPart - t0.QuadPart) * 1000000 / fq.QuadPart);
            } else g_ctl->last_error = 4;
            ctx->Unmap(g_staging, 0);
        } else g_ctl->last_error = 3;
    }
    ctx->Release(); dev->Release(); back->Release();
}

static HRESULT STDMETHODCALLTYPE hooked_present(IDXGISwapChain *sc, UINT sync, UINT flags) {
    if (!g_ctl || (flags & DXGI_PRESENT_TEST)) return g_present(sc, sync, flags);
    LONG p = InterlockedIncrement(&g_ctl->presents);      // this present finishes frame p
    LONG mode = g_ctl->mode, period = g_ctl->period < 2 ? 2 : g_ctl->period;
    // The frame shown now was built with the camera asked for `1 + phase` presents ago.
    int cam = g_history[(p - (g_ctl->phase & 3)) & 7];
    int next = mode == 1 ? 1 : mode == 2 ? ((p + 1) % period == 0) : (g_selected > 0 ? 0 : -1);
    g_history[(p + 1) & 7] = next > 0;
    g_want = next;
    if (cam == 1 && (mode == 1 || mode == 2)) {
        export_frame(sc);
        if (mode == 2 && !g_ctl->show_all) return S_OK;   // keep the cab on screen
    }
    return g_present(sc, sync, flags);
}

static void hook_present() {
    WNDCLASSA wc = {0}; wc.lpfnWndProc = DefWindowProcA; wc.lpszClassName = "SimSteerProbe"; wc.hInstance = GetModuleHandleA(NULL);
    RegisterClassA(&wc);
    HWND w = CreateWindowA("SimSteerProbe", "", WS_OVERLAPPEDWINDOW, 0, 0, 8, 8, NULL, NULL, wc.hInstance, NULL);
    DXGI_SWAP_CHAIN_DESC sd = {0}; sd.BufferCount = 1; sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT; sd.OutputWindow = w; sd.SampleDesc.Count = 1; sd.Windowed = TRUE;
    IDXGISwapChain *sc = NULL; ID3D11Device *dev = NULL; ID3D11DeviceContext *ctx = NULL;
    HRESULT hr = D3D11CreateDeviceAndSwapChain(NULL, D3D_DRIVER_TYPE_HARDWARE, NULL, 0, NULL, 0, D3D11_SDK_VERSION, &sd, &sc, &dev, NULL, &ctx);
    if (SUCCEEDED(hr)) {
        void **vt = *(void ***)sc; g_slot = &vt[8];                   // IDXGISwapChain::Present
        g_present = (Present_t)*g_slot;
        DWORD old; VirtualProtect(g_slot, sizeof(void *), PAGE_READWRITE, &old);
        *g_slot = (void *)hooked_present;
        VirtualProtect(g_slot, sizeof(void *), old, &old);
        sc->Release(); ctx->Release(); dev->Release();
        if (g_log) g_log(SCS_LOG_TYPE_message, "simsteer_device: Present hooked");
    } else if (g_log) g_log(SCS_LOG_TYPE_error, "simsteer_device: could not create probe swap chain");
    DestroyWindow(w); UnregisterClassA("SimSteerProbe", wc.hInstance);
}

SCSAPI_RESULT scs_input_init(const scs_u32_t version, const scs_input_init_params_t *const params) {
    if (version != SCS_INPUT_VERSION_1_00) return SCS_RESULT_unsupported;
    const scs_input_init_params_v100_t *const p = static_cast<const scs_input_init_params_v100_t *>(params);
    g_log = p->common.log;
    g_ctl_map = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0, sizeof(Ctl), "Local\\SimSteerDeviceCtl");
    g_frame_map = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0, sizeof(FrameHeader) + MAX_BYTES, "Local\\SimSteerDeviceFrame");
    g_ctl = g_ctl_map ? (Ctl *)MapViewOfFile(g_ctl_map, FILE_MAP_ALL_ACCESS, 0, 0, 0) : NULL;
    g_frame = g_frame_map ? (FrameHeader *)MapViewOfFile(g_frame_map, FILE_MAP_ALL_ACCESS, 0, 0, 0) : NULL;
    if (!g_ctl || !g_frame) { g_log(SCS_LOG_TYPE_error, "simsteer_device: no shared memory"); return SCS_RESULT_generic_error; }
    g_ctl->magic = 0x43445353; g_frame->magic = 0x46445353;
    static const scs_input_device_input_t inputs[] = {
        {"cam1", "Cab camera", SCS_VALUE_TYPE_bool}, {"cam6", "Device camera", SCS_VALUE_TYPE_bool}};
    scs_input_device_t device; memset(&device, 0, sizeof(device));
    device.name = "simsteer"; device.display_name = "SimSteer device";
    device.type = SCS_INPUT_DEVICE_TYPE_semantical; device.input_count = 2; device.inputs = inputs;
    device.input_event_callback = input_event;
    if (p->register_device(&device) != SCS_RESULT_ok) { g_log(SCS_LOG_TYPE_error, "simsteer_device: register failed"); return SCS_RESULT_generic_error; }
    hook_present();
    return SCS_RESULT_ok;
}

SCSAPI_VOID scs_input_shutdown(void) {
    if (g_slot && g_present) { DWORD old; VirtualProtect(g_slot, sizeof(void *), PAGE_READWRITE, &old); *g_slot = (void *)g_present; VirtualProtect(g_slot, sizeof(void *), old, &old); }
    if (g_staging) { g_staging->Release(); g_staging = NULL; }
}

BOOL APIENTRY DllMain(HMODULE, DWORD, LPVOID) { return TRUE; }
