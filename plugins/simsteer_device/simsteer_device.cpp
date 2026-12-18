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
#include <dxgi1_3.h>
#include <string.h>
#include <stdio.h>
#include "scssdk_input.h"
#include "scssdk_telemetry.h"
#include "eurotrucks2/scssdk_eut2.h"
#include "eurotrucks2/scssdk_input_eut2.h"
#include "eurotrucks2/scssdk_telemetry_eut2.h"

struct Ctl {            // written by SimSteer, read here (except the stats)
    volatile LONG magic;        // 'SSDC'
    volatile LONG mode;         // 0 pass through, 1 hold device camera, 2 interleave, 3 copy a part of every frame
    volatile LONG period;       // interleave: one device frame every `period` frames (>= 2)
    volatile LONG phase;        // presents between asking for a camera and seeing it; < 0: measure
    volatile LONG show_all;     // mode 2: 1 also shows device frames; mode 3: measuring switches, see region_present
    volatile LONG frames;       // stats: input callbacks that started a frame
    volatile LONG presents;     // stats: Present calls
    volatile LONG exported;     // stats: device frames written
    volatile LONG last_error;
    volatile LONG copy_us;      // stats: time spent in the last frame read-back
    volatile LONG measured;     // stats: measured phase, -1 until known
    volatile LONG late;         // stats: read-backs that had to wait for the GPU
    // mode 3: the part of the frame that holds the device view, in 1/10000 of its width and height
    volatile LONG rect_x, rect_y, rect_w, rect_h;
    // mode 3: the part of the frame, from its top left corner, that goes to the screen (0: all of it)
    volatile LONG show_w, show_h;
};
// `sim_us` and `render_us` are the game's own clocks for the frame, from the telemetry API.
struct FrameHeader { LONG magic, width, height, stride, seq, cam; LONGLONG qpc, sim_us, render_us; };
// One row per Present, in "Local\\SimSteerDeviceTimes": what the game's clocks did around hidden frames.
// `hook_us`: this plugin's own work before the real Present; `present_us`: how long the real Present took;
// `refreshes`/`shown`: DXGI's count of display refreshes and of presents that reached the screen;
// `start_qpc`: when the game started building the frame.
// `gpu_us`: how long the GPU spent on this frame, from its first command to its last (0 until known).
struct TimeRow { LONG present, cam, hidden, starts, hook_us, present_us, refreshes, shown; LONGLONG qpc, sim_us, render_us, start_qpc; LONG gpu_us, spare; };
struct Times { volatile LONG magic, head; TimeRow rows[8192]; };
static const LONG MAX_BYTES = 3840 * 2160 * 4;

static Ctl *g_ctl; static FrameHeader *g_frame; static HANDLE g_ctl_map, g_frame_map;
static Times *g_times; static HANDLE g_times_map;
static volatile LONGLONG g_sim_us, g_render_us;   // of the frame being built
static volatile LONG g_starts;                    // frame starts since the last Present
static LONGLONG g_staged_sim[3], g_staged_render[3];
static volatile LONGLONG g_start_qpc;              // when the frame being built started
static TimeRow *g_row;                            // the row of the Present in progress

static void note_present(LONG p, int cam, bool hidden) {
    if (!g_times) return;
    TimeRow &r = g_times->rows[g_times->head & 8191];
    LARGE_INTEGER t; QueryPerformanceCounter(&t);
    r.present = p; r.cam = cam; r.hidden = hidden; r.starts = InterlockedExchange(&g_starts, 0);
    r.qpc = t.QuadPart; r.sim_us = g_sim_us; r.render_us = g_render_us; r.start_qpc = g_start_qpc;
    r.hook_us = r.present_us = r.refreshes = r.shown = r.gpu_us = r.spare = 0;
    g_row = &r;
    InterlockedIncrement(&g_times->head);
}

SCSAPI_VOID frame_start(const scs_event_t, const void *const info, const scs_context_t) {
    const scs_telemetry_frame_start_t *const f = static_cast<const scs_telemetry_frame_start_t *>(info);
    g_sim_us = (LONGLONG)f->simulation_time; g_render_us = (LONGLONG)f->render_time;
    LARGE_INTEGER t; QueryPerformanceCounter(&t); g_start_qpc = t.QuadPart;
    InterlockedIncrement(&g_starts);
}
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
static ID3D11Texture2D *g_staging[3]; static D3D11_TEXTURE2D_DESC g_desc;
static int g_waiting[3], g_waiting_n;      // mode 3: staging textures with a frame not read back yet, oldest first
static int g_filled = -1, g_next;          // staging texture holding an unread device frame

static bool ensure_staging(ID3D11Device *dev, const D3D11_TEXTURE2D_DESC &d) {
    if (g_staging[0] && d.Width == g_desc.Width && d.Height == g_desc.Height && d.Format == g_desc.Format) return true;
    for (int i = 0; i < 3; i++) { if (g_staging[i]) g_staging[i]->Release(); g_staging[i] = NULL; }
    D3D11_TEXTURE2D_DESC s = d; s.Usage = D3D11_USAGE_STAGING; s.BindFlags = 0; s.MiscFlags = 0;
    s.CPUAccessFlags = D3D11_CPU_ACCESS_READ; s.SampleDesc.Count = 1; s.SampleDesc.Quality = 0;
    g_filled = -1; g_waiting_n = 0;
    for (int i = 0; i < 3; i++) if (FAILED(dev->CreateTexture2D(&s, NULL, &g_staging[i]))) { g_ctl->last_error = 2; return false; }
    g_desc = d; return true;
}

static void copy_back(ID3D11DeviceContext *ctx, ID3D11Texture2D *back, ID3D11Texture2D *to) {
    if (g_desc.SampleDesc.Count > 1) ctx->ResolveSubresource(to, 0, back, 0, g_desc.Format);
    else ctx->CopyResource(to, back);
}

// Write a finished device frame to shared memory. With `wait` false it gives up
// while the GPU is still busy, so the game is not held up.
static bool publish(ID3D11DeviceContext *ctx, bool wait) {
    if (g_filled < 0) return true;
    LARGE_INTEGER t0, t1, fq; QueryPerformanceCounter(&t0);
    D3D11_MAPPED_SUBRESOURCE m;
    HRESULT hr = ctx->Map(g_staging[g_filled], 0, D3D11_MAP_READ, wait ? 0 : D3D11_MAP_FLAG_DO_NOT_WAIT, &m);
    if (hr == DXGI_ERROR_WAS_STILL_DRAWING) return false;
    if (FAILED(hr)) { g_ctl->last_error = 3; g_filled = -1; return true; }
    LONG bytes = (LONG)(m.RowPitch * g_desc.Height);
    if (bytes <= MAX_BYTES) {
        g_frame->seq |= 1;                                   // odd: being written
        memcpy((char *)(g_frame + 1), m.pData, bytes);
        g_frame->width = g_desc.Width; g_frame->height = g_desc.Height; g_frame->stride = m.RowPitch;
        g_frame->cam = (LONG)g_desc.Format; QueryPerformanceCounter(&t1); g_frame->qpc = t1.QuadPart;
        g_frame->sim_us = g_staged_sim[g_filled]; g_frame->render_us = g_staged_render[g_filled];
        g_frame->seq += 1;                                   // even: complete
        InterlockedIncrement(&g_ctl->exported);
        QueryPerformanceFrequency(&fq); g_ctl->copy_us = (LONG)((t1.QuadPart - t0.QuadPart) * 1000000 / fq.QuadPart);
    } else g_ctl->last_error = 4;
    ctx->Unmap(g_staging[g_filled], 0);
    if (wait) InterlockedIncrement(&g_ctl->late);
    g_filled = -1;
    return true;
}

// Measuring the delay: ask for the device camera for one frame in eight, show
// every frame, and see which present looks least like the cab.
static int g_cal_pos = -1, g_cal_votes[3], g_cal_n; static float g_cal_ref[64], g_cal_diff[8];
static void signature(ID3D11DeviceContext *ctx, ID3D11Texture2D *back, float out[64]) {
    copy_back(ctx, back, g_staging[1]);
    D3D11_MAPPED_SUBRESOURCE m; memset(out, 0, 64 * sizeof(float));
    if (FAILED(ctx->Map(g_staging[1], 0, D3D11_MAP_READ, 0, &m))) return;
    for (int cy = 0; cy < 8; cy++) for (int cx = 0; cx < 8; cx++) {
        unsigned sum = 0, n = 0;
        for (UINT y = cy * g_desc.Height / 8; y < (cy + 1) * g_desc.Height / 8; y += 8) {
            const unsigned char *row = (const unsigned char *)m.pData + y * m.RowPitch;
            for (UINT x = cx * g_desc.Width / 8; x < (cx + 1) * g_desc.Width / 8; x += 8) { sum += row[x * 4 + 1]; n++; }
        }
        out[cy * 8 + cx] = n ? (float)sum / n : 0;
    }
    ctx->Unmap(g_staging[1], 0);
}

// GPU time per frame, for measuring (ctl.show_all bit 2): a timestamp query at the
// end of each frame's commands and one right after Present, so the span between
// "after Present n-1" and "end of frame n" is what the GPU spent on frame n.
static ID3D11Query *g_q_end[8], *g_q_begin[8], *g_q_disjoint; static TimeRow *g_q_row[8];
static UINT64 g_gpu_hz, g_q_begun[8]; static LONG g_q_n; static bool g_q_open;
static void gpu_marks(IDXGISwapChain *sc, TimeRow *r, bool after) {
    ID3D11Device *dev = NULL; ID3D11DeviceContext *ctx = NULL;
    if (FAILED(sc->GetDevice(__uuidof(ID3D11Device), (void **)&dev))) return;
    dev->GetImmediateContext(&ctx);
    if (!g_q_disjoint) {
        D3D11_QUERY_DESC qd; qd.MiscFlags = 0; qd.Query = D3D11_QUERY_TIMESTAMP_DISJOINT; dev->CreateQuery(&qd, &g_q_disjoint);
        qd.Query = D3D11_QUERY_TIMESTAMP;
        for (int i = 0; i < 8; i++) { dev->CreateQuery(&qd, &g_q_end[i]); dev->CreateQuery(&qd, &g_q_begin[i]); }
    }
    if (g_q_disjoint && g_q_end[7] && g_q_begin[7]) {
        int i = g_q_n & 7;
        if (!after) {
            // Read the oldest pair back first: its slot is about to be reused.
            UINT64 end = 0;
            if (g_q_row[i] && g_gpu_hz && g_q_begun[i] && ctx->GetData(g_q_end[i], &end, sizeof(end), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK && end > g_q_begun[i])
                g_q_row[i]->gpu_us = (LONG)((end - g_q_begun[i]) * 1000000 / g_gpu_hz);
            if (!g_q_open) { ctx->Begin(g_q_disjoint); g_q_open = true; }
            ctx->End(g_q_end[i]); g_q_row[i] = r;
            // The begin mark of this frame was set after the Present before it.
            int prev = (g_q_n - 1) & 7; UINT64 begun = 0;
            g_q_begun[i] = ctx->GetData(g_q_begin[prev], &begun, sizeof(begun), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK ? begun : 0;
        } else {
            ctx->End(g_q_begin[i]);
            // Now and then: the GPU clock's rate. Its answer comes some frames later.
            static bool asked;
            if (!asked && (g_q_n & 63) == 63) { ctx->End(g_q_disjoint); asked = true; }
            else if (asked) {
                D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj;
                if (ctx->GetData(g_q_disjoint, &dj, sizeof(dj), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK) {
                    if (!dj.Disjoint) g_gpu_hz = dj.Frequency;
                    asked = false; g_q_open = false;
                }
            }
            g_q_n++;
        }
    }
    ctx->Release(); dev->Release();
}

// The real Present, timed, with DXGI's own count of what reached the screen.
static HRESULT timed_present(IDXGISwapChain *sc, UINT sync, UINT flags) {
    TimeRow *r = g_row; g_row = NULL;
    if (!r) return g_present(sc, sync, flags);
    bool gpu = g_ctl && (g_ctl->show_all & 4);
    if (gpu) gpu_marks(sc, r, false);
    static LONGLONG hz; LARGE_INTEGER a, b;
    if (!hz) { QueryPerformanceFrequency(&a); hz = a.QuadPart; }
    QueryPerformanceCounter(&a);
    r->hook_us = (LONG)((a.QuadPart - r->qpc) * 1000000 / hz);
    HRESULT hr = g_present(sc, sync, flags);
    QueryPerformanceCounter(&b);
    r->present_us = (LONG)((b.QuadPart - a.QuadPart) * 1000000 / hz);
    if (gpu) gpu_marks(sc, r, true);
    DXGI_FRAME_STATISTICS fs;
    if (SUCCEEDED(sc->GetFrameStatistics(&fs))) { r->refreshes = (LONG)fs.PresentRefreshCount; r->shown = (LONG)fs.PresentCount; }
    return hr;
}

// Show only the top left `w` x `h` of the frame, stretched over the window (0: all of it).
// A flip-model swap chain does this itself; the frame stays whole for the copy.
static UINT g_shown_w, g_shown_h;
static void show_part(IDXGISwapChain *sc, UINT w, UINT h) {
    if (w == g_shown_w && h == g_shown_h) return;
    IDXGISwapChain2 *sc1 = NULL;
    if (SUCCEEDED(sc->QueryInterface(__uuidof(IDXGISwapChain2), (void **)&sc1))) {
        DXGI_SWAP_CHAIN_DESC sd;
        if (w == 0 && SUCCEEDED(sc->GetDesc(&sd))) { if (FAILED(sc1->SetSourceSize(sd.BufferDesc.Width, sd.BufferDesc.Height))) g_ctl->last_error = 8; }
        else if (w && FAILED(sc1->SetSourceSize(w, h))) g_ctl->last_error = 8;
        sc1->Release();
    } else g_ctl->last_error = 8;
    g_shown_w = w; g_shown_h = h;
}

// Mode 3: the game draws the device view into a part of every frame (a second
// view in multimon_config.sii). That part is copied out every `period` game steps;
// nothing is hidden and no camera is switched, so the game's timing is untouched.
static HRESULT region_present(IDXGISwapChain *sc, UINT sync, UINT flags, LONG p, LONG period) {
    g_want = g_selected > 0 ? 0 : -1; g_cal_pos = -1;
    static bool told;
    if (!told && g_log) {
        DXGI_SWAP_CHAIN_DESC sd; char line[160];
        if (SUCCEEDED(sc->GetDesc(&sd))) {
            sprintf_s(line, sizeof(line), "simsteer_device: swap chain %ux%u effect %d buffers %u flags 0x%x windowed %d", sd.BufferDesc.Width, sd.BufferDesc.Height, (int)sd.SwapEffect, sd.BufferCount, sd.Flags, (int)sd.Windowed);
            g_log(SCS_LOG_TYPE_message, line);
        }
        told = true;
    }
    // `period` counts the game's 1/60 s steps here, not frames: a frame is taken
    // once the game's clock is that many steps on from the last one taken, so a
    // dropped or doubled frame does not change the spacing. Without the clock
    // (or with the game paused) every `period`-th frame is taken instead.
    static LONGLONG taken_sim, taken_qpc, hz; static LONG since;
    LARGE_INTEGER now; QueryPerformanceCounter(&now);
    if (!hz) { LARGE_INTEGER f; QueryPerformanceFrequency(&f); hz = f.QuadPart; }
    LONGLONG sim = g_sim_us;
    bool take = sim - taken_sim >= (LONGLONG)period * 16667 - 8000 || sim < taken_sim;
    if (!take && ++since >= period && (now.QuadPart - taken_qpc) * 1000 / hz > 250) take = true;
    if (take) { taken_sim = sim; taken_qpc = now.QuadPart; since = 0; }
    note_present(p, take, false);
    ID3D11Texture2D *back = NULL; ID3D11Device *dev = NULL; ID3D11DeviceContext *ctx = NULL;
    if (FAILED(sc->GetBuffer(0, __uuidof(ID3D11Texture2D), (void **)&back))) { g_ctl->last_error = 1; return timed_present(sc, sync, flags); }
    back->GetDevice(&dev); dev->GetImmediateContext(&ctx);
    D3D11_TEXTURE2D_DESC d; back->GetDesc(&d);
    if (g_ctl->show_w > 0 && g_ctl->show_h > 0)
        show_part(sc, (UINT)((LONGLONG)d.Width * g_ctl->show_w / 10000) & ~1u, (UINT)((LONGLONG)d.Height * g_ctl->show_h / 10000) & ~1u);
    else show_part(sc, 0, 0);
    D3D11_BOX box; box.front = 0; box.back = 1;
    box.left = (UINT)((LONGLONG)d.Width * g_ctl->rect_x / 10000); box.top = (UINT)((LONGLONG)d.Height * g_ctl->rect_y / 10000);
    box.right = box.left + (UINT)((LONGLONG)d.Width * g_ctl->rect_w / 10000); box.bottom = box.top + (UINT)((LONGLONG)d.Height * g_ctl->rect_h / 10000);
    if (box.right > d.Width || box.bottom > d.Height || box.right <= box.left || box.bottom <= box.top) g_ctl->last_error = 6;
    else if (d.SampleDesc.Count > 1) g_ctl->last_error = 7;          // a multisampled back buffer needs a resolve first
    else if (!(g_ctl->show_all & 1)) {                              // bit 0, for measuring: copy nothing
        D3D11_TEXTURE2D_DESC part = d; part.Width = box.right - box.left; part.Height = box.bottom - box.top;
        if (ensure_staging(dev, part)) {
            // Read back what is ready, oldest first, and never wait for the GPU: a
            // frame that is still being drawn stays in its texture for a later Present.
            bool wait = take && (g_ctl->show_all & 2);                // bit 1, for measuring: wait as the first version did
            while (g_waiting_n > 0) {
                g_filled = g_waiting[0];
                if (!publish(ctx, wait)) break;
                g_waiting_n--; g_waiting[0] = g_waiting[1]; g_waiting[1] = g_waiting[2];
            }
            g_filled = -1;
            if (take && g_waiting_n == 3) InterlockedIncrement(&g_ctl->late);     // all three busy: this frame is dropped
            else if (take) {
                int to = 0;
                while (to < 3 && ((g_waiting_n > 0 && g_waiting[0] == to) || (g_waiting_n > 1 && g_waiting[1] == to) || (g_waiting_n > 2 && g_waiting[2] == to))) to++;
                ctx->CopySubresourceRegion(g_staging[to], 0, 0, 0, 0, back, 0, &box);
                g_staged_sim[to] = g_sim_us; g_staged_render[to] = g_render_us;
                g_waiting[g_waiting_n++] = to;
            }
        }
    }
    ctx->Release(); dev->Release(); back->Release();
    return timed_present(sc, sync, flags);
}

static HRESULT STDMETHODCALLTYPE hooked_present(IDXGISwapChain *sc, UINT sync, UINT flags) {
    if (!g_ctl || (flags & DXGI_PRESENT_TEST)) return g_present(sc, sync, flags);
    LONG p = InterlockedIncrement(&g_ctl->presents);      // this present finishes frame p
    LONG mode = g_ctl->mode, period = g_ctl->period < 2 ? 2 : g_ctl->period;
    if (mode == 3) return region_present(sc, sync, flags, p, period);
    show_part(sc, 0, 0);
    if (mode != 1 && mode != 2) {
        g_want = g_selected > 0 ? 0 : -1; g_cal_pos = -1; g_filled = -1;
        g_history[(p + 1) & 7] = 0;
        note_present(p, 0, false);
        return timed_present(sc, sync, flags);
    }
    ID3D11Texture2D *back = NULL; ID3D11Device *dev = NULL; ID3D11DeviceContext *ctx = NULL;
    if (FAILED(sc->GetBuffer(0, __uuidof(ID3D11Texture2D), (void **)&back))) { g_ctl->last_error = 1; return g_present(sc, sync, flags); }
    back->GetDevice(&dev); dev->GetImmediateContext(&ctx);
    D3D11_TEXTURE2D_DESC d; back->GetDesc(&d);
    bool hide = false;
    if (ensure_staging(dev, d)) {
        LONG phase = g_ctl->phase >= 0 ? (g_ctl->phase & 3) : g_ctl->measured;
        if (mode == 2 && phase < 0) {                     // measuring
            if (g_cal_pos < 0) { g_cal_pos = 0; g_cal_n = 0; }
            float sig[64]; signature(ctx, back, sig);
            if (g_cal_pos == 0) memcpy(g_cal_ref, sig, sizeof(sig));
            float diff = 0; for (int i = 0; i < 64; i++) diff += sig[i] > g_cal_ref[i] ? sig[i] - g_cal_ref[i] : g_cal_ref[i] - sig[i];
            g_cal_diff[g_cal_pos] = diff;
            g_want = g_cal_pos == 0 ? 1 : 0;              // the frame after position 0 is asked from the device
            if (++g_cal_pos == 8) {
                int best = 1; for (int j = 2; j < 8; j++) if (g_cal_diff[j] > g_cal_diff[best]) best = j;
                g_cal_votes[g_cal_n++] = best - 1;
                g_cal_pos = 0;
                if (g_cal_n == 3) {
                    if (g_cal_votes[0] == g_cal_votes[1] && g_cal_votes[1] == g_cal_votes[2] && g_cal_votes[0] <= 3) g_ctl->measured = g_cal_votes[0];
                    else { g_ctl->last_error = 5; g_ctl->measured = 2; }
                    g_cal_pos = -1; g_want = 0;
                    for (int i = 0; i < 8; i++) g_history[i] = 0;
                }
            }
        } else {
            int cam = mode == 1 ? 1 : g_history[(p - phase) & 7];
            int next = mode == 1 ? 1 : ((p + 1) % period == 0);
            g_history[(p + 1) & 7] = next;
            g_want = next;
            note_present(p, cam, cam == 1 && mode == 2 && !g_ctl->show_all);
            if (cam == 1) {
                if (g_filled >= 0) publish(ctx, true);    // the previous one must go first
                copy_back(ctx, back, g_staging[g_next]);
                g_staged_sim[g_next] = g_sim_us; g_staged_render[g_next] = g_render_us;
                g_filled = g_next; g_next ^= 1;
                hide = mode == 2 && !g_ctl->show_all;     // keep the cab on screen
            } else publish(ctx, false);
        }
    }
    ctx->Release(); dev->Release(); back->Release();
    if (hide) { g_row = NULL; return S_OK; }
    return timed_present(sc, sync, flags);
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
    g_times_map = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0, sizeof(Times), "Local\\SimSteerDeviceTimes");
    g_times = g_times_map ? (Times *)MapViewOfFile(g_times_map, FILE_MAP_ALL_ACCESS, 0, 0, 0) : NULL;
    if (g_times) g_times->magic = 0x54445353;
    if (!g_ctl || !g_frame) { g_log(SCS_LOG_TYPE_error, "simsteer_device: no shared memory"); return SCS_RESULT_generic_error; }
    g_ctl->magic = 0x43445353; g_frame->magic = 0x46445353; g_ctl->measured = -1;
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
    for (int i = 0; i < 3; i++) if (g_staging[i]) { g_staging[i]->Release(); g_staging[i] = NULL; }
}

// The telemetry API, only for the game's clocks at each frame start.
SCSAPI_RESULT scs_telemetry_init(const scs_u32_t version, const scs_telemetry_init_params_t *const params) {
    if (version != SCS_TELEMETRY_VERSION_1_01) return SCS_RESULT_unsupported;
    const scs_telemetry_init_params_v101_t *const p = static_cast<const scs_telemetry_init_params_v101_t *>(params);
    return p->register_for_event(SCS_TELEMETRY_EVENT_frame_start, frame_start, NULL);
}

SCSAPI_VOID scs_telemetry_shutdown(void) {}

BOOL APIENTRY DllMain(HMODULE, DWORD, LPVOID) { return TRUE; }
