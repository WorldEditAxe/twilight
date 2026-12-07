/*
 * SDL_twilightaudio.c -- SDL2's audio driver for a program running in a web page on Twilight.
 *
 * There are no threads: the program's audio callback runs once per frame, from SDL_GL_SwapWindow
 * (TWILIGHT_PumpAudio), for as many frames as the page's AudioWorklet wants to keep its queue full (web_audio_wanted),
 * and the result goes to the page as interleaved signed 16-bit stereo at the AudioContext's rate (web_audio_push).
 *
 * The device runs at the rate the program asked for, in 16-bit stereo (SDL converts other formats and channel
 * counts, the device's stream, as SDL's emscripten driver does), and this driver changes the rate to the page's
 * itself: a windowed-sinc resampler whose position carries over from one period to the next. SDL2's own stream
 * resampler is not used for that: it resamples every period it is given on its own and drops the fraction of an
 * output frame each period ends on (1024 frames at 44100 Hz are 1114.56 at 48000 Hz, of which it makes 1114), a
 * jump in the wave 43 times a second that was heard as a buzz over the sound.
 *
 * GPL-2.0-or-later.
 */
#include "../../SDL_internal.h"

#ifdef SDL_AUDIO_DRIVER_TWILIGHT

#include "SDL_audio.h"
#include "../SDL_audio_c.h"
#include "../SDL_sysaudio.h"

#include "web.h"

static SDL_AudioDevice *the_device;

/* -- the resampler: the device's rate (in_rate) to the page's (out_rate) ------------------------------------------------
   Every output frame is the input around its position (TAPS frames, half before and half after) weighed by a
   Kaiser-windowed sinc, cut off below the lower of the two Nyquist frequencies. The filter is tabulated for PHASES
   positions between two input frames and interpolated between them. The position is exact: whole input frames
   (pos) and out_rate-ths of one (frac). */

#define TAPS 32
#define PHASES 256
#define OUT_BLOCK 1024

static struct {
    int on;                      /* the rates differ */
    int in_rate, out_rate;
    float *filter;               /* (PHASES + 1) * TAPS */
    float *in;                   /* stereo input frames, in_len of in_cap */
    int in_len, in_cap;
    int pos;                     /* input frame before the next output frame */
    int frac;                    /* and how far past it, in out_rate-ths */
    Sint16 out[OUT_BLOCK * 2];
} rs;

static double bessel_i0(double x)
{
    double sum = 1.0, term = 1.0;
    int k;
    for (k = 1; k < 64; k++) {
        term *= (x / (2.0 * k)) * (x / (2.0 * k));
        sum += term;
        if (term < sum * 1e-12) {
            break;
        }
    }
    return sum;
}

static void resampler_free(void)
{
    SDL_free(rs.filter);
    SDL_free(rs.in);
    SDL_zero(rs);
}

static int resampler_init(int in_rate, int out_rate, int period)
{
    const double beta = 8.0;
    const double cutoff = 0.5 * 0.92 * (out_rate < in_rate ? (double)out_rate / in_rate : 1.0); /* of in_rate */
    int p, k;

    resampler_free();
    if (in_rate == out_rate) {
        return 0;
    }
    rs.filter = (float *)SDL_malloc(sizeof(float) * (PHASES + 1) * TAPS);
    rs.in_cap = TAPS + 2 * period;
    rs.in = (float *)SDL_calloc(rs.in_cap * 2, sizeof(float));
    if (!rs.filter || !rs.in) {
        resampler_free();
        return SDL_OutOfMemory();
    }
    for (p = 0; p <= PHASES; p++) {
        const double phase = (double)p / PHASES;
        float *row = rs.filter + p * TAPS;
        double sum = 0.0;
        for (k = 0; k < TAPS; k++) {
            /* distance from the output position to input frame (pos - TAPS/2 + 1 + k) */
            const double d = (k - TAPS / 2 + 1) - phase;
            const double x = d / (TAPS / 2);
            const double w = (x <= -1.0 || x >= 1.0) ? 0.0 : bessel_i0(beta * SDL_sqrt(1.0 - x * x)) / bessel_i0(beta);
            const double a = 2.0 * cutoff * d;
            const double h = 2.0 * cutoff * (d == 0.0 ? 1.0 : SDL_sin(M_PI * a) / (M_PI * a));
            row[k] = (float)(h * w);
            sum += h * w;
        }
        for (k = 0; k < TAPS; k++) {
            row[k] = (float)(row[k] / sum); /* unity gain at 0 Hz in every phase */
        }
    }
    rs.on = 1;
    rs.in_rate = in_rate;
    rs.out_rate = out_rate;
    rs.in_len = TAPS / 2 - 1; /* silence before the first frame */
    rs.pos = TAPS / 2 - 1;
    rs.frac = 0;
    return 0;
}

/* One period of the device: the callback's output, converted to the device's spec, in work_buffer. */
static int fill_period(SDL_AudioDevice *this)
{
    SDL_AudioCallback callback = this->callbackspec.callback;
    const int stream_len = this->callbackspec.size;

    if (!SDL_AtomicGet(&this->enabled) || SDL_AtomicGet(&this->paused)) {
        if (this->stream) {
            SDL_AudioStreamClear(this->stream);
        }
        SDL_memset(this->work_buffer, this->spec.silence, this->spec.size);
        return 1;
    }
    if (!this->stream) {
        callback(this->callbackspec.userdata, this->work_buffer, stream_len);
        return 1;
    }
    while (SDL_AudioStreamAvailable(this->stream) < (int)this->spec.size) {
        callback(this->callbackspec.userdata, this->work_buffer, stream_len);
        if (SDL_AudioStreamPut(this->stream, this->work_buffer, stream_len) == -1) {
            SDL_AudioStreamClear(this->stream);
            SDL_AtomicSet(&this->enabled, 0);
            return 0;
        }
    }
    if (SDL_AudioStreamGet(this->stream, this->work_buffer, this->spec.size) != (int)this->spec.size) {
        SDL_memset(this->work_buffer, this->spec.silence, this->spec.size);
    }
    return 1;
}

/* Input up to frame `need` (exclusive) in rs.in: whole periods from the callback; the frames no output frame will use
   again are dropped first. */
static int resampler_input(SDL_AudioDevice *this, int need)
{
    while (rs.in_len < need) {
        const int samples = this->spec.samples;
        const Sint16 *src = (const Sint16 *)this->work_buffer;
        int i;
        if (rs.in_len + samples > rs.in_cap) {
            const int drop = rs.pos - (TAPS / 2 - 1);
            if (drop > 0) {
                SDL_memmove(rs.in, rs.in + drop * 2, sizeof(float) * 2 * (rs.in_len - drop));
                rs.in_len -= drop;
                rs.pos -= drop;
                need -= drop;
            }
            if (rs.in_len + samples > rs.in_cap) {
                return 0; /* cannot happen: in_cap holds TAPS frames and two periods */
            }
        }
        if (!fill_period(this)) {
            return 0;
        }
        for (i = 0; i < samples * 2; i++) {
            rs.in[rs.in_len * 2 + i] = src[i];
        }
        rs.in_len += samples;
    }
    return 1;
}

static void resampler_pump(SDL_AudioDevice *this, int wanted)
{
    while (wanted > 0) {
        const int n = SDL_min(wanted, OUT_BLOCK);
        int i, k;
        for (i = 0; i < n; i++) {
            const float *x, *f0, *f1;
            float t, l = 0.0f, r = 0.0f;
            int p;
            if (!resampler_input(this, rs.pos + TAPS / 2 + 1)) {
                return;
            }
            /* the filter for this position: between two tabulated phases */
            t = (float)rs.frac * PHASES / rs.out_rate;
            p = (int)t;
            t -= p;
            f0 = rs.filter + p * TAPS;
            f1 = f0 + TAPS;
            x = rs.in + (rs.pos - TAPS / 2 + 1) * 2;
            for (k = 0; k < TAPS; k++) {
                const float c = f0[k] + t * (f1[k] - f0[k]);
                l += c * x[k * 2];
                r += c * x[k * 2 + 1];
            }
            rs.out[i * 2] = (Sint16)(l > 32767.0f ? 32767 : l < -32768.0f ? -32768 : (int)SDL_floorf(l + 0.5f));
            rs.out[i * 2 + 1] = (Sint16)(r > 32767.0f ? 32767 : r < -32768.0f ? -32768 : (int)SDL_floorf(r + 0.5f));
            rs.frac += rs.in_rate;
            while (rs.frac >= rs.out_rate) {
                rs.frac -= rs.out_rate;
                rs.pos++;
            }
        }
        web_audio_push(rs.out, n);
        wanted -= n;
    }
}

void TWILIGHT_PumpAudio(void)
{
    SDL_AudioDevice *this = the_device;
    int wanted;

    if (!this) {
        return;
    }
    wanted = web_audio_wanted();
    if (rs.on) {
        resampler_pump(this, wanted);
        return;
    }
    while (wanted > 0) {
        if (!fill_period(this)) {
            return;
        }
        web_audio_push((const int16_t *)this->work_buffer, this->spec.samples);
        wanted -= this->spec.samples;
    }
}

static int TWILIGHT_OpenDevice(SDL_AudioDevice *this, const char *devname)
{
    if (this->iscapture) {
        return SDL_SetError("Twilight: no recording");
    }
    /* 16-bit stereo at the program's rate (SDL converts other formats and channel counts to it); the page's rate is
       this driver's business (the resampler above). */
    const int page_rate = web_audio_rate();
    this->spec.format = AUDIO_S16SYS;
    this->spec.channels = 2;
    if (this->spec.freq < 4000 || this->spec.freq > 384000) {
        this->spec.freq = page_rate;
    }
    if (this->spec.samples > 2048) {
        this->spec.samples = 2048;
    }
    SDL_CalculateAudioSpec(&this->spec);
    if (resampler_init(this->spec.freq, page_rate, this->spec.samples) < 0) {
        return -1;
    }
    the_device = this;
    /* SDL calls CloseDevice only for a device with driver data: a marker (nothing to free), so that closing the
       device (SDL_CloseAudioDevice, SDL_QuitSubSystem) clears the_device before SDL frees it. */
    this->hidden = (struct SDL_PrivateAudioData *)&the_device;
    return 0;
}

static void TWILIGHT_CloseDevice(SDL_AudioDevice *this)
{
    if (the_device == this) {
        the_device = NULL;
        resampler_free();
    }
    this->hidden = NULL;
}

static void TWILIGHT_LockOrUnlockDevice(SDL_AudioDevice *this)
{
    /* One thread: the callback never runs while the program holds the lock. */
}

static SDL_bool TWILIGHT_Init(SDL_AudioDriverImpl *impl)
{
    impl->OpenDevice = TWILIGHT_OpenDevice;
    impl->CloseDevice = TWILIGHT_CloseDevice;
    impl->OnlyHasDefaultOutputDevice = SDL_TRUE;
    impl->LockDevice = impl->UnlockDevice = TWILIGHT_LockOrUnlockDevice;
    impl->ProvidesOwnCallbackThread = SDL_TRUE;
    return SDL_TRUE;
}

AudioBootStrap TWILIGHT_audio_bootstrap = {
    "twilight", "Twilight (the page's AudioWorklet)", TWILIGHT_Init, SDL_FALSE
};

#endif /* SDL_AUDIO_DRIVER_TWILIGHT */
