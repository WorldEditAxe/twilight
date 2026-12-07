/*
 * SDL_twilighttimer.c -- SDL2's clock for a program running in a web page on Twilight: the page's performance.now()
 * (web_now_ms), and SDL_Delay as a timer on the page that suspends the program (web_sleep_ms), so that a program
 * waiting for its next tic leaves the page running instead of spinning.
 *
 * GPL-2.0-or-later.
 */
#include "../../SDL_internal.h"

#ifdef SDL_TIMER_TWILIGHT

#include "SDL_timer.h"
#include "web.h"

static SDL_bool ticks_started = SDL_FALSE;
static double start_ms;

void SDL_TicksInit(void)
{
    if (ticks_started) {
        return;
    }
    ticks_started = SDL_TRUE;
    start_ms = web_now_ms();
}

void SDL_TicksQuit(void)
{
    ticks_started = SDL_FALSE;
}

Uint64 SDL_GetTicks64(void)
{
    if (!ticks_started) {
        SDL_TicksInit();
    }
    return (Uint64)(web_now_ms() - start_ms);
}

/* Microseconds. */
Uint64 SDL_GetPerformanceCounter(void)
{
    return (Uint64)(web_now_ms() * 1000.0);
}

Uint64 SDL_GetPerformanceFrequency(void)
{
    return 1000000;
}

void SDL_Delay(Uint32 ms)
{
    web_sleep_ms((int)ms);
}

#endif /* SDL_TIMER_TWILIGHT */
