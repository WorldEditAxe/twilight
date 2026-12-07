/* sdl_mixer_stub.c: a silent libSDL2_mixer-2.0.so.0 for the benchmark.
 *
 * Red Eclipse 2.0.0 (built in 2019) links libSDL2_mixer-2.0.so.0, which this workstation does not have, and the benchmark runs
 * without audio anyway (SDL_AUDIODRIVER=dummy would still decode and mix). Every function the game imports is here and reports
 * "no audio device" (Mix_OpenAudio fails; the game then runs with sound off, which is also what -s0 / nosound does).
 * Build: cc -O2 -shared -fPIC -Wl,-soname,libSDL2_mixer-2.0.so.0 -o libSDL2_mixer-2.0.so.0 sdl_mixer_stub.c
 */
#include <stddef.h>
#include <stdint.h>

typedef void *P;
int Mix_OpenAudio(int f, uint16_t fmt, int ch, int chunk) { (void)f; (void)fmt; (void)ch; (void)chunk; return -1; }
void Mix_CloseAudio(void) {}
int Mix_AllocateChannels(int n) { (void)n; return 0; }
int Mix_FadeInMusic(P m, int loops, int ms) { (void)m; (void)loops; (void)ms; return -1; }
int Mix_FadeOutMusic(int ms) { (void)ms; return 0; }
void Mix_FreeChunk(P c) { (void)c; }
void Mix_FreeMusic(P m) { (void)m; }
int Mix_HaltChannel(int ch) { (void)ch; return 0; }
int Mix_HaltMusic(void) { return 0; }
P Mix_LoadMUS(const char *file) { (void)file; return NULL; }
P Mix_LoadMUSType_RW(P rw, int type, int freesrc) { (void)rw; (void)type; (void)freesrc; return NULL; }
P Mix_LoadWAV_RW(P rw, int freesrc) { (void)rw; (void)freesrc; return NULL; }
void Mix_Pause(int ch) { (void)ch; }
int Mix_Paused(int ch) { (void)ch; return 0; }
int Mix_PlayChannelTimed(int ch, P chunk, int loops, int ticks) { (void)ch; (void)chunk; (void)loops; (void)ticks; return -1; }
int Mix_Playing(int ch) { (void)ch; return 0; }
int Mix_PlayingMusic(void) { return 0; }
int Mix_PlayMusic(P m, int loops) { (void)m; (void)loops; return -1; }
int Mix_QuerySpec(int *f, uint16_t *fmt, int *ch) { (void)f; (void)fmt; (void)ch; return 0; }
void Mix_Resume(int ch) { (void)ch; }
int Mix_SetPanning(int ch, uint8_t l, uint8_t r) { (void)ch; (void)l; (void)r; return 1; }
void Mix_SetPostMix(P fn, P arg) { (void)fn; (void)arg; }
int Mix_Volume(int ch, int v) { (void)ch; (void)v; return 0; }
int Mix_VolumeMusic(int v) { (void)v; return 0; }
