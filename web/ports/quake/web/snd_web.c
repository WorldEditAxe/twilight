/*
 * snd_web.c -- the sound "DMA" on a browser page, in place of snd_sdl.c / snd_sdl3.c.
 *
 * Quake mixes ahead into a ring buffer and a device consumes it at samplepos (snd_sdl3.c: SDL's audio callback pulls
 * from the ring). Here the page's AudioWorklet plays a queue of samples on the audio thread; once per frame, when the
 * mixer asks where the device is (SNDDMA_GetDMAPos), the frames the page wants to keep its queue about 60 ms long are
 * taken from the ring at samplepos and posted to it, which is what SDL's callback does, but from the frame loop.
 *
 * Copyright (C) 1996-2001 Id Software, Inc.
 * Copyright (C) 2005-2012 O.Sezer and others (snd_sdl.c)
 * Copyright (C) 2026 the Spark Linux website contributors.
 * GPL-2.0-or-later, as vkQuake.
 */
#include "quakedef.h"
#include "web.h"

#define MAX_PULL_FRAMES 8192

static int buffersize; /* bytes */

qboolean SNDDMA_Init (dma_t *dma)
{
	const int rate = web_audio_rate ();
	if (rate <= 0)
	{
		Con_Printf ("No audio on this page\n");
		return false;
	}

	memset ((void *)dma, 0, sizeof (dma_t));
	shm = dma;
	shm->samplebits = 16;
	shm->signed8 = 0;
	shm->speed = rate;
	shm->channels = 2;
	/* about a fifth of a second: more than the mixer's lead (snd_mixahead 0.1 s) and a slow frame */
	shm->samples = Q_nextPow2 ((shm->channels * shm->speed) / 5);
	shm->samplepos = 0;
	shm->submission_chunk = 1;
	buffersize = shm->samples * (shm->samplebits / 8);
	shm->buffer = (unsigned char *)Mem_Alloc (buffersize);
	if (!shm->buffer)
	{
		shm = NULL;
		Con_Printf ("Failed allocating memory for web audio\n");
		return false;
	}
	Con_Printf ("Web audio: %d Hz, %d channels, %d bytes buffer (AudioWorklet)\n", shm->speed, shm->channels, buffersize);
	return true;
}

/* The device's turn: what it wants now goes to the page, and samplepos moves past it. */
int SNDDMA_GetDMAPos (void)
{
	if (!shm)
		return 0;
	int frames = web_audio_wanted ();
	if (frames > MAX_PULL_FRAMES)
		frames = MAX_PULL_FRAMES;
	while (frames > 0)
	{
		const int ring_frames = shm->samples / shm->channels;
		int		  at = shm->samplepos / shm->channels;
		int		  n = q_min (frames, ring_frames - at);
		web_audio_push ((const int16_t *)shm->buffer + at * shm->channels, n);
		frames -= n;
		shm->samplepos = ((at + n) % ring_frames) * shm->channels;
	}
	return shm->samplepos;
}

void SNDDMA_Shutdown (void)
{
	if (shm)
	{
		if (shm->buffer)
			Mem_Free (shm->buffer);
		shm->buffer = NULL;
		shm = NULL;
	}
}

void SNDDMA_LockBuffer (void) {}
void SNDDMA_Submit (void) {}
void SNDDMA_BlockSound (void) {}
void SNDDMA_UnblockSound (void) {}
