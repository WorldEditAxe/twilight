/*
 * al_web.c -- the OpenAL 1.1 subset RBDOOM-3-BFG's OpenAL backend uses (sound/OpenAL/), as a small software mixer.
 *
 * RBDOOM's OpenAL backend does its own spatialization in the sound world (each voice is a source relative to the
 * listener, at its position, with no roll-off; the engine sets the gain and the pitch), so the mixer only has to play
 * buffers: static ones and queues of streaming ones, each source resampled by its pitch (linear interpolation) and
 * summed into stereo, the listener's gain over all. web_al_mix() renders what the page's audio queue wants
 * (web_audio_wanted, web_audio_push: the same pull model as the vkQuake port), once per frame from the frame loop.
 * Each buffer keeps the rate it was given, and the output rate is the page's AudioContext's, asked again every frame
 * (the browser picks it: 44.1, 48 or 96 kHz), so a source advances buffer rate / output rate frames per output frame.
 * No extensions are reported, so the engine stays on plain OpenAL 1.1.
 *
 * Copyright (C) 2026 the Spark Linux website contributors. GPL-3.0-or-later, as RBDOOM-3-BFG.
 */
#include <AL/al.h>
#include <AL/alc.h>
#include <AL/alext.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "web.h"

#define MAX_QUEUE 16

typedef struct
{
	int		used;
	int		channels; /* 1 or 2 */
	int		rate;
	int		frames;
	float*	data; /* interleaved, -1..1 */
	int		refs; /* sources that hold it */
} buffer_t;

typedef struct
{
	int		used;
	ALenum	state;
	float	gain, pitch;
	int		looping;
	ALuint	queue[MAX_QUEUE]; /* the static buffer is a queue of one */
	int		queued, processed; /* processed: entries at the front that have been played */
	int		current;		   /* index in queue of the one playing */
	double	pos;			   /* frame position in the current buffer */
	int		streaming;
} source_t;

static buffer_t* buffers;
static int		 nbuffers;
static source_t* sources;
static int		 nsources;
static ALenum	 lastError;
static float	 listenerGain = 1.0f;
static int		 outRate = 48000; /* the AudioContext's rate (web_audio_rate), until the page has one */

struct ALCdevice
{
	int dummy;
};
struct ALCcontext
{
	int dummy;
};
static ALCdevice  device;
static ALCcontext context;

static void setError( ALenum e )
{
	if( lastError == AL_NO_ERROR )
	{
		lastError = e;
	}
}

static buffer_t* getBuffer( ALuint id )
{
	return ( id > 0 && (int)id <= nbuffers && buffers[id - 1].used ) ? &buffers[id - 1] : NULL;
}

static source_t* getSource( ALuint id )
{
	return ( id > 0 && (int)id <= nsources && sources[id - 1].used ) ? &sources[id - 1] : NULL;
}

/* -- context -------------------------------------------------------------------------------------------------------- */

ALCdevice* alcOpenDevice( const ALCchar* name )
{
	int rate = web_audio_rate();
	if( rate > 0 )
	{
		outRate = rate;
	}
	return &device;
}

ALCboolean alcCloseDevice( ALCdevice* d )
{
	return ALC_TRUE;
}

ALCcontext* alcCreateContext( ALCdevice* d, const ALCint* attrs )
{
	return &context;
}

ALCboolean alcMakeContextCurrent( ALCcontext* c )
{
	return ALC_TRUE;
}

void alcDestroyContext( ALCcontext* c )
{
}

ALCenum alcGetError( ALCdevice* d )
{
	return ALC_NO_ERROR;
}

const ALCchar* alcGetString( ALCdevice* d, ALCenum param )
{
	switch( param )
	{
		case ALC_DEFAULT_DEVICE_SPECIFIER:
		case ALC_DEVICE_SPECIFIER:
		case ALC_DEFAULT_ALL_DEVICES_SPECIFIER:
		case ALC_ALL_DEVICES_SPECIFIER:
			return "Web Audio\0"; /* a list: double NUL */
		case ALC_EXTENSIONS:
			return "";
		default:
			return "";
	}
}

void alcGetIntegerv( ALCdevice* d, ALCenum param, ALCsizei size, ALCint* values )
{
	if( size < 1 || !values )
	{
		return;
	}
	switch( param )
	{
		case ALC_MAJOR_VERSION:
			values[0] = 1;
			break;
		case ALC_MINOR_VERSION:
			values[0] = 1;
			break;
		case ALC_FREQUENCY:
			values[0] = outRate;
			break;
		default:
			values[0] = 0;
	}
}

ALCboolean alcIsExtensionPresent( ALCdevice* d, const ALCchar* name )
{
	return ALC_FALSE;
}

/* -- state ---------------------------------------------------------------------------------------------------------- */

ALenum alGetError( void )
{
	ALenum e = lastError;
	lastError = AL_NO_ERROR;
	return e;
}

const ALchar* alGetString( ALenum param )
{
	switch( param )
	{
		case AL_VENDOR:
			return "Spark Linux website";
		case AL_VERSION:
			return "1.1 (web mixer)";
		case AL_RENDERER:
			return "al_web.c: software mixer to Web Audio";
		case AL_EXTENSIONS:
			return "";
		default:
			return "";
	}
}

ALboolean alIsExtensionPresent( const ALchar* name )
{
	return AL_FALSE;
}

void* alGetProcAddress( const ALchar* name )
{
	return NULL;
}

ALenum alGetEnumValue( const ALchar* name )
{
	return 0;
}

void alDistanceModel( ALenum model )
{
}

void alListenerf( ALenum param, ALfloat value )
{
	if( param == AL_GAIN )
	{
		listenerGain = value;
	}
}

void alListener3f( ALenum param, ALfloat v1, ALfloat v2, ALfloat v3 )
{
}

void alListenerfv( ALenum param, const ALfloat* values )
{
}

/* -- buffers -------------------------------------------------------------------------------------------------------- */

void alGenBuffers( ALsizei n, ALuint* out )
{
	for( int i = 0; i < n; i++ )
	{
		int slot = -1;
		for( int j = 0; j < nbuffers; j++ )
		{
			if( !buffers[j].used )
			{
				slot = j;
				break;
			}
		}
		if( slot < 0 )
		{
			int grow = nbuffers ? nbuffers * 2 : 256;
			buffers = realloc( buffers, sizeof( buffer_t ) * grow );
			memset( buffers + nbuffers, 0, sizeof( buffer_t ) * ( grow - nbuffers ) );
			slot = nbuffers;
			nbuffers = grow;
		}
		memset( &buffers[slot], 0, sizeof( buffer_t ) );
		buffers[slot].used = 1;
		out[i] = slot + 1;
	}
}

void alDeleteBuffers( ALsizei n, const ALuint* ids )
{
	for( int i = 0; i < n; i++ )
	{
		buffer_t* b = getBuffer( ids[i] );
		if( b )
		{
			free( b->data );
			memset( b, 0, sizeof( *b ) );
		}
	}
}

ALboolean alIsBuffer( ALuint id )
{
	return id == 0 || getBuffer( id ) ? AL_TRUE : AL_FALSE;
}

void alBufferData( ALuint id, ALenum format, const ALvoid* data, ALsizei size, ALsizei freq )
{
	buffer_t* b = getBuffer( id );
	if( !b )
	{
		setError( AL_INVALID_NAME );
		return;
	}
	int channels, bytes;
	switch( format )
	{
		case AL_FORMAT_MONO8: channels = 1; bytes = 1; break;
		case AL_FORMAT_MONO16: channels = 1; bytes = 2; break;
		case AL_FORMAT_STEREO8: channels = 2; bytes = 1; break;
		case AL_FORMAT_STEREO16: channels = 2; bytes = 2; break;
		case AL_FORMAT_MONO_FLOAT32: channels = 1; bytes = 4; break;
		case AL_FORMAT_STEREO_FLOAT32: channels = 2; bytes = 4; break;
		default: setError( AL_INVALID_ENUM ); return;
	}
	if( freq <= 0 || size < 0 )
	{
		/* as OpenAL: no rate is guessed (a wrong one would play every sound of the buffer off pitch) */
		setError( AL_INVALID_VALUE );
		return;
	}
	int frames = size / ( channels * bytes );
	float* f = malloc( sizeof( float ) * ( frames * channels + 1 ) );
	int n = frames * channels;
	if( bytes == 1 )
	{
		const unsigned char* s = data;
		for( int i = 0; i < n; i++ )
		{
			f[i] = ( s[i] - 128 ) / 128.0f;
		}
	}
	else if( bytes == 2 )
	{
		const short* s = data;
		for( int i = 0; i < n; i++ )
		{
			f[i] = s[i] / 32768.0f;
		}
	}
	else
	{
		memcpy( f, data, sizeof( float ) * n );
	}
	free( b->data );
	b->data = f;
	b->channels = channels;
	b->rate = freq;
	b->frames = frames;
}

void alGetBufferi( ALuint id, ALenum param, ALint* value )
{
	buffer_t* b = getBuffer( id );
	if( !b )
	{
		setError( AL_INVALID_NAME );
		return;
	}
	switch( param )
	{
		case AL_FREQUENCY: *value = b->rate; break;
		case AL_CHANNELS: *value = b->channels; break;
		case AL_BITS: *value = 16; break;
		case AL_SIZE: *value = b->frames * b->channels * 2; break;
		default: setError( AL_INVALID_ENUM );
	}
}

void alBufferSamplesSOFT( ALuint buffer, ALuint samplerate, ALenum internalformat, ALsizei samples, ALenum channels, ALenum type, const ALvoid* data )
{
	setError( AL_INVALID_OPERATION );
}

ALboolean alIsBufferFormatSupportedSOFT( ALenum format )
{
	return AL_FALSE;
}

/* -- sources -------------------------------------------------------------------------------------------------------- */

void alGenSources( ALsizei n, ALuint* out )
{
	for( int i = 0; i < n; i++ )
	{
		int slot = -1;
		for( int j = 0; j < nsources; j++ )
		{
			if( !sources[j].used )
			{
				slot = j;
				break;
			}
		}
		if( slot < 0 )
		{
			int grow = nsources ? nsources * 2 : 64;
			sources = realloc( sources, sizeof( source_t ) * grow );
			memset( sources + nsources, 0, sizeof( source_t ) * ( grow - nsources ) );
			slot = nsources;
			nsources = grow;
		}
		source_t* s = &sources[slot];
		memset( s, 0, sizeof( *s ) );
		s->used = 1;
		s->state = AL_INITIAL;
		s->gain = 1.0f;
		s->pitch = 1.0f;
		out[i] = slot + 1;
	}
}

void alDeleteSources( ALsizei n, const ALuint* ids )
{
	for( int i = 0; i < n; i++ )
	{
		source_t* s = getSource( ids[i] );
		if( s )
		{
			memset( s, 0, sizeof( *s ) );
		}
	}
}

ALboolean alIsSource( ALuint id )
{
	return getSource( id ) ? AL_TRUE : AL_FALSE;
}

void alSourcef( ALuint id, ALenum param, ALfloat value )
{
	source_t* s = getSource( id );
	if( !s )
	{
		setError( AL_INVALID_NAME );
		return;
	}
	switch( param )
	{
		case AL_GAIN: s->gain = value; break;
		case AL_PITCH: s->pitch = value > 0.0f ? value : 1.0f; break;
		default: break; /* roll-off, distances, offsets: not used by the engine's backend */
	}
}

void alSource3f( ALuint id, ALenum param, ALfloat v1, ALfloat v2, ALfloat v3 )
{
}

void alSourcefv( ALuint id, ALenum param, const ALfloat* values )
{
}

void alSource3i( ALuint id, ALenum param, ALint v1, ALint v2, ALint v3 )
{
}

static void clearQueue( source_t* s )
{
	s->queued = s->processed = s->current = 0;
	s->pos = 0;
}

void alSourcei( ALuint id, ALenum param, ALint value )
{
	source_t* s = getSource( id );
	if( !s )
	{
		setError( AL_INVALID_NAME );
		return;
	}
	switch( param )
	{
		case AL_LOOPING:
			s->looping = value != 0;
			break;
		case AL_BUFFER:
			clearQueue( s );
			s->streaming = 0;
			if( value )
			{
				s->queue[0] = value;
				s->queued = 1;
			}
			break;
		case AL_GAIN:
			s->gain = (float)value;
			break;
		default:
			break;
	}
}

void alGetSourcei( ALuint id, ALenum param, ALint* value )
{
	source_t* s = getSource( id );
	if( !s )
	{
		setError( AL_INVALID_NAME );
		return;
	}
	switch( param )
	{
		case AL_SOURCE_STATE: *value = s->state; break;
		case AL_BUFFERS_QUEUED: *value = s->queued; break;
		case AL_BUFFERS_PROCESSED: *value = s->streaming ? s->processed : 0; break;
		case AL_LOOPING: *value = s->looping; break;
		case AL_BUFFER: *value = s->queued ? (ALint)s->queue[s->current < s->queued ? s->current : 0] : 0; break;
		default: *value = 0;
	}
}

void alGetSourcef( ALuint id, ALenum param, ALfloat* value )
{
	source_t* s = getSource( id );
	if( !s )
	{
		setError( AL_INVALID_NAME );
		return;
	}
	switch( param )
	{
		case AL_GAIN: *value = s->gain; break;
		case AL_PITCH: *value = s->pitch; break;
		default: *value = 0;
	}
}

void alSourcePlay( ALuint id )
{
	source_t* s = getSource( id );
	if( !s )
	{
		return;
	}
	if( s->state != AL_PAUSED )
	{
		/* a stopped static source starts over; a streaming one goes on with what is queued */
		if( !s->streaming )
		{
			s->current = 0;
			s->processed = 0;
		}
		s->pos = 0;
	}
	s->state = AL_PLAYING;
}

void alSourceStop( ALuint id )
{
	source_t* s = getSource( id );
	if( s )
	{
		s->state = AL_STOPPED;
		s->processed = s->queued;
	}
}

void alSourceRewind( ALuint id )
{
	source_t* s = getSource( id );
	if( s )
	{
		s->state = AL_INITIAL;
		s->current = 0;
		s->processed = 0;
		s->pos = 0;
	}
}

void alSourcePause( ALuint id )
{
	source_t* s = getSource( id );
	if( s && s->state == AL_PLAYING )
	{
		s->state = AL_PAUSED;
	}
}

void alSourceQueueBuffers( ALuint id, ALsizei nb, const ALuint* ids )
{
	source_t* s = getSource( id );
	if( !s )
	{
		setError( AL_INVALID_NAME );
		return;
	}
	if( !s->streaming )
	{
		clearQueue( s );
		s->streaming = 1;
	}
	for( int i = 0; i < nb && s->queued < MAX_QUEUE; i++ )
	{
		s->queue[s->queued++] = ids[i];
	}
}

void alSourceUnqueueBuffers( ALuint id, ALsizei nb, ALuint* ids )
{
	source_t* s = getSource( id );
	if( !s )
	{
		setError( AL_INVALID_NAME );
		return;
	}
	if( nb > s->processed )
	{
		setError( AL_INVALID_VALUE );
		nb = s->processed;
	}
	for( int i = 0; i < nb; i++ )
	{
		ids[i] = s->queue[i];
	}
	memmove( s->queue, s->queue + nb, sizeof( ALuint ) * ( s->queued - nb ) );
	s->queued -= nb;
	s->processed -= nb;
	s->current -= nb;
	if( s->current < 0 )
	{
		s->current = 0;
	}
}

/* -- mixing --------------------------------------------------------------------------------------------------------- */

static void mixSource( source_t* s, float* out, int frames )
{
	for( int i = 0; i < frames; i++ )
	{
		if( s->current >= s->queued )
		{
			s->state = AL_STOPPED;
			return;
		}
		buffer_t* b = getBuffer( s->queue[s->current] );
		if( !b || !b->frames )
		{
			/* an empty buffer is played at once */
			s->current++;
			s->processed = s->current;
			s->pos = 0;
			continue;
		}
		int	  i0 = (int)s->pos;
		float t = (float)( s->pos - i0 );
		int	  i1 = i0 + 1 < b->frames ? i0 + 1 : ( s->looping && !s->streaming ? 0 : i0 );
		float l, r;
		if( b->channels == 1 )
		{
			l = r = b->data[i0] + ( b->data[i1] - b->data[i0] ) * t;
		}
		else
		{
			l = b->data[i0 * 2] + ( b->data[i1 * 2] - b->data[i0 * 2] ) * t;
			r = b->data[i0 * 2 + 1] + ( b->data[i1 * 2 + 1] - b->data[i0 * 2 + 1] ) * t;
		}
		out[i * 2] += l * s->gain;
		out[i * 2 + 1] += r * s->gain;
		s->pos += s->pitch * b->rate / outRate;
		if( s->pos >= b->frames )
		{
			s->pos -= b->frames;
			if( s->looping && !s->streaming )
			{
				continue;
			}
			s->current++;
			s->processed = s->current;
			if( s->current >= s->queued )
			{
				if( s->looping && s->queued )
				{
					s->current = 0;
					s->processed = 0;
				}
				else
				{
					s->state = AL_STOPPED;
					return;
				}
			}
		}
	}
}

/* Renders what the page's audio queue wants (called once per frame). */
void web_al_mix( void )
{
	static float* mix;
	static short* pcm;
	static int	  capacity;
	int			  rate = web_audio_rate();
	if( rate > 0 )
	{
		outRate = rate;
	}
	int frames = web_audio_wanted();
	if( frames <= 0 )
	{
		return;
	}
	if( frames > capacity )
	{
		capacity = frames;
		mix = realloc( mix, sizeof( float ) * 2 * capacity );
		pcm = realloc( pcm, sizeof( short ) * 2 * capacity );
	}
	memset( mix, 0, sizeof( float ) * 2 * frames );
	for( int i = 0; i < nsources; i++ )
	{
		if( sources[i].used && sources[i].state == AL_PLAYING )
		{
			mixSource( &sources[i], mix, frames );
		}
	}
	for( int i = 0; i < frames * 2; i++ )
	{
		float v = mix[i] * listenerGain;
		/* a soft knee instead of hard clipping when many voices add up */
		if( v > 0.8f )
		{
			v = 0.8f + 0.2f * tanhf( ( v - 0.8f ) * 5.0f );
		}
		else if( v < -0.8f )
		{
			v = -0.8f + 0.2f * tanhf( ( v + 0.8f ) * 5.0f );
		}
		pcm[i] = (short)( v * 32767.0f );
	}
	web_audio_push( pcm, frames, outRate );
}
