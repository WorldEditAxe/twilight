/* The subset of OpenAL 1.1's context API that RBDOOM-3-BFG uses, implemented by al_web.c (one device, one context). */
#ifndef AL_ALC_H
#define AL_ALC_H
#ifdef __cplusplus
extern "C" {
#endif

typedef struct ALCdevice ALCdevice;
typedef struct ALCcontext ALCcontext;
typedef char ALCboolean;
typedef char ALCchar;
typedef int ALCint;
typedef int ALCsizei;
typedef int ALCenum;
typedef void ALCvoid;

#define ALC_FALSE 0
#define ALC_TRUE 1
#define ALC_NO_ERROR 0
#define ALC_INVALID_DEVICE 0xA001
#define ALC_INVALID_CONTEXT 0xA002
#define ALC_INVALID_ENUM 0xA003
#define ALC_INVALID_VALUE 0xA004
#define ALC_OUT_OF_MEMORY 0xA005
#define ALC_MAJOR_VERSION 0x1000
#define ALC_MINOR_VERSION 0x1001
#define ALC_DEFAULT_DEVICE_SPECIFIER 0x1004
#define ALC_DEVICE_SPECIFIER 0x1005
#define ALC_EXTENSIONS 0x1006
#define ALC_FREQUENCY 0x1007
#define ALC_REFRESH 0x1008
#define ALC_SYNC 0x1009
#define ALC_CAPTURE_DEVICE_SPECIFIER 0x310
#define ALC_CAPTURE_DEFAULT_DEVICE_SPECIFIER 0x311
#define ALC_DEFAULT_ALL_DEVICES_SPECIFIER 0x1012
#define ALC_ALL_DEVICES_SPECIFIER 0x1013

ALCdevice* alcOpenDevice(const ALCchar* name);
ALCboolean alcCloseDevice(ALCdevice* device);
ALCcontext* alcCreateContext(ALCdevice* device, const ALCint* attrs);
ALCboolean alcMakeContextCurrent(ALCcontext* context);
void alcDestroyContext(ALCcontext* context);
ALCenum alcGetError(ALCdevice* device);
const ALCchar* alcGetString(ALCdevice* device, ALCenum param);
void alcGetIntegerv(ALCdevice* device, ALCenum param, ALCsizei size, ALCint* values);
ALCboolean alcIsExtensionPresent(ALCdevice* device, const ALCchar* name);

#ifdef __cplusplus
}
#endif
#endif
