/*
 * web_vkimp.cpp -- the window of the browser build (replaces sys/sdl/sdl_vkimp.cpp).
 *
 * The window is the page's canvas: its surface comes from VK_TWILIGHT_canvas_surface (vkCreateCanvasSurfaceTWILIGHT,
 * canvas 0, which the page binds to the demo's canvas), and its size is the canvas's drawing buffer, which the page sets
 * (a fixed fraction of the canvas's CSS size times the device pixel ratio) and reports as WEB_EV_RESIZE; the renderer
 * then resizes its swapchain (RenderBackend_NVRHI.cpp calls DeviceManager::UpdateWindowSize each frame). There is no
 * fullscreen mode switch: the page can make the canvas's element fullscreen itself.
 *
 * Copyright (C) 2026 the Spark Linux website contributors. GPL-3.0-or-later, as RBDOOM-3-BFG.
 */
#include "precompiled.h"
#include <vector>
#include "renderer/RenderCommon.h"
#include "sys/sdl/sdl_local.h"
#include <sys/DeviceManager.h>
extern "C" {
#include "vk_twilight.h"
}
#include "web.h"

extern DeviceManager* deviceManager;

idCVar in_nograb( "in_nograb", "0", CVAR_SYSTEM | CVAR_NOCHEAT, "prevents input grabbing" );

static bool windowCreated = false;

// The instance extensions a canvas surface needs (DeviceManager_VK::createInstance asks for them).
std::vector<const char*> get_required_extensions()
{
	return { VK_KHR_SURFACE_EXTENSION_NAME, VK_TWILIGHT_CANVAS_SURFACE_EXTENSION_NAME };
}

VkResult DeviceManager::CreateSDLWindowSurface( VkInstance instance, VkSurfaceKHR* surface )
{
	VkCanvasSurfaceCreateInfoTWILIGHT info = {};
	info.sType = VK_STRUCTURE_TYPE_CANVAS_SURFACE_CREATE_INFO_TWILIGHT;
	info.canvas = 0;
	VkResult res = vkCreateCanvasSurfaceTWILIGHT( instance, &info, nullptr, surface );
	if( res != VK_SUCCESS )
	{
		common->Warning( "vkCreateCanvasSurfaceTWILIGHT failed: %d", res );
	}
	return res;
}

bool DeviceManager::CreateWindowDeviceAndSwapChain( const glimpParms_t& parms, const char* windowTitle )
{
	m_DeviceParams.backBufferWidth = parms.width;
	m_DeviceParams.backBufferHeight = parms.height;
	m_DeviceParams.backBufferSampleCount = parms.multiSamples;
	m_DeviceParams.vsyncEnabled = m_RequestedVSync;
	return CreateDeviceAndSwapChain();
}

void DeviceManager::UpdateWindowSize( const glimpParms_t& parms )
{
	m_windowVisible = true;

	if( int( m_DeviceParams.backBufferWidth ) != parms.width ||
			int( m_DeviceParams.backBufferHeight ) != parms.height ||
#if ID_MSAA
			int( m_DeviceParams.backBufferSampleCount ) != parms.multiSamples ||
#endif
			( m_DeviceParams.vsyncEnabled != m_RequestedVSync && GetGraphicsAPI() == nvrhi::GraphicsAPI::VULKAN ) )
	{
		BackBufferResizing();

		m_DeviceParams.backBufferWidth = parms.width;
		m_DeviceParams.backBufferHeight = parms.height;
		m_DeviceParams.backBufferSampleCount = parms.multiSamples;
		m_DeviceParams.vsyncEnabled = m_RequestedVSync;

		ResizeSwapChain();
		deviceManager->GetWindowDimensions( glConfig.nativeScreenWidth, glConfig.nativeScreenHeight );
		BackBufferResized();
	}
	else
	{
		m_DeviceParams.vsyncEnabled = m_RequestedVSync;
	}
}

void DeviceManager::Shutdown()
{
	DestroyDeviceAndSwapChain();
}

void VKimp_PreInit()
{
}

bool VKimp_Init( glimpParms_t parms )
{
	common->Printf( "Initializing Vulkan subsystem (Twilight, canvas surface)\n" );

	// the window is the canvas, whatever size r_windowWidth / r_windowHeight ask for
	int w = 0, h = 0;
	web_canvas_size( &w, &h );
	if( w > 0 && h > 0 )
	{
		parms.width = w;
		parms.height = h;
	}
	parms.fullScreen = 0;

	if( !deviceManager->CreateWindowDeviceAndSwapChain( parms, GAME_NAME ) )
	{
		common->Warning( "Couldn't initialize Vulkan on the canvas" );
		VKimp_Shutdown( false );
		return false;
	}
	windowCreated = true;

	deviceManager->GetWindowDimensions( glConfig.nativeScreenWidth, glConfig.nativeScreenHeight );
	glConfig.isFullscreen = 0;
	glConfig.displayFrequency = 60;
	glConfig.multisamples = parms.multiSamples;
	glConfig.pixelAspect = 1.0f;
	return true;
}

bool VKimp_SetScreenParms( glimpParms_t parms )
{
	int w = 0, h = 0;
	web_canvas_size( &w, &h );
	glConfig.isFullscreen = 0;
	glConfig.nativeScreenWidth = w;
	glConfig.nativeScreenHeight = h;
	glConfig.displayFrequency = 60;
	glConfig.multisamples = parms.multiSamples;
	return true;
}

void VKimp_Shutdown( bool shutdownSDL )
{
	common->Printf( "Shutting down Vulkan subsystem\n" );
	if( deviceManager )
	{
		deviceManager->Shutdown();
	}
	windowCreated = false;
}

void VKimp_SetGamma( unsigned short red[256], unsigned short green[256], unsigned short blue[256] )
{
}

// The game wants mouse look (relative motion) while it runs and the cursor in menus; the page locks the pointer at the
// next click on the canvas when asked to (a browser only allows that in a user gesture).
void VKimp_GrabInput( int flags )
{
	bool grab = ( flags & GRAB_ENABLE ) != 0;
	if( in_nograb.GetBool() )
	{
		grab = false;
	}
	web_relative_mouse( grab ? 1 : 0 );
}

void DumpAllDisplayDevices()
{
}

// One "display": the canvas, at its current size.
bool R_GetModeListForDisplay( const int requestedDisplayNum, idList<vidMode_t>& modeList )
{
	modeList.Clear();
	if( requestedDisplayNum != 0 )
	{
		return false;
	}
	int w = 0, h = 0;
	web_canvas_size( &w, &h );
	modeList.Append( vidMode_t( w, h, 60 ) );
	return true;
}
