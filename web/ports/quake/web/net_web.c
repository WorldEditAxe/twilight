/*
 * net_web.c -- the network drivers of the web build, in place of net_bsd.c: the loopback driver only (single player;
 * a page has no UDP sockets).
 *
 * Copyright (C) 1996-2001 Id Software, Inc.
 * Copyright (C) 2026 the Spark Linux website contributors.
 * GPL-2.0-or-later, as vkQuake.
 */
#include "q_stdinc.h"
#include "arch_def.h"
#include "net_sys.h"
#include "quakedef.h"
#include "net_defs.h"
#include "net_loop.h"

net_driver_t net_drivers[] = {
	{"Loopback", false, Loop_Init, Loop_Listen, Loop_QueryAddresses, Loop_SearchForHosts, Loop_Connect, Loop_CheckNewConnections, Loop_GetAnyMessage,
	 Loop_GetMessage, Loop_SendMessage, Loop_SendUnreliableMessage, Loop_CanSendMessage, Loop_CanSendUnreliableMessage, Loop_Close, Loop_Shutdown}};

const int net_numdrivers = countof (net_drivers);

net_landriver_t net_landrivers[1];
const int		net_numlandrivers = 0;
