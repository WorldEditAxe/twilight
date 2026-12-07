/*
 * net_web.c -- the network layer of the web build, in place of qcommon/net_ip.c: UDP through a WISP proxy.
 *
 * A web page has no UDP sockets. The page (src/lib/demos/twilight/ioq3/wisp.ts) keeps a WebSocket to a WISP server
 * (chosen by the router at wisp.q13x.com) and opens one WISP UDP stream per remote address, each carrying real
 * datagrams: the master server's list, the server pings and a game all go out and come back as on the desktop, only
 * through the proxy. Names are resolved by a DNS query sent the same way (to 1.1.1.1:53 through the proxy). The local
 * server and its client still talk through net_chan.c's loopback queues, and bots are NA_BOT: without the proxy (the
 * router unreachable), everything but the internet works. IPv4 only (net_enabled 1); no LAN broadcast and no listening
 * server (nothing can reach the page from outside).
 *
 * The address functions are net_ip.c's, without the socket address conversions.
 *
 * Copyright (C) 1999-2005 Id Software, Inc.
 * Copyright (C) 2026 the Spark Linux website contributors.
 * GPL-2.0-or-later, as ioquake3.
 */
#include "q_shared.h"
#include "qcommon.h"

#include <SDL.h>

#define WISP_IMPORT(name) __attribute__((import_module("wisp"), import_name(#name)))
/* Resolves a host name to an IPv4 address (suspends the program while the DNS answer comes): 1 when found. */
WISP_IMPORT(resolve) int wisp_resolve(const char *host, byte ip[4]);
/* Sends a datagram to ip:port (port in host order), on that address's UDP stream (opened on first use). */
WISP_IMPORT(send) void wisp_send(const byte ip[4], int port, const void *data, int len);
/* The next datagram received on any stream: its length (0 when none), its source in ip and *port. */
WISP_IMPORT(recv) int wisp_recv(byte ip[4], int *port, void *buf, int max);

#define NET_MULTICAST_IP6 "ff04::696f:7175:616b:6533" /* as net_ip.c */

cvar_t *net_enabled;

static cvar_t *net_socksEnabled;
static cvar_t *net_socksServer;
static cvar_t *net_socksPort;
static cvar_t *net_socksUsername;
static cvar_t *net_socksPassword;
static cvar_t *net_ip;
static cvar_t *net_ip6;
static cvar_t *net_port;
static cvar_t *net_port6;
static cvar_t *net_mcast6addr;
static cvar_t *net_mcast6iface;
static cvar_t *net_dropsim;

/* A dotted IPv4 address, as inet_pton. */
static qboolean ParseIPv4(const char *s, byte ip[4])
{
	int i, v;
	for (i = 0; i < 4; i++) {
		if (*s < '0' || *s > '9')
			return qfalse;
		for (v = 0; *s >= '0' && *s <= '9'; s++) {
			v = v * 10 + (*s - '0');
			if (v > 255)
				return qfalse;
		}
		ip[i] = (byte)v;
		if (i < 3 && *s++ != '.')
			return qfalse;
	}
	return *s == 0;
}

/* net_chan.c's NET_StringToAdr handles "localhost" and the port before calling this. */
qboolean Sys_StringToAdr(const char *s, netadr_t *a, netadrtype_t family)
{
	byte ip[4];

	if (family == NA_IP6)
		return qfalse;
	if (!ParseIPv4(s, ip) && !wisp_resolve(s, ip)) {
		Com_Printf("Sys_StringToAdr: Error resolving %s\n", s);
		return qfalse;
	}
	Com_Memset(a, 0, sizeof(*a));
	a->type = NA_IP;
	Com_Memcpy(a->ip, ip, 4);
	return qtrue;
}

qboolean NET_CompareBaseAdrMask(netadr_t a, netadr_t b, int netmask)
{
	byte cmpmask, *addra, *addrb;
	int curbyte;

	if (a.type != b.type)
		return qfalse;

	if (a.type == NA_LOOPBACK)
		return qtrue;

	if (a.type == NA_IP) {
		addra = (byte *)&a.ip;
		addrb = (byte *)&b.ip;
		if (netmask < 0 || netmask > 32)
			netmask = 32;
	} else if (a.type == NA_IP6) {
		addra = (byte *)&a.ip6;
		addrb = (byte *)&b.ip6;
		if (netmask < 0 || netmask > 128)
			netmask = 128;
	} else {
		Com_Printf("NET_CompareBaseAdr: bad address type\n");
		return qfalse;
	}

	curbyte = netmask >> 3;
	if (curbyte && memcmp(addra, addrb, curbyte))
		return qfalse;

	netmask &= 0x07;
	if (netmask) {
		cmpmask = (1 << netmask) - 1;
		cmpmask <<= 8 - netmask;
		if ((addra[curbyte] & cmpmask) == (addrb[curbyte] & cmpmask))
			return qtrue;
	} else
		return qtrue;

	return qfalse;
}

qboolean NET_CompareBaseAdr(netadr_t a, netadr_t b)
{
	return NET_CompareBaseAdrMask(a, b, -1);
}

const char *NET_AdrToString(netadr_t a)
{
	static char s[NET_ADDRSTRMAXLEN];

	if (a.type == NA_LOOPBACK)
		Com_sprintf(s, sizeof(s), "loopback");
	else if (a.type == NA_BOT)
		Com_sprintf(s, sizeof(s), "bot");
	else if (a.type == NA_IP)
		Com_sprintf(s, sizeof(s), "%d.%d.%d.%d", a.ip[0], a.ip[1], a.ip[2], a.ip[3]);
	else if (a.type == NA_IP6) {
		int i, n = 0;
		for (i = 0; i < 16; i += 2)
			n += Com_sprintf(s + n, sizeof(s) - n, "%s%x", i ? ":" : "", (a.ip6[i] << 8) | a.ip6[i + 1]);
	} else
		s[0] = 0;

	return s;
}

const char *NET_AdrToStringwPort(netadr_t a)
{
	static char s[NET_ADDRSTRMAXLEN];
	unsigned short port = (unsigned short)BigShort(a.port);

	if (a.type == NA_LOOPBACK)
		Com_sprintf(s, sizeof(s), "loopback");
	else if (a.type == NA_BOT)
		Com_sprintf(s, sizeof(s), "bot");
	else if (a.type == NA_IP)
		Com_sprintf(s, sizeof(s), "%s:%hu", NET_AdrToString(a), port);
	else if (a.type == NA_IP6)
		Com_sprintf(s, sizeof(s), "[%s]:%hu", NET_AdrToString(a), port);
	else
		s[0] = 0;

	return s;
}

qboolean NET_CompareAdr(netadr_t a, netadr_t b)
{
	if (!NET_CompareBaseAdr(a, b))
		return qfalse;

	if (a.type == NA_IP || a.type == NA_IP6)
		return a.port == b.port ? qtrue : qfalse;

	return qtrue;
}

qboolean NET_IsLocalAddress(netadr_t adr)
{
	return adr.type == NA_LOOPBACK;
}

/* Loopback packets never come here; IPv6 and broadcasts have no way out of the page. */
void Sys_SendPacket(int length, const void *data, netadr_t to)
{
	if (to.type != NA_IP || !(net_enabled->integer & NET_ENABLEV4))
		return;
	wisp_send(to.ip, (unsigned short)BigShort(to.port), data, length);
}

/* As net_ip.c (RFC 1918 and loopback; the page has no interfaces of its own to compare with). */
qboolean Sys_IsLANAddress(netadr_t adr)
{
	if (adr.type == NA_LOOPBACK)
		return qtrue;
	if (adr.type == NA_IP) {
		if (adr.ip[0] == 10)
			return qtrue;
		if (adr.ip[0] == 172 && (adr.ip[1] & 0xf0) == 16)
			return qtrue;
		if (adr.ip[0] == 192 && adr.ip[1] == 168)
			return qtrue;
		if (adr.ip[0] == 127)
			return qtrue;
	}
	return qfalse;
}

void Sys_ShowIP(void)
{
	Com_Printf("No network interfaces in a web page: UDP goes through the page's WISP proxy.\n");
}

void NET_JoinMulticast6(void)
{
}

void NET_LeaveMulticast6(void)
{
}

/* The cvars of net_ip.c's NET_GetCvars, with the same defaults and flags. */
static void NET_GetCvars(void)
{
	net_enabled = Cvar_Get("net_enabled", "1", CVAR_LATCH | CVAR_ARCHIVE);
	Cvar_SetDescription(net_enabled, "Networking: 1 IPv4 through the page's WISP proxy, 0 off (IPv6 is not available in a web page)");
	net_ip = Cvar_Get("net_ip", "0.0.0.0", CVAR_LATCH);
	net_ip6 = Cvar_Get("net_ip6", "::", CVAR_LATCH);
	net_port = Cvar_Get("net_port", va("%i", PORT_SERVER), CVAR_LATCH);
	net_port6 = Cvar_Get("net_port6", va("%i", PORT_SERVER), CVAR_LATCH);
	net_mcast6addr = Cvar_Get("net_mcast6addr", NET_MULTICAST_IP6, CVAR_LATCH | CVAR_ARCHIVE);
	net_mcast6iface = Cvar_Get("net_mcast6iface", "0", CVAR_LATCH | CVAR_ARCHIVE);
	net_socksEnabled = Cvar_Get("net_socksEnabled", "0", CVAR_LATCH | CVAR_ARCHIVE);
	net_socksServer = Cvar_Get("net_socksServer", "", CVAR_LATCH | CVAR_ARCHIVE);
	net_socksPort = Cvar_Get("net_socksPort", "1080", CVAR_LATCH | CVAR_ARCHIVE);
	net_socksUsername = Cvar_Get("net_socksUsername", "", CVAR_LATCH | CVAR_ARCHIVE);
	net_socksPassword = Cvar_Get("net_socksPassword", "", CVAR_LATCH | CVAR_ARCHIVE);
	net_dropsim = Cvar_Get("net_dropsim", "", CVAR_TEMP);
}

void NET_Config(qboolean enableNetworking)
{
	NET_GetCvars();
}

void NET_Init(void)
{
	NET_Config(qtrue);
	Cmd_AddCommand("net_restart", NET_Restart_f);
}

void NET_Shutdown(void)
{
}

/* What net_ip.c's NET_Event does with each packet select() found. */
static void NET_Event(void)
{
	static byte bufData[MAX_MSGLEN + 1];
	netadr_t from;
	msg_t netmsg;
	int len, port;

	for (;;) {
		Com_Memset(&from, 0, sizeof(from));
		MSG_Init(&netmsg, bufData, sizeof(bufData));
		len = wisp_recv(from.ip, &port, bufData, sizeof(bufData));
		if (len <= 0)
			break;
		if (!(net_enabled->integer & NET_ENABLEV4))
			continue;
		from.type = NA_IP;
		from.port = BigShort((short)port);
		netmsg.cursize = len;
		if (net_dropsim->value > 0.0f && net_dropsim->value <= 100.0f &&
			rand() < (int)(((double)RAND_MAX) / 100.0 * (double)net_dropsim->value))
			continue;
		if (com_sv_running->integer)
			Com_RunAndTimeServerPacket(&from, &netmsg);
		else
			CL_PacketEvent(from, &netmsg);
	}
}

/* Handles what came from the proxy, then waits (the page's timer; a frame's pace comes from the swap). */
void NET_Sleep(int msec)
{
	NET_Event();
	if (msec > 0)
		SDL_Delay(msec);
}

void NET_Restart_f(void)
{
	NET_Config(qtrue);
}
