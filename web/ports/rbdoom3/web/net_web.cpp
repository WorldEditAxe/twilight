/*
 * net_web.cpp -- networking of the browser build (replaces sys/common/socket_net.cpp).
 *
 * A page has no UDP sockets, so the build is single player. Addresses parse and print as upstream's do; an idUDP port
 * is a loopback port inside the program (the game's session opens one even to play alone).
 *
 * Copyright (C) 2026 the Spark Linux website contributors. GPL-3.0-or-later, as RBDOOM-3-BFG.
 */
#include "precompiled.h"

idCVar net_ip( "net_ip", "localhost", CVAR_NOCHEAT, "local IP address" );

void Sys_InitNetworking()
{
	idLib::Printf( "networking: loopback only (browser build)\n" );
}

void Sys_ShutdownNetworking()
{
}

bool Sys_StringToNetAdr( const char* s, netadr_t* a, bool doDNSResolve )
{
	memset( a, 0, sizeof( *a ) );
	idStr str( s );
	int colon = str.Find( ':' );
	if( colon >= 0 )
	{
		a->port = ( unsigned short )atoi( str.c_str() + colon + 1 );
		str.CapLength( colon );
	}
	if( !str.Icmp( "localhost" ) || !str.Icmp( "loopback" ) )
	{
		a->type = NA_LOOPBACK;
		return true;
	}
	int ip[4];
	if( sscanf( str.c_str(), "%d.%d.%d.%d", &ip[0], &ip[1], &ip[2], &ip[3] ) == 4 )
	{
		a->type = NA_IP;
		for( int i = 0; i < 4; i++ )
		{
			a->ip[i] = ( unsigned char )ip[i];
		}
		if( ip[0] == 127 )
		{
			a->type = NA_LOOPBACK;
		}
		return true;
	}
	return false;
}

const char* Sys_NetAdrToString( const netadr_t a )
{
	static int index = 0;
	static char buf[4][64];
	char* s = buf[index++ & 3];
	if( a.type == NA_LOOPBACK )
	{
		idStr::snPrintf( s, 64, a.port ? "localhost:%i" : "localhost", a.port );
	}
	else
	{
		idStr::snPrintf( s, 64, "%i.%i.%i.%i:%i", a.ip[0], a.ip[1], a.ip[2], a.ip[3], a.port );
	}
	return s;
}

bool Sys_IsLANAddress( const netadr_t adr )
{
	return adr.type == NA_LOOPBACK;
}

bool Sys_CompareNetAdrBase( const netadr_t a, const netadr_t b )
{
	if( a.type != b.type )
	{
		return false;
	}
	if( a.type == NA_LOOPBACK )
	{
		return true;
	}
	return memcmp( a.ip, b.ip, 4 ) == 0;
}

int Sys_GetLocalIPCount()
{
	return 0;
}

const char* Sys_GetLocalIP( int i )
{
	return NULL;
}

// The session opens its port even in single player, and keeps trying if it cannot: so the port opens, as a loopback
// one. A packet sent to a loopback address comes back to the port it was sent to; anything else is dropped.
struct loopbackPacket_t
{
	netadr_t from;
	int to;
	idList<byte> data;
};
static idList<loopbackPacket_t*> loopback;

idUDP::idUDP()
{
	netSocket = 0;
	memset( &bound_to, 0, sizeof( bound_to ) );
	silent = false;
	packetsRead = bytesRead = packetsWritten = bytesWritten = 0;
}

idUDP::~idUDP()
{
	Close();
}

bool idUDP::InitForPort( int portNumber )
{
	static int nextPort = 27015;
	Close();
	netSocket = 1;
	bound_to.type = NA_LOOPBACK;
	bound_to.port = ( unsigned short )( portNumber == PORT_ANY ? nextPort++ : portNumber );
	return true;
}

void idUDP::Close()
{
	netSocket = 0;
	memset( &bound_to, 0, sizeof( bound_to ) );
}

bool idUDP::GetPacket( netadr_t& from, void* data, int& size, int maxSize )
{
	for( int i = 0; i < loopback.Num(); i++ )
	{
		loopbackPacket_t* p = loopback[i];
		if( p->to != bound_to.port )
		{
			continue;
		}
		loopback.RemoveIndex( i );
		from = p->from;
		size = Min( p->data.Num(), maxSize );
		memcpy( data, p->data.Ptr(), size );
		delete p;
		packetsRead++;
		bytesRead += size;
		return true;
	}
	return false;
}

bool idUDP::GetPacketBlocking( netadr_t& from, void* data, int& size, int maxSize, int timeout )
{
	return GetPacket( from, data, size, maxSize );
}

void idUDP::SendPacket( const netadr_t to, const void* data, int size )
{
	packetsWritten++;
	bytesWritten += size;
	if( silent || to.type != NA_LOOPBACK || loopback.Num() > 1024 )
	{
		return;
	}
	loopbackPacket_t* p = new loopbackPacket_t;
	p->from = bound_to;
	p->to = to.port;
	p->data.SetNum( size );
	memcpy( p->data.Ptr(), data, size );
	loopback.Append( p );
}
