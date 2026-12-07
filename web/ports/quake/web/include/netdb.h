/* netdb.h for the web build: wasi-libc has none, and net_sys.h includes it. The web build has no network drivers
   but loopback (net_web.c), so nothing here is ever called. */
#ifndef WEB_NETDB_H
#define WEB_NETDB_H
struct hostent
{
	char  *h_name;
	char **h_aliases;
	int	   h_addrtype;
	int	   h_length;
	char **h_addr_list;
};
#define h_addr h_addr_list[0]
struct hostent *gethostbyname (const char *name);
struct hostent *gethostbyaddr (const void *addr, unsigned int len, int type);
#endif
