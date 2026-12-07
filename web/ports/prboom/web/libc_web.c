/*
 * libc_web.c -- two POSIX functions wasi-libc lacks that PrBoom+ calls.
 *
 * mkstemp: the demo-extension temporary file (r_demo.c), made as POSIX says: the template's trailing XXXXXX replaced
 * until open(O_CREAT | O_EXCL) makes a new file. system: there is no shell in a web page, so system(NULL) says so (0)
 * and a command fails with ENOSYS (D_TryGetWad's download command, which PrBoom+ reports as failed).
 *
 * GPL-2.0-or-later, as PrBoom+.
 */
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int mkstemp(char *template)
{
	static const char letters[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
	static unsigned long counter;
	size_t len = strlen(template);
	char *x;
	int tries;

	if (len < 6 || strcmp(template + len - 6, "XXXXXX") != 0) {
		errno = EINVAL;
		return -1;
	}
	x = template + len - 6;
	for (tries = 0; tries < 10000; tries++) {
		unsigned long v = (unsigned long)time(NULL) * 2654435761u + counter++ * 40503u;
		int i, fd;
		for (i = 0; i < 6; i++, v /= 62)
			x[i] = letters[v % 62];
		fd = open(template, O_RDWR | O_CREAT | O_EXCL, 0600);
		if (fd >= 0 || errno != EEXIST)
			return fd;
	}
	errno = EEXIST;
	return -1;
}

int system(const char *command)
{
	if (!command)
		return 0; /* no command processor */
	errno = ENOSYS;
	return -1;
}
