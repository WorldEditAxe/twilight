/*-------------------------------------------------------------------------
 * twilight glcts bridge: client side of the GL RPC.
 *
 * Every GL entry point is a stub that serializes its arguments into a
 * batch buffer. Calls without results are only batched; calls that return
 * data (or must block) flush the batch and wait for the reply.
 *
 * Wire format (little endian, all items 8-byte aligned):
 *   request: u32 id (bit 31 = reply wanted), u32 byte length, then slots:
 *     scalar  : 8 bytes (int64 / uint64 / double)
 *     pointer : u32 kind (0 null, 1 offset, 2 bytes), u32 length, u64 value, bytes (padded)
 *     strings : pointer of kind 2 (no terminator); string arrays: i64 count + strings
 *   reply  : u32 byte length, u32 debug message count, u64 return value,
 *            one blob per output parameter (u32 length or ~0, u32 pad, bytes padded),
 *            debug messages (u32 source, type, id, severity, length, pad, bytes padded)
 *-------------------------------------------------------------------------*/

#include "wgpuBridge.hpp"
#include "glwEnums.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <algorithm>

#include <errno.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace wgpubridge
{
using namespace glw;

struct Mapping
{
    uint8_t *base;
    uint8_t *ptr;
    int64_t offset;
    int64_t length;
    uint32_t access;
    // Persistent mappings: contents last exchanged with the server (to detect client writes).
    bool persistent;
    std::vector<uint8_t> synced;
};

struct Connection
{
    int fd;
    int64_t serverId; // the server's id of this context (share contexts name it)
    std::vector<uint8_t> out;
    size_t msgStart;
    std::vector<uint8_t> in;
    size_t rpos;
    uint32_t nDebug;
    std::map<uint64_t, std::string> strings;
    std::map<uint32_t, Mapping> maps;
    GLDEBUGPROC debugCallback;
    const void *debugUserParam;
    uint64_t calls;
    uint64_t roundTrips;
    int persistentMaps;
    bool inPersistentSync;
    uint32_t lastSyncId;
    bool es; // OpenGL ES context: client-side arrays (draws are probed, see wb_client_probe)
};

static Connection *g_cur = nullptr;
static const size_t FLUSH_THRESHOLD = 1u << 20;

[[noreturn]] static void fatal(const char *what)
{
    fprintf(stderr, "twilight bridge: %s (errno %d: %s)\n", what, errno, strerror(errno));
    fflush(stderr);
    _exit(70);
}

static Connection *cur(void)
{
    if (!g_cur)
    {
        fprintf(stderr, "twilight bridge: GL call without a current context\n");
        fflush(stderr);
        abort();
    }
    return g_cur;
}

static void writeAll(int fd, const uint8_t *p, size_t n)
{
    while (n > 0)
    {
        ssize_t w = ::write(fd, p, n);
        if (w < 0)
        {
            if (errno == EINTR)
                continue;
            fatal("write to server failed");
        }
        p += w;
        n -= (size_t)w;
    }
}

static void readAll(int fd, uint8_t *p, size_t n)
{
    while (n > 0)
    {
        ssize_t r = ::read(fd, p, n);
        if (r < 0)
        {
            if (errno == EINTR)
                continue;
            fatal("read from server failed");
        }
        if (r == 0)
        {
            errno = 0;
            fatal("server closed the connection");
        }
        p += r;
        n -= (size_t)r;
    }
}

static void flushOut(Connection *c)
{
    if (!c->out.empty())
        writeAll(c->fd, c->out.data(), c->out.size());
    c->out.clear();
}

// ---------------------------------------------------------------------------
// Encoding helpers used by the generated stubs
// ---------------------------------------------------------------------------

static inline void put8(Connection *c, const void *v)
{
    const uint8_t *b = (const uint8_t *)v;
    c->out.insert(c->out.end(), b, b + 8);
}

static void pushPersistent(Connection *c);
static void pullPersistent(Connection *c);

static inline void wb_begin(uint32_t id)
{
    Connection *c = cur();
    if (c->persistentMaps && !c->inPersistentSync)
        pushPersistent(c);
    c->calls++;
    c->msgStart   = c->out.size();
    uint32_t h[2] = {id, 0};
    c->out.insert(c->out.end(), (const uint8_t *)h, (const uint8_t *)h + 8);
}

static inline void wb_i(int64_t v)
{
    put8(g_cur, &v);
}

static inline void wb_u(uint64_t v)
{
    put8(g_cur, &v);
}

static inline void wb_f(double v)
{
    put8(g_cur, &v);
}

static inline int64_t wb_nonneg(int64_t v)
{
    return v < 0 ? 0 : v;
}

static void putBlob(uint32_t kind, const void *data, size_t len, uint64_t value)
{
    Connection *c = g_cur;
    if (len > 0xfffffff0u)
        fatal("blob too large");
    uint32_t h[2] = {kind, (uint32_t)len};
    c->out.insert(c->out.end(), (const uint8_t *)h, (const uint8_t *)h + 8);
    put8(c, &value);
    if (len)
    {
        const uint8_t *b = (const uint8_t *)data;
        c->out.insert(c->out.end(), b, b + len);
        c->out.resize(c->out.size() + ((8 - (len & 7)) & 7), 0);
    }
}

static inline void wb_data(const void *p, size_t len)
{
    if (!p)
        putBlob(0, nullptr, 0, 0);
    else
        putBlob(2, p, len, 0);
}

// size < 0: a pixel buffer is bound and the pointer is an offset into it.
static inline void wb_pixels(const void *p, int64_t size)
{
    if (size < 0)
        putBlob(1, nullptr, 0, (uint64_t)(uintptr_t)p);
    else if (!p)
        putBlob(0, nullptr, 0, 0);
    else
        putBlob(2, p, (size_t)size, 0);
}

static inline void wb_str(const GLchar *s, int64_t len)
{
    if (!s)
    {
        putBlob(0, nullptr, 0, 0);
        return;
    }
    size_t n = len >= 0 ? (size_t)len : strlen(s);
    if (len >= 0)
    {
        // An explicit length may include a terminator: stop there like GL implementations do.
        const void *z = memchr(s, 0, n);
        if (z)
            n = (size_t)((const GLchar *)z - s);
    }
    putBlob(2, s, n, 0);
}

static inline void wb_strv(int64_t count, const GLchar *const *strings, const GLint *lengths)
{
    if (!strings || count < 0 || count > (1 << 20))
    {
        wb_i(count < 0 ? count : 0);
        return;
    }
    wb_i(count);
    for (int64_t i = 0; i < count; i++)
        wb_str(strings[i], lengths && lengths[i] >= 0 ? lengths[i] : -1);
}

static void readReply(Connection *c)
{
    uint32_t h[2];
    readAll(c->fd, (uint8_t *)h, 8);
    if (h[0] < 16)
        fatal("malformed reply");
    c->in.resize(h[0] - 8);
    readAll(c->fd, c->in.data(), c->in.size());
    c->nDebug = h[1];
    c->rpos   = 0;
}

// Ends the current message, flushes and waits for the reply; returns the raw return value.
static uint64_t wb_call(void)
{
    Connection *c = g_cur;
    uint32_t *h   = (uint32_t *)(c->out.data() + c->msgStart);
    c->lastSyncId = h[0];
    h[0] |= 0x80000000u;
    h[1] = (uint32_t)(c->out.size() - c->msgStart);
    flushOut(c);
    c->roundTrips++;
    readReply(c);
    uint64_t r;
    memcpy(&r, c->in.data(), 8);
    c->rpos = 8;
    return r;
}

static inline uint32_t takeU32(Connection *c)
{
    if (c->rpos + 4 > c->in.size())
        fatal("reply too short");
    uint32_t v;
    memcpy(&v, c->in.data() + c->rpos, 4);
    c->rpos += 4;
    return v;
}

// Reads the next output blob; copies at most cap bytes into dst. Returns the blob length (~0u: none).
// A blob with flag WB_BLOB_SEGMENTED holds [u32 n, u32 0, n x (u32 offset, u32 length), data]: only the listed
// byte ranges of data are copied, so bytes a pixel pack layout skips keep their client contents.
static const uint32_t WB_BLOB_SEGMENTED = 1u;
static uint32_t wb_out(void *dst, int64_t cap)
{
    Connection *c  = g_cur;
    uint32_t len   = takeU32(c);
    uint32_t flags = takeU32(c);
    if (len == 0xffffffffu)
        return len;
    if (c->rpos + len > c->in.size())
        fatal("reply blob too long");
    const uint8_t *blob = c->in.data() + c->rpos;
    uint32_t dataLen    = len;
    if (flags & WB_BLOB_SEGMENTED)
    {
        uint32_t n;
        memcpy(&n, blob, 4);
        const size_t head = 8 + 8 * (size_t)n;
        if (head > len)
            fatal("bad segmented blob");
        const uint8_t *data = blob + head;
        dataLen             = (uint32_t)(len - head);
        if (dst && cap > 0)
        {
            for (uint32_t i = 0; i < n; i++)
            {
                uint32_t off, l;
                memcpy(&off, blob + 8 + 8 * (size_t)i, 4);
                memcpy(&l, blob + 12 + 8 * (size_t)i, 4);
                if ((uint64_t)off + l > dataLen)
                    fatal("bad segment");
                if ((int64_t)off >= cap)
                    continue;
                memcpy((uint8_t *)dst + off, data + off, (size_t)std::min<int64_t>(l, cap - (int64_t)off));
            }
        }
    }
    else if (dst && cap > 0)
        memcpy(dst, blob, (size_t)std::min<int64_t>(len, cap));
    c->rpos += (len + 7u) & ~7u;
    return dataLen;
}

static void wb_out_vec(std::vector<uint8_t> &v)
{
    Connection *c = g_cur;
    uint32_t len  = takeU32(c);
    (void)takeU32(c);
    v.clear();
    if (len == 0xffffffffu)
        return;
    if (c->rpos + len > c->in.size())
        fatal("reply blob too long");
    v.assign(c->in.data() + c->rpos, c->in.data() + c->rpos + len);
    c->rpos += (len + 7u) & ~7u;
}

// Finishes reading a reply: delivers the debug messages it carried.
static void wb_done(void)
{
    Connection *c = g_cur;
    struct Msg
    {
        uint32_t source, type, id, severity;
        std::string text;
    };
    std::vector<Msg> msgs;
    for (uint32_t i = 0; i < c->nDebug; i++)
    {
        Msg m;
        m.source   = takeU32(c);
        m.type     = takeU32(c);
        m.id       = takeU32(c);
        m.severity = takeU32(c);
        std::vector<uint8_t> t;
        wb_out_vec(t);
        m.text.assign(t.begin(), t.end());
        msgs.push_back(m);
    }
    c->nDebug = 0;
    if (c->debugCallback)
        for (const Msg &m : msgs)
            c->debugCallback(m.source, m.type, m.id, m.severity, (GLsizei)m.text.size(), m.text.c_str(),
                             c->debugUserParam);
    if (c->persistentMaps && !c->inPersistentSync)
        pullPersistent(c);
}

static void wb_end(void)
{
    Connection *c = g_cur;
    uint32_t *h   = (uint32_t *)(c->out.data() + c->msgStart);
    h[1]          = (uint32_t)(c->out.size() - c->msgStart);
    if (c->debugCallback)
    {
        // Debug output must reach the callback before the GL call returns.
        wb_call();
        wb_done();
        return;
    }
    if (c->out.size() >= FLUSH_THRESHOLD)
        flushOut(c);
}

// Counts for COMPSIZE(pname)-style input arrays.
static inline int64_t wb_pname_count(GLenum pname)
{
    return (pname == GL_TEXTURE_BORDER_COLOR || pname == GL_TEXTURE_SWIZZLE_RGBA) ? 4 : 1;
}

static inline int64_t wb_patch_count(GLenum pname)
{
    return pname == GL_PATCH_DEFAULT_OUTER_LEVEL ? 4 : pname == GL_PATCH_DEFAULT_INNER_LEVEL ? 2 : 1;
}

static inline int64_t wb_clearbuf_count(GLenum buffer)
{
    return buffer == GL_COLOR ? 4 : 1;
}

static int64_t wb_pixel_size(int dims, int64_t w, int64_t h, int64_t d, GLenum format, GLenum type);
static int64_t wb_cpix_size(int dims, int64_t w, int64_t h, int64_t d, int64_t imageSize);

#include "wgpuGLStubs.inl"

// Client-side index arrays (glDrawElements* with no GL_ELEMENT_ARRAY_BUFFER bound, which drivers accept in
// the core profile too; e.g. KHR-GL46.transform_feedback.*): the indices are uploaded to a temporary element
// buffer of the bound vertex array, unbound and deleted after the draw. Buffer offsets are below 4 GiB, so only
// larger values can be client pointers (checked against the binding with one round trip).
static const void *wb_client_indices(GLsizei count, GLenum type, const void *indices, GLuint *tmp)
{
    *tmp = 0;
    if ((uint64_t)(uintptr_t)indices < ((uint64_t)1 << 32) || count <= 0)
        return indices;
    const size_t size = type == GL_UNSIGNED_BYTE ? 1 : type == GL_UNSIGNED_SHORT ? 2 : type == GL_UNSIGNED_INT ? 4 : 0;
    if (!size)
        return indices;
    GLint vao = 0, bound = 0;
    s_glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &vao);
    s_glGetIntegerv(GL_ELEMENT_ARRAY_BUFFER_BINDING, &bound);
    if (!vao || bound)
        return indices;
    s_glGenBuffers(1, tmp);
    s_glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, *tmp);
    s_glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(size * (size_t)count), indices, GL_STREAM_DRAW);
    return nullptr;
}

static bool wb_es(void)
{
    return g_cur->es;
}

static GLint wb_max_separate_attribs(void)
{
    GLint n = 0;
    s_glGetIntegerv(GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS, &n);
    return n;
}

// OpenGL ES client-side vertex / index arrays: before a draw the command is sent as a probe (id bit 30, reply
// wanted); the server answers the client memory ranges the draw reads that it does not have yet (u64 address,
// u64 length pairs); they are sent with __clientData and the probe is repeated (indices first, then the vertices
// they reference) until nothing is missing. The memory is used by the next command only.
static bool wb_client_probe(void)
{
    const uint64_t n = wb_call();
    std::vector<uint8_t> v((size_t)n * 16);
    if (n)
        wb_out(v.data(), (int64_t)v.size());
    else
        wb_out(nullptr, 0);
    wb_done();
    if (n == 0)
        return false;
    for (uint64_t i = 0; i < n; i++)
    {
        uint64_t addr, len;
        memcpy(&addr, v.data() + i * 16, 8);
        memcpy(&len, v.data() + i * 16 + 8, 8);
        if (!addr || len > (1u << 30))
            continue;
        wb_begin(WB_ID___clientData);
        wb_u(addr);
        wb_data((const void *)(uintptr_t)addr, (size_t)len);
        wb_end();
    }
    return true;
}

static void wb_client_indices_done(GLuint tmp)
{
    s_glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
    s_glDeleteBuffers(1, &tmp);
}

// Size in bytes of client pixel data for an upload (dims 1-3, using the unpack state),
// of one texel (dims 0), or -1 when a pixel unpack buffer is bound.
static int64_t wb_pixel_size(int dims, int64_t w, int64_t h, int64_t d, GLenum format, GLenum type)
{
    wb_begin(WB_ID___pixelSize);
    wb_i(dims);
    wb_i(w);
    wb_i(h);
    wb_i(d);
    wb_u(format);
    wb_u(type);
    const uint64_t r = wb_call();
    wb_done();
    return (int64_t)r;
}

// Client bytes of a compressed upload (dims 1-3): imageSize, or the span selected by the unpack state when
// UNPACK_COMPRESSED_BLOCK_* are set; -1 when a pixel unpack buffer is bound. Asked through __pixelSize
// (dims | 0x100, format = imageSize).
static int64_t wb_cpix_size(int dims, int64_t w, int64_t h, int64_t d, int64_t imageSize)
{
    if (imageSize < 0)
        return 0;
    return wb_pixel_size(0x100 | dims, w, h, d, (GLenum)imageSize, 0);
}

// Persistent mappings: client writes are pushed before every later GL call; GPU writes are
// pulled after the calls that wait for GPU completion (glFinish, fences, and readbacks, which wait
// for the commands before them: e.g. glMemoryBarrier(GL_ALL_BARRIER_BITS) + glGetTexImage).
static void pushPersistent(Connection *c)
{
    c->inPersistentSync = true;
    for (auto &e : c->maps)
    {
        Mapping &m = e.second;
        if (!m.persistent || !(m.access & GL_MAP_WRITE_BIT) || m.length <= 0)
            continue;
        if (memcmp(m.ptr, m.synced.data(), (size_t)m.length) == 0)
            continue;
        int64_t first = 0, last = m.length;
        while (first < m.length && m.ptr[first] == m.synced[(size_t)first])
            first++;
        while (last > first && m.ptr[last - 1] == m.synced[(size_t)last - 1])
            last--;
        // Keep buffer offsets 4-byte aligned where the mapping allows it.
        first = std::max<int64_t>(0, ((m.offset + first) & ~(int64_t)3) - m.offset);
        last  = std::min<int64_t>(m.length, ((m.offset + last + 3) & ~(int64_t)3) - m.offset);
        wb_begin(WB_ID___writeMapped);
        wb_u(e.first);
        wb_i(first);
        wb_data(m.ptr + first, (size_t)(last - first));
        wb_i(1);
        wb_end();
        memcpy(m.synced.data() + first, m.ptr + first, (size_t)(last - first));
    }
    c->inPersistentSync = false;
}

// Read mappings follow GPU writes after every synchronous call (a call that returns data waits for the commands
// before it, as on drivers where the mapping is the buffer); the server answers nothing when the buffer did not
// change since the last pull.
static void pullPersistent(Connection *c)
{
    c->inPersistentSync = true;
    for (auto &e : c->maps)
    {
        Mapping &m = e.second;
        if (!m.persistent || !(m.access & GL_MAP_READ_BIT) || m.length <= 0)
            continue;
        wb_begin(WB_ID___readMapped);
        wb_u(e.first);
        wb_call();
        std::vector<uint8_t> v;
        wb_out_vec(v);
        wb_done();
        if ((int64_t)v.size() == m.length)
        {
            memcpy(m.ptr, v.data(), v.size());
            memcpy(m.synced.data(), v.data(), v.size());
        }
    }
    c->inPersistentSync = false;
}

static void releaseMapping(Connection *c, std::map<uint32_t, Mapping>::iterator it)
{
    if (it->second.persistent)
        c->persistentMaps--;
    free(it->second.base);
    c->maps.erase(it);
}

static GLuint bufName(GLenum target)
{
    wb_begin(WB_ID___bufName);
    wb_u(target);
    const uint64_t r = wb_call();
    wb_done();
    return (GLuint)r;
}

// ---------------------------------------------------------------------------
// Hand-written entry points
// ---------------------------------------------------------------------------

static const GLubyte *cacheString(uint64_t key, uint64_t ok, const std::vector<uint8_t> &bytes)
{
    if (!ok)
        return nullptr;
    std::string &s = g_cur->strings[key];
    s.assign(bytes.begin(), bytes.end());
    return (const GLubyte *)s.c_str();
}

static const GLubyte *GLW_APIENTRY s_glGetString(GLenum name)
{
    wb_begin(WB_ID_glGetString);
    wb_u(name);
    const uint64_t r = wb_call();
    std::vector<uint8_t> v;
    wb_out_vec(v);
    wb_done();
    return cacheString((uint64_t)name << 32, r, v);
}

static const GLubyte *GLW_APIENTRY s_glGetStringi(GLenum name, GLuint index)
{
    wb_begin(WB_ID_glGetStringi);
    wb_u(name);
    wb_u(index);
    const uint64_t r = wb_call();
    std::vector<uint8_t> v;
    wb_out_vec(v);
    wb_done();
    return cacheString(((uint64_t)name << 32) | (uint64_t)(index + 1u), r, v);
}

static void *doMap(int named, GLuint object, int64_t offset, int64_t length, GLbitfield access, int whole)
{
    wb_begin(WB_ID___map);
    wb_i(named);
    wb_u(object);
    wb_i(offset);
    wb_i(length);
    wb_u(access);
    wb_i(whole);
    const int64_t r = (int64_t)wb_call();
    uint64_t info[3] = {0, 0, 0};
    wb_out(info, sizeof(info));
    std::vector<uint8_t> data;
    wb_out_vec(data);
    wb_done();
    if (r < 0)
        return nullptr;
    const GLuint name    = (GLuint)info[0];
    const int64_t moff   = (int64_t)info[1];
    Connection *c        = g_cur;
    auto old             = c->maps.find(name);
    if (old != c->maps.end())
        releaseMapping(c, old);
    // GL guarantees (pointer - offset) is aligned to GL_MIN_MAP_BUFFER_ALIGNMENT (64).
    uint8_t *base = (uint8_t *)calloc(1, (size_t)r + 128);
    uint8_t *ptr  = (uint8_t *)(((uintptr_t)base + 63) & ~(uintptr_t)63) + (moff & 63);
    memcpy(ptr, data.data(), std::min<size_t>(data.size(), (size_t)r));
    Mapping &m   = c->maps[name];
    m.base       = base;
    m.ptr        = ptr;
    m.offset     = moff;
    m.length     = r;
    m.access     = (uint32_t)info[2];
    m.persistent = (m.access & GL_MAP_PERSISTENT_BIT) != 0;
    if (m.persistent)
    {
        m.synced.assign(ptr, ptr + r);
        c->persistentMaps++;
    }
    return ptr;
}

static void *GLW_APIENTRY s_glMapBufferRange(GLenum target, GLintptr offset, GLsizeiptr length, GLbitfield access)
{
    return doMap(0, target, offset, length, access, 0);
}

static void *GLW_APIENTRY s_glMapBuffer(GLenum target, GLenum access)
{
    return doMap(0, target, 0, 0, access, 1);
}

static void *GLW_APIENTRY s_glMapNamedBufferRange(GLuint buffer, GLintptr offset, GLsizeiptr length, GLbitfield access)
{
    return doMap(1, buffer, offset, length, access, 0);
}

static void *GLW_APIENTRY s_glMapNamedBuffer(GLuint buffer, GLenum access)
{
    return doMap(1, buffer, 0, 0, access, 1);
}

static void writeMapped(GLuint name, int64_t offset, int64_t length)
{
    auto it = g_cur->maps.find(name);
    if (it == g_cur->maps.end())
        return;
    const Mapping &m = it->second;
    if (offset < 0 || length <= 0 || offset + length > m.length)
        return;
    wb_begin(WB_ID___writeMapped);
    wb_u(name);
    wb_i(offset);
    wb_data(m.ptr + offset, (size_t)length);
    wb_i(0);
    wb_end();
}

static GLboolean doUnmap(uint32_t id, GLuint arg, GLuint name)
{
    Connection *c = g_cur;
    auto it       = c->maps.find(name);
    if (it != c->maps.end() && (it->second.access & GL_MAP_WRITE_BIT) && !(it->second.access & GL_MAP_FLUSH_EXPLICIT_BIT))
        writeMapped(name, 0, it->second.length);
    wb_begin(id);
    wb_u(arg);
    const uint64_t r = wb_call();
    wb_done();
    it = c->maps.find(name);
    if (it != c->maps.end())
        releaseMapping(c, it);
    return (GLboolean)r;
}

static GLboolean GLW_APIENTRY s_glUnmapBuffer(GLenum target)
{
    return doUnmap(WB_ID_glUnmapBuffer, target, bufName(target));
}

static GLboolean GLW_APIENTRY s_glUnmapNamedBuffer(GLuint buffer)
{
    return doUnmap(WB_ID_glUnmapNamedBuffer, buffer, buffer);
}

static void GLW_APIENTRY s_glFlushMappedBufferRange(GLenum target, GLintptr offset, GLsizeiptr length)
{
    writeMapped(bufName(target), offset, length);
    wb_begin(WB_ID_glFlushMappedBufferRange);
    wb_u(target);
    wb_i(offset);
    wb_i(length);
    wb_end();
}

static void GLW_APIENTRY s_glFlushMappedNamedBufferRange(GLuint buffer, GLintptr offset, GLsizeiptr length)
{
    writeMapped(buffer, offset, length);
    wb_begin(WB_ID_glFlushMappedNamedBufferRange);
    wb_u(buffer);
    wb_i(offset);
    wb_i(length);
    wb_end();
}

static void bufferPointer(uint32_t id, GLuint arg, GLenum pname, void **params)
{
    wb_begin(id);
    wb_u(arg);
    wb_u(pname);
    const GLuint name = (GLuint)wb_call();
    wb_done();
    if (params && pname == GL_BUFFER_MAP_POINTER)
    {
        auto it = g_cur->maps.find(name);
        *params = it != g_cur->maps.end() ? (void *)it->second.ptr : nullptr;
    }
}

static void GLW_APIENTRY s_glGetBufferPointerv(GLenum target, GLenum pname, void **params)
{
    bufferPointer(WB_ID_glGetBufferPointerv, target, pname, params);
}

static void GLW_APIENTRY s_glGetNamedBufferPointerv(GLuint buffer, GLenum pname, void **params)
{
    bufferPointer(WB_ID_glGetNamedBufferPointerv, buffer, pname, params);
}

static void GLW_APIENTRY s_glGetPointerv(GLenum pname, void **params)
{
    wb_begin(WB_ID_glGetPointerv);
    wb_u(pname);
    const uint64_t r = wb_call();
    wb_done();
    if (!params)
        return;
    if (pname == GL_DEBUG_CALLBACK_FUNCTION)
        *params = (void *)g_cur->debugCallback;
    else if (pname == GL_DEBUG_CALLBACK_USER_PARAM)
        *params = (void *)g_cur->debugUserParam;
    else if (r)
        *params = nullptr;
}

static void GLW_APIENTRY s_glDebugMessageCallback(GLDEBUGPROC callback, const void *userParam)
{
    wb_begin(WB_ID_glDebugMessageCallback);
    wb_u(callback ? 1 : 0);
    wb_end();
    g_cur->debugCallback  = callback;
    g_cur->debugUserParam = userParam;
}

// ---------------------------------------------------------------------------
// Connection management
// ---------------------------------------------------------------------------

glw::GenericFuncType StubLoader::get(const char *name) const
{
    static std::map<std::string, glw::GenericFuncType> table;
    if (table.empty())
        for (const StubEntry &e : s_stubs)
            table[e.name] = e.func;
    auto it = table.find(name);
    return it != table.end() ? it->second : nullptr;
}

Connection *connect(const ContextParams &p)
{
    const char *path = getenv("TWILIGHT_GLCTS_SOCKET");
    if (!path)
        path = "/tmp/twilight-glcts.sock";
    int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0)
        fatal("socket() failed");
    sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
    int tries = 0;
    while (::connect(fd, (sockaddr *)&addr, sizeof(addr)) < 0)
    {
        if (++tries > 600)
            fatal("cannot connect to the twilight server (is tools/glcts/server.mjs running?)");
        usleep(100000);
    }
    int sz = 4 << 20;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sz, sizeof(sz));
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &sz, sizeof(sz));

    Connection *c     = new Connection();
    c->fd             = fd;
    c->msgStart       = 0;
    c->rpos           = 0;
    c->nDebug         = 0;
    c->debugCallback  = nullptr;
    c->debugUserParam = nullptr;
    c->calls          = 0;
    c->roundTrips     = 0;
    c->persistentMaps   = 0;
    c->inPersistentSync = false;
    c->lastSyncId       = 0;
    c->es               = p.esVersion != 0;
    c->out.reserve(FLUSH_THRESHOLD * 2);

    Connection *prev = g_cur;
    g_cur            = c;
    wb_begin(WB_ID___create);
    wb_i(p.width);
    wb_i(p.height);
    wb_i(p.redBits);
    wb_i(p.alphaBits);
    wb_i(p.depthBits);
    wb_i(p.stencilBits);
    wb_i(p.samples);
    // Bit 30: this bridge understands segmented output blobs (see wb_out); bit 8: lose context on reset; bits 16-23:
    // OpenGL ES version (major * 10 + minor), 0 for desktop GL; bits 32+: the server id of the share context.
    wb_i((int64_t)p.flags | (1 << 30) | (p.loseContextOnReset ? 0x100 : 0) | ((int64_t)(p.esVersion & 0xff) << 16) |
         ((int64_t)(p.shareWith ? p.shareWith->serverId : 0) << 32));
    const int64_t ok = (int64_t)wb_call();
    wb_done();
    c->serverId = ok;
    if (ok <= 0)
    {
        g_cur = prev;
        ::close(fd);
        delete c;
        return nullptr;
    }
    return c;
}

void disconnect(Connection *c)
{
    if (!c)
        return;
    if (getenv("TWILIGHT_GLCTS_STATS"))
        fprintf(stderr, "twilight bridge: %llu calls, %llu round trips\n", (unsigned long long)c->calls,
                (unsigned long long)c->roundTrips);
    Connection *prev = g_cur;
    g_cur            = c;
    flushOut(c);
    g_cur = prev == c ? nullptr : prev;
    ::close(c->fd);
    for (auto &m : c->maps)
        free(m.second.base);
    delete c;
}

void makeCurrent(Connection *c)
{
    if (g_cur && g_cur != c)
        flushOut(g_cur);
    g_cur = c;
}

Connection *getCurrent(void)
{
    return g_cur;
}

void flush(Connection *c)
{
    if (c)
        flushOut(c);
}

} // namespace wgpubridge
