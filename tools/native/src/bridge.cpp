/*-------------------------------------------------------------------------
 * twilight native shim: client side of the GL RPC.
 *
 * Derived from tools/glcts/platform/wgpuBridge.cpp (same wire format, same
 * pointer marshalling); differences:
 *   - every gl.xml command is exported by name (gen/glstubs.inc), including the
 *     compatibility profile and extensions;
 *   - the server tells the client at context creation which commands twilight
 *     implements; other commands (and the ones whose pointers cannot be sized)
 *     only send "__unimpl" so the server raises GL_INVALID_OPERATION and counts
 *     them;
 *   - the current context is per thread (EGL semantics); GL calls without a
 *     current context are ignored;
 *   - the server is found through $TWILIGHT_NATIVE_SOCKET or a pool of servers
 *     ($TWILIGHT_NATIVE_POOL, see tools/native/pool.mjs) leased with flock().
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

#include "bridge.h"
#include "gltypes.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace wgpunative
{

struct Mapping
{
    uint8_t *base;
    uint8_t *ptr;
    int64_t offset;
    int64_t length;
    uint32_t access;
    bool persistent;
    std::vector<uint8_t> synced;
    // Persistent coherent read mappings: memfd shared with the server, which writes GPU results into it
    // when the work completes (__shareMapped). -1: heap memory.
    int memfd      = -1;
    size_t mapSize = 0;
};

struct Connection
{
    int fd;   // server mode: the socket
    void *ip; // in-process mode: the engine's connection (inproc.cpp)
    int serverId = 0; // the context's id on the server (share contexts are named by it)
    // Contexts sharing objects with this one (including it): glFlush orders their commands (see wb_end).
    std::shared_ptr<std::atomic<int>> shareGroup;
    std::vector<uint8_t> out;
    size_t msgStart;
    std::vector<uint8_t> in;
    size_t rpos;
    uint32_t nDebug;
    std::map<uint64_t, std::string> strings;
    std::map<uint32_t, Mapping> maps;
    // AMD_pinned_memory: buffers backed by application memory (GL_EXTERNAL_VIRTUAL_MEMORY_BUFFER_AMD). The server keeps
    // a copy that the client updates with the application's changes before every command (pushPersistent).
    struct Pinned
    {
        uint8_t *ptr;
        int64_t size;
        std::vector<uint8_t> synced;
    };
    std::map<uint32_t, Pinned> pinned;
    GLDEBUGPROC debugCallback;
    const void *debugUserParam;
    uint64_t calls;
    uint64_t roundTrips;
    int persistentMaps;
    bool inPersistentSync;
    uint32_t lastSyncId;
    std::vector<uint8_t> implemented; // bitmap over command ids
    bool compat;                      // compatibility profile or OpenGL ES: draws may read client memory
    // glSelectBuffer / glFeedbackBuffer: client buffers written by glRenderMode.
    GLuint *selectBuf    = nullptr;
    GLsizei selectSize   = 0;
    GLfloat *feedbackBuf = nullptr;
    GLsizei feedbackSize = 0;
    // Replies of program interface queries the server marked cacheable (REPLY_CACHEABLE), by request bytes; valid
    // while g_stateGen is cacheGen (no other command sent since, by any thread: program objects are shared).
    std::unordered_map<std::string, std::vector<uint8_t>> queryCache;
    uint64_t cacheGen = 0;
    uint64_t cacheHits = 0;
    // The server's error flags were clear at the last reply and only cacheable queries (which raised no error) were
    // sent since: glGetError returns GL_NO_ERROR without a round trip.
    bool errorsClear = false;
    bool cacheable   = false; // (the last reply)
};

// Reply flags (second reply header word, above the debug message count) and the request bit asking for them.
static const uint32_t REPLY_CACHEABLE    = 0x80000000u;
static const uint32_t REPLY_ERRORS_CLEAR = 0x40000000u;
static const uint32_t REQUEST_FLAGS_OK   = 0x20000000u;
static std::atomic<uint64_t> g_stateGen{1};

static thread_local Connection *g_cur = nullptr;
static const size_t FLUSH_THRESHOLD   = 1u << 20;

[[noreturn]] static void fatal(const char *what)
{
    fprintf(stderr, "twilight native shim: %s (errno %d: %s)\n", what, errno, strerror(errno));
    fflush(stderr);
    _exit(70);
}

// ---------------------------------------------------------------------------
// Transports: a Unix socket to tools/native/server.mjs, or the in-process engine (libtwilight-inproc.so, which
// embeds Node and runs server.mjs in this process: requests are handed over by a function call).
// ---------------------------------------------------------------------------

struct InprocApi
{
    void *(*open)(void);
    void (*write)(void *, const uint8_t *, size_t);
    void (*read)(void *, uint8_t *, size_t);
    void (*close)(void *);
};

static std::atomic<int> g_liveConns{0};
static thread_local int t_inEngine = 0;

bool inEngine(void)
{
    return t_inEngine > 0;
}

// The system's libEGL (glvnd), loaded by path next to this library's name.
void (*realEGL(const char *name))(void)
{
    static void *h = nullptr;
    static bool tried = false;
    if (!tried)
    {
        tried = true;
        std::vector<std::string> paths;
        if (const char *e = getenv("TWILIGHT_SYSTEM_LIBEGL"))
            paths.push_back(e);
        for (const char *d : {"/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib", "/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu"})
            paths.push_back(std::string(d) + "/libEGL.so.1");
        for (const std::string &p : paths)
            if ((h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL)))
            {
                // Not this library under another name.
                if (dlsym(h, "twilight_native_marker"))
                {
                    dlclose(h);
                    h = nullptr;
                    continue;
                }
                break;
            }
    }
    return h ? (void (*)(void))dlsym(h, name) : nullptr;
}

// Runs a call into the in-process engine (t_inEngine marks the thread meanwhile).
template <typename F> static auto engineCall(F fn) -> decltype(fn())
{
    struct Depth
    {
        Depth() { t_inEngine++; }
        ~Depth() { t_inEngine--; }
    } depth;
    return fn();
}

static bool useInproc(void)
{
    static int mode = -1;
    if (mode < 0)
    {
        const char *m = getenv("TWILIGHT_NATIVE_MODE");
        if (m && *m)
            mode = strcmp(m, "inproc") == 0 ? 1 : 0;
        else
        {
            const char *sock = getenv("TWILIGHT_NATIVE_SOCKET"), *pool = getenv("TWILIGHT_NATIVE_POOL");
            mode = (sock && *sock) || (pool && *pool) ? 0 : 1;
        }
    }
    return mode == 1;
}

static const InprocApi *inprocApi(void)
{
    static InprocApi api;
    static int state = 0; // 0: not loaded, 1: loaded, -1: failed
    if (state == 0)
    {
        std::string path;
        if (const char *e = getenv("TWILIGHT_NATIVE_INPROC_LIB"))
            path = e;
        else
        {
            // Next to this library.
            Dl_info info;
            if (dladdr((void *)&inprocApi, &info) && info.dli_fname)
            {
                path = info.dli_fname;
                const size_t slash = path.rfind('/');
                path = (slash == std::string::npos ? std::string(".") : path.substr(0, slash)) + "/libtwilight-inproc.so";
            }
        }
        void *h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h)
        {
            fprintf(stderr, "twilight native shim: cannot load the in-process engine %s: %s\n", path.c_str(), dlerror());
            state = -1;
            return nullptr;
        }
        api.open  = (void *(*)(void))dlsym(h, "twilight_inproc_open");
        api.write = (void (*)(void *, const uint8_t *, size_t))dlsym(h, "twilight_inproc_write");
        api.read  = (void (*)(void *, uint8_t *, size_t))dlsym(h, "twilight_inproc_read");
        api.close = (void (*)(void *))dlsym(h, "twilight_inproc_close");
        state     = api.open && api.write && api.read && api.close ? 1 : -1;
        if (auto hooks = (void (*)(void (*)(void), void (*)(void)))dlsym(h, "twilight_inproc_hooks"))
            hooks([] { t_inEngine++; }, [] { t_inEngine--; });
        if (state < 0)
            fprintf(stderr, "twilight native shim: %s is not the in-process engine\n", path.c_str());
    }
    return state > 0 ? &api : nullptr;
}

// Lets realEGL recognize this library.
extern "C" {
WB_EXPORT int twilight_native_marker = 1;
}

void warmUp(void)
{
    if (!useInproc())
        return;
    const InprocApi *api = inprocApi();
    if (!api)
        return;
    static void *h = nullptr;
    if (!h)
    {
        Dl_info info;
        if (dladdr((void *)api->open, &info) && info.dli_fname)
            h = dlopen(info.dli_fname, RTLD_NOW | RTLD_NOLOAD);
    }
    if (auto init = h ? (int (*)(void))dlsym(h, "twilight_inproc_init") : nullptr)
        engineCall([&] { init(); });
}

const char *transportName(void)
{
    return useInproc() ? "inproc" : "server";
}

static void writeAll(int fd, const uint8_t *p, size_t n)
{
    while (n > 0)
    {
        ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL);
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
            fatal("server closed the connection (server crash, or killed by pool.mjs for memory use)");
        }
        p += r;
        n -= (size_t)r;
    }
}

static void flushOut(Connection *c)
{
    if (!c->out.empty())
    {
        if (c->ip)
            engineCall([&] { inprocApi()->write(c->ip, c->out.data(), c->out.size()); });
        else
            writeAll(c->fd, c->out.data(), c->out.size());
    }
    c->out.clear();
}

static void readConn(Connection *c, uint8_t *p, size_t n)
{
    if (c->ip)
        engineCall([&] { inprocApi()->read(c->ip, p, n); });
    else
        readAll(c->fd, p, n);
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
static bool wb_isFlush(uint32_t id);
static bool wb_pureQuery(uint32_t id);
static bool wb_isGetError(uint32_t id);

static bool wb_ready(void)
{
    if (g_cur)
        return true;
    static bool warned = false;
    if (!warned && getenv("TWILIGHT_NATIVE_VERBOSE"))
        fprintf(stderr, "twilight native shim: GL call without a current context (ignored)\n");
    warned = true;
    return false;
}

static inline bool wb_impl(uint32_t id)
{
    const Connection *c = g_cur;
    return (id >> 3) < c->implemented.size() && (c->implemented[id >> 3] >> (id & 7)) & 1;
}

static inline void wb_begin(uint32_t id)
{
    Connection *c = g_cur;
    if ((c->persistentMaps || !c->pinned.empty()) && !c->inPersistentSync)
        pushPersistent(c);
    c->calls++;
    // Any command but the program interface queries (and glGetError) may change what they return or raise errors.
    if (!wb_pureQuery(id))
    {
        g_stateGen.fetch_add(1, std::memory_order_relaxed);
        c->errorsClear = false;
    }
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

/** Element count of uniform value arrays (glUniform*v): beyond any uniform array size, nothing is read. */
static inline int64_t wb_ucount(int64_t count)
{
    return count > 65536 ? 0 : count;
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

static inline void wb_str(const char *s, int64_t len)
{
    if (!s)
    {
        putBlob(0, nullptr, 0, 0);
        return;
    }
    size_t n = len >= 0 ? (size_t)len : strlen(s);
    if (len >= 0)
    {
        const void *z = memchr(s, 0, n);
        if (z)
            n = (size_t)((const char *)z - s);
    }
    putBlob(2, s, n, 0);
}

static inline void wb_strv(int64_t count, const char *const *strings, const GLint *lengths)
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
    readConn(c, (uint8_t *)h, 8);
    if (h[0] < 16)
        fatal("malformed reply");
    c->in.resize(h[0] - 8);
    readConn(c, c->in.data(), c->in.size());
    c->nDebug      = h[1] & 0x1fffffffu;
    c->rpos        = 0;
    c->errorsClear = (h[1] & REPLY_ERRORS_CLEAR) != 0;
    c->cacheable   = (h[1] & REPLY_CACHEABLE) != 0;
}

static uint64_t wb_call(void)
{
    Connection *c = g_cur;
    uint32_t *h   = (uint32_t *)(c->out.data() + c->msgStart);
    c->lastSyncId = h[0];
    const uint32_t id = h[0];
    // Program interface queries answered from the cache (nothing else pending: msgStart 0).
    const bool pure = c->msgStart == 0 && wb_pureQuery(id);
    std::string key;
    if (pure)
    {
        if (wb_isGetError(id))
        {
            if (c->errorsClear)
            {
                c->out.clear();
                c->in.assign(8, 0);
                c->nDebug = 0;
                c->rpos   = 8;
                c->cacheHits++;
                return 0;
            }
        }
        else
        {
            const uint64_t gen = g_stateGen.load(std::memory_order_relaxed);
            if (c->cacheGen != gen || c->queryCache.size() > 65536)
            {
                c->queryCache.clear();
                c->cacheGen = gen;
            }
            key.assign((const char *)c->out.data() + 8, c->out.size() - 8);
            key.append((const char *)&id, 4);
            auto it = c->queryCache.find(key);
            if (it != c->queryCache.end())
            {
                c->out.clear();
                c->in     = it->second;
                c->nDebug = 0;
                uint64_t r;
                memcpy(&r, c->in.data(), 8);
                c->rpos = 8;
                c->cacheHits++;
                return r;
            }
        }
    }
    h[0] |= 0x80000000u | REQUEST_FLAGS_OK;
    h[1] = (uint32_t)(c->out.size() - c->msgStart);
    flushOut(c);
    c->roundTrips++;
    readReply(c);
    if (pure && c->cacheable && c->nDebug == 0 && !key.empty() && c->cacheGen == g_stateGen.load(std::memory_order_relaxed))
        c->queryCache[key] = c->in;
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

static uint32_t wb_out(void *dst, int64_t cap)
{
    Connection *c = g_cur;
    uint32_t len  = takeU32(c);
    // Non-zero: the blob is followed by this many (offset, length) ranges, the only bytes to store (pixel packs
    // whose skipped pixels / rows or row padding must keep the client's contents).
    uint32_t nseg = takeU32(c);
    if (len == 0xffffffffu)
        return len;
    size_t padded = (len + 7u) & ~7u;
    if (c->rpos + padded + (size_t)nseg * 8 > c->in.size())
        fatal("reply blob too long");
    const uint8_t *src = c->in.data() + c->rpos;
    if (dst && cap > 0)
    {
        if (nseg == 0)
            memcpy(dst, src, (size_t)std::min<int64_t>(len, cap));
        else
        {
            const uint8_t *seg = src + padded;
            for (uint32_t i = 0; i < nseg; i++, seg += 8)
            {
                uint32_t off, n;
                memcpy(&off, seg, 4);
                memcpy(&n, seg + 4, 4);
                if (off >= len || (int64_t)off >= cap)
                    continue;
                int64_t m = std::min<int64_t>(std::min<int64_t>(n, len - off), cap - off);
                memcpy((uint8_t *)dst + off, src + off, (size_t)m);
            }
        }
    }
    c->rpos += padded + (size_t)nseg * 8;
    return len;
}

static void wb_out_vec(std::vector<uint8_t> &v)
{
    Connection *c = g_cur;
    uint32_t len  = takeU32(c);
    uint32_t nseg = takeU32(c); // (byte ranges of pixel packs: not used for these blobs)
    v.clear();
    if (len == 0xffffffffu)
        return;
    if (c->rpos + len > c->in.size())
        fatal("reply blob too long");
    v.assign(c->in.data() + c->rpos, c->in.data() + c->rpos + len);
    c->rpos += ((len + 7u) & ~7u) + (size_t)nseg * 8;
}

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
        wb_call();
        wb_done();
        return;
    }
    // glFlush: the commands reach the server (and the GPU) without waiting for the next round trip. With several
    // contexts (connections served independently) it waits until the server has executed them: commands another
    // context sends next are executed after them (GL 4.6 section 5.3: flushing makes changes visible to the other
    // contexts of the share group).
    if (wb_isFlush(h[0]))
    {
        flushOut(c);
        if (c->fd >= 0 && c->shareGroup && c->shareGroup->load(std::memory_order_relaxed) > 1)
            sync(c);
    }
    else if (c->out.size() >= FLUSH_THRESHOLD)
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

static inline int64_t wb_pointparam_count(GLenum pname)
{
    return pname == GL_POINT_DISTANCE_ATTENUATION ? 3 : 1;
}

static inline int64_t wb_light_count(GLenum pname)
{
    switch (pname)
    {
    case GL_AMBIENT:
    case GL_DIFFUSE:
    case GL_SPECULAR:
    case GL_POSITION:
        return 4;
    case GL_SPOT_DIRECTION:
        return 3;
    default:
        return 1;
    }
}

static inline int64_t wb_material_count(GLenum pname)
{
    switch (pname)
    {
    case GL_AMBIENT:
    case GL_DIFFUSE:
    case GL_SPECULAR:
    case GL_EMISSION:
    case GL_AMBIENT_AND_DIFFUSE:
        return 4;
    case GL_COLOR_INDEXES:
        return 3;
    default:
        return 1;
    }
}

static inline int64_t wb_lightmodel_count(GLenum pname)
{
    return pname == GL_LIGHT_MODEL_AMBIENT ? 4 : 1;
}

static inline int64_t wb_fog_count(GLenum pname)
{
    return pname == GL_FOG_COLOR ? 4 : 1;
}

static inline int64_t wb_texenv_count(GLenum pname)
{
    return pname == GL_TEXTURE_ENV_COLOR ? 4 : 1;
}

static inline int64_t wb_texgen_count(GLenum pname)
{
    return (pname == GL_OBJECT_PLANE || pname == GL_EYE_PLANE) ? 4 : 1;
}

// glCallLists: bytes are sent, so the count is n times the element size.
static inline int64_t wb_calllists_count(GLsizei n, GLenum type)
{
    switch (type)
    {
    case GL_BYTE:
    case GL_UNSIGNED_BYTE:
        return n;
    case GL_SHORT:
    case GL_UNSIGNED_SHORT:
    case GL_2_BYTES:
        return (int64_t)n * 2;
    case GL_3_BYTES:
        return (int64_t)n * 3;
    case GL_INT:
    case GL_UNSIGNED_INT:
    case GL_FLOAT:
    case GL_4_BYTES:
        return (int64_t)n * 4;
    default:
        return 0;
    }
}

// glMap1* / glMap2* control points: ((order - 1) * stride + k) values (k: components of the target).
static inline int64_t wb_map_k(GLenum target)
{
    switch (target & ~0x20u) // MAP2_* = MAP1_* + 0x20
    {
    case 0x0D90: // COLOR_4
    case 0x0D96: // TEXTURE_COORD_4
    case 0x0D98: // VERTEX_4
        return 4;
    case 0x0D92: // NORMAL
    case 0x0D95: // TEXTURE_COORD_3
    case 0x0D97: // VERTEX_3
        return 3;
    case 0x0D94: // TEXTURE_COORD_2
        return 2;
    default:
        return 1;
    }
}

static inline int64_t wb_map1_count(GLenum target, GLint stride, GLint order)
{
    if (order < 1 || stride < 1)
        return 0;
    return (int64_t)(order - 1) * stride + wb_map_k(target);
}

static inline int64_t wb_map2_count(GLenum target, GLint ustride, GLint uorder, GLint vstride, GLint vorder)
{
    if (uorder < 1 || vorder < 1 || ustride < 1 || vstride < 1)
        return 0;
    return (int64_t)(uorder - 1) * ustride + (int64_t)(vorder - 1) * vstride + wb_map_k(target);
}

// Compatibility profile: client-side vertex / index arrays. Before a draw the command is sent as a
// probe (id bit 30, reply wanted); the server answers the client memory ranges the draw reads that
// it does not have yet (u64 address, u64 length pairs); they are sent with __clientData and the
// probe is repeated (indices first, then the vertices they reference) until nothing is missing.
static const uint32_t WB_PROBE = 0x40000000u;

static inline bool wb_compat(void)
{
    return g_cur->compat;
}

static bool wb_client_probe(void);
static const void *wb_client_indices(GLsizei count, GLenum type, const void *indices, GLuint *tmp);
static void wb_client_indices_done(GLuint tmp);
static const void *const *wb_client_multi_indices(const GLsizei *count, GLenum type, const void *const *indices, GLsizei drawcount,
                                                  GLuint *tmp, std::vector<const void *> &offsets);

static void (*g_flushHooks[4])(int finish) = {};
static inline void wb_flush_hook(int finish)
{
    for (auto hook : g_flushHooks)
        if (hook)
            hook(finish);
}

static int64_t wb_pixel_size(int dims, int64_t w, int64_t h, int64_t d, GLenum format, GLenum type);
static int wb_unpack_bound(void);
static void wb_unimpl(uint32_t id, uint32_t why);

#include "../gen/glstubs.inc"

// Core profile client-side index arrays (glDrawElements* with no GL_ELEMENT_ARRAY_BUFFER bound, accepted by
// drivers; e.g. piglit arb_shader_draw_parameters-drawid-single-draw): uploaded to a temporary element buffer
// of the bound vertex array for the draw. Buffer offsets are below 4 GiB, so only larger values can be client
// pointers (checked against the binding with one round trip).
static const void *wb_client_indices(GLsizei count, GLenum type, const void *indices, GLuint *tmp)
{
    *tmp = 0;
    if ((uint64_t)(uintptr_t)indices < ((uint64_t)1 << 32) || count <= 0)
        return indices;
    const size_t size = type == 0x1401 ? 1 : type == 0x1403 ? 2 : type == 0x1405 ? 4 : 0;
    if (!size)
        return indices;
    GLint vao = 0, bound = 0;
    s_glGetIntegerv(0x85B5 /* GL_VERTEX_ARRAY_BINDING */, &vao);
    s_glGetIntegerv(0x8895 /* GL_ELEMENT_ARRAY_BUFFER_BINDING */, &bound);
    if (!vao || bound)
        return indices;
    s_glGenBuffers(1, tmp);
    s_glBindBuffer(0x8893 /* GL_ELEMENT_ARRAY_BUFFER */, *tmp);
    s_glBufferData(0x8893, (GLsizeiptr)(size * (size_t)count), indices, 0x88E0 /* GL_STREAM_DRAW */);
    return nullptr;
}

// glMultiDrawElements* with client-side index arrays: every array goes into one temporary element buffer and
// the draws use offsets into it (one command: gl_DrawID counts the draws).
static const void *const *wb_client_multi_indices(const GLsizei *count, GLenum type, const void *const *indices, GLsizei drawcount,
                                                  GLuint *tmp, std::vector<const void *> &offsets)
{
    *tmp = 0;
    if (!count || !indices || drawcount <= 0)
        return indices;
    const size_t size = type == 0x1401 ? 1 : type == 0x1403 ? 2 : type == 0x1405 ? 4 : 0;
    if (!size)
        return indices;
    bool client = false;
    for (GLsizei i = 0; i < drawcount; i++)
    {
        if (count[i] < 0)
            return indices;
        if ((uint64_t)(uintptr_t)indices[i] >= ((uint64_t)1 << 32))
            client = true;
    }
    if (!client)
        return indices;
    GLint vao = 0, bound = 0;
    s_glGetIntegerv(0x85B5 /* GL_VERTEX_ARRAY_BINDING */, &vao);
    s_glGetIntegerv(0x8895 /* GL_ELEMENT_ARRAY_BUFFER_BINDING */, &bound);
    if (!vao || bound)
        return indices;
    std::vector<uint8_t> all;
    offsets.resize((size_t)drawcount);
    for (GLsizei i = 0; i < drawcount; i++)
    {
        offsets[(size_t)i] = (const void *)(uintptr_t)all.size();
        const uint8_t *src = (const uint8_t *)indices[i];
        if (src && count[i] > 0)
            all.insert(all.end(), src, src + size * (size_t)count[i]);
    }
    if (all.empty())
        all.resize(4);
    s_glGenBuffers(1, tmp);
    s_glBindBuffer(0x8893 /* GL_ELEMENT_ARRAY_BUFFER */, *tmp);
    s_glBufferData(0x8893, (GLsizeiptr)all.size(), all.data(), 0x88E0 /* GL_STREAM_DRAW */);
    return offsets.data();
}

static void wb_client_indices_done(GLuint tmp)
{
    s_glBindBuffer(0x8893, 0);
    s_glDeleteBuffers(1, &tmp);
}

static bool wb_isFlush(uint32_t id)
{
    return id == WB_ID_glFlush;
}

// Queries that change nothing (see CACHEABLE_QUERIES in server.mjs; glGetError only clears error flags).
static bool wb_pureQuery(uint32_t id)
{
    switch (id)
    {
    case WB_ID_glGetError:
    case WB_ID_glGetActiveUniform:
    case WB_ID_glGetActiveUniformName:
    case WB_ID_glGetActiveUniformsiv:
    case WB_ID_glGetUniformLocation:
    case WB_ID_glGetActiveAttrib:
    case WB_ID_glGetAttribLocation:
    case WB_ID_glGetUniformIndices:
    case WB_ID_glGetActiveUniformBlockiv:
    case WB_ID_glGetActiveUniformBlockName:
    case WB_ID_glGetUniformBlockIndex:
    case WB_ID_glGetProgramResourceIndex:
    case WB_ID_glGetProgramResourceName:
    case WB_ID_glGetProgramResourceiv:
    case WB_ID_glGetProgramResourceLocation:
    case WB_ID_glGetProgramResourceLocationIndex:
    case WB_ID_glGetProgramInterfaceiv:
    case WB_ID_glGetFragDataLocation:
    case WB_ID_glGetFragDataIndex:
    case WB_ID_glGetProgramiv:
        return true;
    default:
        return false;
    }
}

static bool wb_isGetError(uint32_t id)
{
    return id == WB_ID_glGetError;
}

static bool wb_client_probe(void)
{
    const uint64_t n = wb_call();
    std::vector<uint8_t> v;
    wb_out_vec(v);
    wb_done();
    if (n == 0 || v.size() < n * 16)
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

static void wb_unimpl(uint32_t id, uint32_t why)
{
    wb_begin(WB_ID___unimpl);
    wb_u(id);
    wb_u(why);
    wb_end();
}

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

static int wb_unpack_bound(void)
{
    wb_begin(WB_ID___unpackBound);
    const uint64_t r = wb_call();
    wb_done();
    return (int)r;
}

static void pushPersistent(Connection *c)
{
    c->inPersistentSync = true;
    // AMD_pinned_memory: the changed range of each pinned buffer's memory (glNamedBufferSubData).
    for (auto &e : c->pinned)
    {
        Connection::Pinned &p = e.second;
        if (p.size <= 0 || memcmp(p.ptr, p.synced.data(), (size_t)p.size) == 0)
            continue;
        int64_t first = 0, last = p.size;
        while (first < p.size && p.ptr[first] == p.synced[(size_t)first])
            first++;
        while (last > first && p.ptr[last - 1] == p.synced[(size_t)last - 1])
            last--;
        wb_begin(WB_ID_glNamedBufferSubData);
        wb_u(e.first);
        wb_i(first);
        wb_i(last - first);
        wb_data(p.ptr + first, (size_t)(last - first));
        wb_end();
        memcpy(p.synced.data() + first, p.ptr + first, (size_t)(last - first));
    }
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

// GPU results reach persistent mappings (also write-only ones, which applications read after a fence on real
// drivers); the server answers nothing when the buffer did not change since the last pull.
static void pullPersistent(Connection *c)
{
    const uint32_t id = c->lastSyncId;
    const bool syncPoint = id == WB_ID_glFinish || id == WB_ID_glClientWaitSync || id == WB_ID_glGetSynciv;
    c->inPersistentSync = true;
    for (auto &e : c->maps)
    {
        Mapping &m = e.second;
        // Read mappings: after every synchronous call (it waits for the commands before it); write-only ones at
        // the synchronization calls.
        if (!m.persistent || m.length <= 0 || (!syncPoint && !(m.access & GL_MAP_READ_BIT)))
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
    if (it->second.memfd >= 0)
    {
        munmap(it->second.base, it->second.mapSize);
        close(it->second.memfd);
    }
    else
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

static void s_glSelectBuffer(GLsizei size, GLuint *buffer)
{
    if (!wb_ready())
        return;
    if (!wb_impl(WB_ID_glSelectBuffer)) { wb_unimpl(WB_ID_glSelectBuffer, 1); return; }
    wb_begin(WB_ID_glSelectBuffer);
    wb_i(size);
    wb_u((uint64_t)(uintptr_t)buffer);
    const uint64_t r = wb_call();
    wb_out(nullptr, 0);
    wb_done();
    if (r == 1) { g_cur->selectBuf = buffer; g_cur->selectSize = size; }
}

static void s_glFeedbackBuffer(GLsizei size, GLenum type, GLfloat *buffer)
{
    if (!wb_ready())
        return;
    if (!wb_impl(WB_ID_glFeedbackBuffer)) { wb_unimpl(WB_ID_glFeedbackBuffer, 1); return; }
    wb_begin(WB_ID_glFeedbackBuffer);
    wb_i(size);
    wb_u(type);
    wb_u((uint64_t)(uintptr_t)buffer);
    const uint64_t r = wb_call();
    wb_out(nullptr, 0);
    wb_done();
    if (r == 1) { g_cur->feedbackBuf = buffer; g_cur->feedbackSize = size; }
}

/** The values of the selection / feedback mode being left: [u32 kind (1 select, 2 feedback)] + 4-byte values. */
static GLint s_glRenderMode(GLenum mode)
{
    if (!wb_ready())
        return 0;
    if (!wb_impl(WB_ID_glRenderMode)) { wb_unimpl(WB_ID_glRenderMode, 1); return 0; }
    wb_begin(WB_ID_glRenderMode);
    wb_u(mode);
    const uint64_t r = wb_call();
    std::vector<uint8_t> v;
    wb_out_vec(v);
    wb_done();
    Connection *c = g_cur;
    if (v.size() >= 4) {
        uint32_t kind;
        memcpy(&kind, v.data(), 4);
        const size_t n = (v.size() - 4) / 4;
        if (kind == 1 && c->selectBuf)
            memcpy(c->selectBuf, v.data() + 4, std::min<size_t>(n, (size_t)std::max(0, (int)c->selectSize)) * 4);
        else if (kind == 2 && c->feedbackBuf)
            memcpy(c->feedbackBuf, v.data() + 4, std::min<size_t>(n, (size_t)std::max(0, (int)c->feedbackSize)) * 4);
    }
    return (GLint)(int32_t)r;
}

static const GLubyte *s_glGetString(GLenum name)
{
    if (!wb_ready())
        return nullptr;
    wb_begin(WB_ID_glGetString);
    wb_u(name);
    const uint64_t r = wb_call();
    std::vector<uint8_t> v;
    wb_out_vec(v);
    wb_done();
    return cacheString((uint64_t)name << 32, r, v);
}

static const GLubyte *s_glGetStringi(GLenum name, GLuint index)
{
    if (!wb_ready())
        return nullptr;
    wb_begin(WB_ID_glGetStringi);
    wb_u(name);
    wb_u(index);
    const uint64_t r = wb_call();
    std::vector<uint8_t> v;
    wb_out_vec(v);
    wb_done();
    return cacheString(((uint64_t)name << 32) | (uint64_t)(index + 1u), r, v);
}

// glShaderSource (and glShaderSourceARB): like Mesa, the strings are read only for a shader object and count > 0
// (count < 0, names of programs / no object raise their errors without touching them); a NULL array is
// INVALID_VALUE, a NULL string INVALID_OPERATION.
static void s_glShaderSource(GLuint shader, GLsizei count, const GLchar *const *string, const GLint *length)
{
    if (!wb_ready())
        return;
    if (!wb_impl(WB_ID_glShaderSource))
    {
        wb_unimpl(WB_ID_glShaderSource, 1);
        return;
    }
    bool read = count > 0 && s_glIsShader(shader);
    if (read && !string)
    {
        count = -1;
        read  = false;
    }
    if (read)
        for (GLsizei i = 0; i < count; i++)
            if (!string[i])
            {
                wb_begin(WB_ID___raise);
                wb_u(GL_INVALID_OPERATION);
                wb_str("glShaderSource: a source string is NULL", -1);
                wb_end();
                return;
            }
    wb_begin(WB_ID_glShaderSource);
    wb_u((uint64_t)shader);
    wb_i((int64_t)count);
    if (read)
        wb_strv((int64_t)count, (const char *const *)string, length);
    else
        wb_i(0);
    wb_end();
}

static void *doMap(int named, GLuint object, int64_t offset, int64_t length, GLbitfield access, int whole)
{
    if (!wb_ready())
        return nullptr;
    // AMD_pinned_memory: a pinned buffer maps to the application's memory (written back by pushPersistent).
    if (!g_cur->pinned.empty())
    {
        const GLuint name = named ? object : bufName(object);
        auto pit          = g_cur->pinned.find(name);
        if (name && pit != g_cur->pinned.end())
        {
            if (whole)
                length = pit->second.size;
            if (offset < 0 || length < 0 || offset + length > pit->second.size)
            {
                wb_begin(WB_ID___raise);
                wb_u(0x0501 /* GL_INVALID_VALUE */);
                wb_str("glMapBufferRange: invalid range of a pinned buffer", -1);
                wb_end();
                return nullptr;
            }
            return pit->second.ptr + offset;
        }
    }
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
    const GLuint name  = (GLuint)info[0];
    const int64_t moff = (int64_t)info[1];
    Connection *c      = g_cur;
    auto old           = c->maps.find(name);
    if (old != c->maps.end())
        releaseMapping(c, old);
    // GL guarantees (pointer - offset) is aligned to GL_MIN_MAP_BUFFER_ALIGNMENT (64).
    const uint32_t acc = (uint32_t)info[2];
    const uint32_t coherentRead = GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT | GL_MAP_READ_BIT;
    // Persistent coherent read-only mappings: shared memory the server updates when GPU work completes (only
    // these pay; read-write ones are updated at synchronization points, as the client pushes its writes).
    int memfd       = -1;
    size_t mapSize  = (size_t)r + 128;
    uint8_t *base   = nullptr;
    if ((acc & coherentRead) == coherentRead && !(acc & GL_MAP_WRITE_BIT))
    {
        memfd = memfd_create("twilight-map", MFD_CLOEXEC);
        if (memfd >= 0 && ftruncate(memfd, (off_t)mapSize) == 0)
        {
            void *p = mmap(nullptr, mapSize, PROT_READ | PROT_WRITE, MAP_SHARED, memfd, 0);
            base    = p == MAP_FAILED ? nullptr : (uint8_t *)p;
        }
        if (!base && memfd >= 0)
        {
            close(memfd);
            memfd = -1;
        }
    }
    if (!base)
        base = (uint8_t *)calloc(1, mapSize);
    uint8_t *ptr  = (uint8_t *)(((uintptr_t)base + 63) & ~(uintptr_t)63) + (moff & 63);
    memcpy(ptr, data.data(), std::min<size_t>(data.size(), (size_t)r));
    if (memfd >= 0)
    {
        wb_begin(WB_ID___shareMapped);
        wb_u(name);
        wb_i((int64_t)getpid());
        wb_i(memfd);
        wb_i((int64_t)(ptr - base));
        const uint64_t shared = wb_call();
        wb_done();
        if (!shared && getenv("TWILIGHT_NATIVE_VERBOSE"))
            fprintf(stderr, "twilight native shim: the server cannot open the shared mapping of buffer %u\n", name);
    }
    Mapping &m   = c->maps[name];
    m.memfd      = memfd;
    m.mapSize    = mapSize;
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

static void *s_glMapBufferRange(GLenum target, GLintptr offset, GLsizeiptr length, GLbitfield access)
{
    return doMap(0, target, offset, length, access, 0);
}

static void *s_glMapBuffer(GLenum target, GLenum access)
{
    return doMap(0, target, 0, 0, access, 1);
}

static void *s_glMapNamedBufferRange(GLuint buffer, GLintptr offset, GLsizeiptr length, GLbitfield access)
{
    return doMap(1, buffer, offset, length, access, 0);
}

static void *s_glMapNamedBuffer(GLuint buffer, GLenum access)
{
    return doMap(1, buffer, 0, 0, access, 1);
}

// EXT_direct_state_access (named = 2: the server runs the EXT commands).
static void *s_glMapNamedBufferRangeEXT(GLuint buffer, GLintptr offset, GLsizeiptr length, GLbitfield access)
{
    return doMap(2, buffer, offset, length, access, 0);
}

static void *s_glMapNamedBufferEXT(GLuint buffer, GLenum access)
{
    return doMap(2, buffer, 0, 0, access, 1);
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
    if (c->pinned.count(name))
        return (GLboolean)1;
    auto it       = c->maps.find(name);
    // GL_MAP_FLUSH_EXPLICIT_BIT mappings of known contents (no invalidation, synchronized, not persistent) also
    // store their unflushed writes at unmap, as drivers mapping the buffer directly do (twilight's unmapBuffer).
    const uint32_t keepAll = GL_MAP_INVALIDATE_RANGE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT | GL_MAP_UNSYNCHRONIZED_BIT | GL_MAP_PERSISTENT_BIT;
    if (it != c->maps.end() && (it->second.access & GL_MAP_WRITE_BIT) &&
        (!(it->second.access & GL_MAP_FLUSH_EXPLICIT_BIT) || !(it->second.access & keepAll)))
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

// AMD_pinned_memory: glBufferData on GL_EXTERNAL_VIRTUAL_MEMORY_BUFFER_AMD pins the application memory `data`.
static void s_glBufferData(GLenum target, GLsizeiptr size, const void *data, GLenum usage)
{
    if (!wb_ready())
        return;
    Connection *c = g_cur;
    // A buffer specified again is no longer pinned.
    if (!c->pinned.empty())
        c->pinned.erase(bufName(target));
    wb_begin(WB_ID_glBufferData);
    wb_u((uint64_t)target);
    wb_i((int64_t)size);
    wb_data(data, data && size > 0 ? (size_t)size : 0);
    wb_u((uint64_t)usage);
    wb_end();
    if (target == 0x9160 /* GL_EXTERNAL_VIRTUAL_MEMORY_BUFFER_AMD */ && data && size > 0)
    {
        const GLuint name = bufName(target);
        if (name)
        {
            Connection::Pinned &p = c->pinned[name];
            p.ptr                 = (uint8_t *)data;
            p.size                = (int64_t)size;
            p.synced.assign((const uint8_t *)data, (const uint8_t *)data + size);
        }
    }
}

static void s_glDeleteBuffers(GLsizei n, const GLuint *buffers)
{
    if (!wb_ready())
        return;
    if (buffers && n > 0)
        for (GLsizei i = 0; i < n; i++)
            g_cur->pinned.erase(buffers[i]);
    wb_begin(WB_ID_glDeleteBuffers);
    wb_i((int64_t)n);
    wb_data(buffers, buffers && n > 0 ? (size_t)n * 4 : 0);
    wb_end();
}

static GLboolean s_glUnmapBuffer(GLenum target)
{
    if (!wb_ready())
        return 0;
    return doUnmap(WB_ID_glUnmapBuffer, target, bufName(target));
}

static GLboolean s_glUnmapNamedBuffer(GLuint buffer)
{
    if (!wb_ready())
        return 0;
    return doUnmap(WB_ID_glUnmapNamedBuffer, buffer, buffer);
}

static GLboolean s_glUnmapNamedBufferEXT(GLuint buffer)
{
    if (!wb_ready())
        return 0;
    return doUnmap(WB_ID_glUnmapNamedBufferEXT, buffer, buffer);
}

static void s_glFlushMappedBufferRange(GLenum target, GLintptr offset, GLsizeiptr length)
{
    if (!wb_ready())
        return;
    writeMapped(bufName(target), offset, length);
    wb_begin(WB_ID_glFlushMappedBufferRange);
    wb_u(target);
    wb_i(offset);
    wb_i(length);
    wb_end();
}

static void s_glFlushMappedNamedBufferRange(GLuint buffer, GLintptr offset, GLsizeiptr length)
{
    if (!wb_ready())
        return;
    writeMapped(buffer, offset, length);
    wb_begin(WB_ID_glFlushMappedNamedBufferRange);
    wb_u(buffer);
    wb_i(offset);
    wb_i(length);
    wb_end();
}

static void s_glFlushMappedNamedBufferRangeEXT(GLuint buffer, GLintptr offset, GLsizeiptr length)
{
    if (!wb_ready())
        return;
    writeMapped(buffer, offset, length);
    wb_begin(WB_ID_glFlushMappedNamedBufferRangeEXT);
    wb_u(buffer);
    wb_i(offset);
    wb_i(length);
    wb_end();
}

static void bufferPointer(uint32_t id, GLuint arg, GLenum pname, void **params)
{
    if (!wb_ready())
        return;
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

static void s_glGetBufferPointerv(GLenum target, GLenum pname, void **params)
{
    bufferPointer(WB_ID_glGetBufferPointerv, target, pname, params);
}

static void s_glGetNamedBufferPointerv(GLuint buffer, GLenum pname, void **params)
{
    bufferPointer(WB_ID_glGetNamedBufferPointerv, buffer, pname, params);
}

static void s_glGetNamedBufferPointervEXT(GLuint buffer, GLenum pname, void **params)
{
    bufferPointer(WB_ID_glGetNamedBufferPointervEXT, buffer, pname, params);
}

static void s_glGetPointerv(GLenum pname, void **params)
{
    if (!wb_ready())
        return;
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
    else
        *params = (void *)(uintptr_t)r; // the pointer value twilight stored (client arrays: the client's pointer)
}

static void s_glDebugMessageCallback(GLDEBUGPROC callback, const void *userParam)
{
    if (!wb_ready())
        return;
    wb_begin(WB_ID_glDebugMessageCallback);
    wb_u(callback ? 1 : 0);
    wb_end();
    g_cur->debugCallback  = callback;
    g_cur->debugUserParam = userParam;
}

// ---------------------------------------------------------------------------
// Connection management
// ---------------------------------------------------------------------------

void (*lookup(const char *name))(void)
{
    static std::unordered_map<std::string, void (*)(void)> table;
    if (table.empty())
        for (const StubEntry &e : s_stubs)
            table[e.name] = e.func;
    auto it = table.find(name);
    return it != table.end() ? it->second : nullptr;
}

// Pool lease: held for the life of the process (closed on exit / crash).
static int g_leaseFd = -1;
static std::string g_socketPath;

static std::string chooseSocket(void)
{
    // Threads creating their first contexts at once lease one server for the process.
    static std::mutex lock;
    std::lock_guard<std::mutex> g(lock);
    if (!g_socketPath.empty())
        return g_socketPath;
    const char *single = getenv("TWILIGHT_NATIVE_SOCKET");
    const char *pool   = getenv("TWILIGHT_NATIVE_POOL");
    if (pool && *pool)
    {
        int n = 0;
        std::string sizeFile = std::string(pool) + "/size";
        if (FILE *f = fopen(sizeFile.c_str(), "r"))
        {
            if (fscanf(f, "%d", &n) != 1)
                n = 0;
            fclose(f);
        }
        if (n <= 0)
            fatal("TWILIGHT_NATIVE_POOL: cannot read <pool>/size (is tools/native/pool.mjs running?)");
        const int start = (int)(getpid() % n);
        for (int pass = 0; pass < 2 && g_leaseFd < 0; pass++)
        {
            for (int k = 0; k < n; k++)
            {
                const int i         = (start + k) % n;
                std::string lockPath = std::string(pool) + "/" + std::to_string(i) + ".lock";
                int fd               = ::open(lockPath.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0666);
                if (fd < 0)
                    continue;
                // First pass: any free server. Second pass: wait for "our" server.
                if (pass == 1 && k > 0)
                {
                    ::close(fd);
                    break;
                }
                int r;
                do
                    r = flock(fd, pass == 0 ? (LOCK_EX | LOCK_NB) : LOCK_EX);
                while (r < 0 && errno == EINTR);
                if (r == 0)
                {
                    g_leaseFd    = fd;
                    g_socketPath = std::string(pool) + "/" + std::to_string(i) + ".sock";
                    break;
                }
                ::close(fd);
            }
        }
        if (g_leaseFd < 0)
            fatal("cannot lease a server from TWILIGHT_NATIVE_POOL");
        return g_socketPath;
    }
    g_socketPath = single && *single ? single : "/tmp/twilight-native.sock";
    return g_socketPath;
}

static std::string processInfo(void)
{
    std::string s = "pid=" + std::to_string(getpid()) + " cmd=";
    if (FILE *f = fopen("/proc/self/cmdline", "rb"))
    {
        char buf[4096];
        size_t n = fread(buf, 1, sizeof(buf), f);
        fclose(f);
        for (size_t i = 0; i < n; i++)
            s += buf[i] ? buf[i] : ' ';
        while (!s.empty() && s.back() == ' ')
            s.pop_back();
    }
    return s;
}

Connection *connect(const ContextParams &p)
{
    int fd   = -1;
    void *ip = nullptr;
    if (useInproc())
    {
        const InprocApi *api = inprocApi();
        if (!api || !(ip = engineCall([&] { return api->open(); })))
            return nullptr;
    }
    else
    {
        const std::string path = chooseSocket();
        fd                     = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd < 0)
            fatal("socket() failed");
        sockaddr_un addr;
        memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
        int tries = 0;
        while (::connect(fd, (sockaddr *)&addr, sizeof(addr)) < 0)
        {
            if (++tries > 1200)
                fatal("cannot connect to the twilight server (is tools/native/server.mjs running?)");
            usleep(100000);
        }
        int sz = 4 << 20;
        setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sz, sizeof(sz));
        setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &sz, sizeof(sz));
    }

    Connection *c       = new Connection();
    c->fd               = fd;
    c->ip               = ip;
    c->msgStart         = 0;
    c->rpos             = 0;
    c->nDebug           = 0;
    c->debugCallback    = nullptr;
    c->debugUserParam   = nullptr;
    c->calls            = 0;
    c->roundTrips       = 0;
    c->persistentMaps   = 0;
    c->inPersistentSync = false;
    c->lastSyncId       = 0;
    // Client-side arrays: compatibility profile and OpenGL ES contexts.
    c->compat           = (p.profile == PROFILE_COMPAT && p.api == API_GL) || p.api == API_GLES;
    c->out.reserve(FLUSH_THRESHOLD * 2);

    Connection *prev = g_cur;
    g_cur            = c;
    const std::string info = processInfo();
    wb_begin(WB_ID___create);
    wb_i(p.width);
    wb_i(p.height);
    wb_i(p.red);
    wb_i(p.green);
    wb_i(p.blue);
    wb_i(p.alpha);
    wb_i(p.depth);
    wb_i(p.stencil);
    wb_i(p.samples);
    wb_i(p.major);
    wb_i(p.minor);
    wb_i(p.profile);
    wb_i(p.flags);
    wb_i(p.api);
    wb_str(info.c_str(), -1);
    wb_i(p.share ? p.share->serverId : 0);
    wb_i(p.doubleBuffered == 2 ? 0 : 1);
    wb_i(p.accumBits);
    const int64_t ok = (int64_t)wb_call();
    wb_out_vec(c->implemented);
    wb_done();
    g_cur = prev;
    if (ok <= 0)
    {
        if (c->ip)
            engineCall([&] { inprocApi()->close(c->ip); });
        else
            ::close(fd);
        delete c;
        return nullptr;
    }
    c->serverId   = (int)ok;
    c->shareGroup = p.share && p.share->shareGroup ? p.share->shareGroup : std::make_shared<std::atomic<int>>(0);
    (*c->shareGroup)++;
    g_liveConns++;
    return c;
}

void disconnect(Connection *c)
{
    if (!c)
        return;
    if (getenv("TWILIGHT_NATIVE_STATS"))
        fprintf(stderr, "twilight native shim: %llu calls, %llu round trips, %llu answered locally\n", (unsigned long long)c->calls,
                (unsigned long long)c->roundTrips, (unsigned long long)c->cacheHits);
    flushOut(c);
    if (g_cur == c)
        g_cur = nullptr;
    if (c->ip)
        engineCall([&] { inprocApi()->close(c->ip); });
    else
        ::close(c->fd);
    g_liveConns--;
    if (c->shareGroup)
        (*c->shareGroup)--;
    while (!c->maps.empty())
        releaseMapping(c, c->maps.begin());
    delete c;
}

void makeCurrent(Connection *c)
{
    // Switching contexts: the commands of the previous one are executed before the next one's (implicit flush).
    if (g_cur && g_cur != c && c)
        sync(g_cur);
    else if (g_cur && g_cur != c)
        flushOut(g_cur);
    g_cur = c;
}

void makeCurrentAfterFork(void)
{
    g_cur = nullptr;
}

Connection *getCurrent(void)
{
    return g_cur;
}

// Runs fn with c temporarily current on this thread.
template <typename F> static void withConnection(Connection *c, F fn)
{
    if (!c)
        return;
    Connection *prev = g_cur;
    g_cur            = c;
    fn();
    g_cur = prev;
}

void sync(Connection *c)
{
    withConnection(c, [&] {
        wb_begin(WB_ID___sync);
        wb_call();
        wb_done();
    });
}

void bindSurfaces(Connection *c, int draw, int drawW, int drawH, int read, int readW, int readH, bool init, int drawCfg, int readCfg)
{
    withConnection(c, [&] {
        wb_begin(WB_ID___bindSurface);
        wb_i(draw);
        wb_i(drawW);
        wb_i(drawH);
        wb_i(read);
        wb_i(readW);
        wb_i(readH);
        // (init bit 0; drawable configurations in bits 1-12 and 13-24)
        wb_i((init ? 1 : 0) | (drawCfg & 0xfff) << 1 | (readCfg & 0xfff) << 13);
        wb_end();
    });
}

void destroySurface(Connection *c, int id)
{
    withConnection(c, [&] {
        wb_begin(WB_ID___destroySurface);
        wb_i(id);
        wb_end();
    });
}

int newSurfaceId(void)
{
    static std::atomic<int> next{1};
    return next++;
}

bool readSurface(Connection *c, int id, bool front, std::vector<uint8_t> &pixels, int *width, int *height)
{
    bool ok = false;
    withConnection(c, [&] {
        wb_begin(WB_ID___readSurface);
        wb_i(id);
        wb_i(front ? 1 : 0);
        const uint64_t r = wb_call();
        wb_out_vec(pixels);
        wb_done();
        *width  = (int)(r >> 16);
        *height = (int)(r & 0xffff);
        ok      = r != 0 && pixels.size() >= (size_t)*width * (size_t)*height * 4;
    });
    return ok;
}

int64_t eglImageOp(Connection *via, int op, Connection *source, unsigned target, unsigned name, int level)
{
    int64_t r = 0;
    if (source && source != via)
        sync(source); // (the source context's commands come first)
    withConnection(via, [&] {
        wb_begin(WB_ID___eglImage);
        wb_i(op);
        wb_i(source ? source->serverId : 0);
        wb_u(target);
        wb_u(name);
        wb_i(level);
        r = (int64_t)wb_call();
        wb_done();
    });
    return r;
}

void writeSurface(Connection *c, int id, bool front, int width, int height, const uint8_t *pixels)
{
    withConnection(c, [&] {
        wb_begin(WB_ID___writeSurface);
        wb_i(id);
        wb_i(front ? 1 : 0);
        wb_i(width);
        wb_i(height);
        wb_data(pixels, (size_t)width * (size_t)height * 4);
        wb_end();
    });
}

void setSurface(Connection *c, int width, int height)
{
    withConnection(c, [&] {
        wb_begin(WB_ID___surface);
        wb_i(width);
        wb_i(height);
        wb_end();
    });
}

void swapBuffers(Connection *c, bool exchange)
{
    withConnection(c, [&] {
        wb_begin(WB_ID___swap);
        wb_i(exchange ? 1 : 0);
        wb_end();
        flushOut(c);
    });
}

void setFlushHook(void (*hook)(int finish))
{
    for (auto &h : g_flushHooks)
        if (!h || h == hook)
        {
            h = hook;
            return;
        }
}

void finish(Connection *c)
{
    withConnection(c, [&] { s_glFinish(); });
}

void flush(Connection *c)
{
    if (c)
        flushOut(c);
}

} // namespace wgpunative
