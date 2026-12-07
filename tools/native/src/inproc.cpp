/*-------------------------------------------------------------------------
 * twilight native shim: in-process engine (libtwilight-inproc.so).
 *
 * Embeds Node (libnode) in the program and runs tools/native/server.mjs in it, so
 * GL calls reach twilight through function calls instead of a Unix socket to a
 * separate server process. The shim's wire format is kept: bridge.cpp hands the
 * encoded commands to twilight_inproc_write(), which passes them to the
 * server's connection handler synchronously; replies are appended to the
 * connection's input by a native function the handler calls, and
 * twilight_inproc_read() runs the event loop (asynchronous readbacks: Dawn
 * callbacks, promise continuations) until the reply is there.
 *
 * Node runs on the threads that call GL: every entry takes the engine lock and
 * a v8::Locker (contexts current on different threads are serialized).
 *
 * Environment: TWILIGHT_ROOT (repository holding dist/ and node_modules; default
 * the tree the shim was built from), TWILIGHT_NATIVE_VERBOSE.
 *-------------------------------------------------------------------------*/

#include <node.h>
#include <node_buffer.h>
#include <uv.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include <string>
#include <vector>

#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>

#ifndef TWILIGHT_ROOT_DEFAULT
#define TWILIGHT_ROOT_DEFAULT "."
#endif

#define EXPORT extern "C" __attribute__((visibility("default")))

namespace
{

struct Conn
{
    v8::Global<v8::Object> handle;
    std::vector<uint8_t> in;
    size_t rpos = 0;
};

struct Engine
{
    std::shared_ptr<node::InitializationResult> init;
    std::unique_ptr<node::CommonEnvironmentSetup> setup;
    node::MultiIsolatePlatform *platform = nullptr;
    v8::Isolate *isolate                  = nullptr;
    v8::Global<v8::Object> api; // globalThis.__twilightInproc
    bool failed                           = false;
};

std::recursive_mutex g_lock;
Engine *g_engine = nullptr;
std::atomic<int> g_open{0};
std::atomic<bool> g_exiting{false};
// The shim's markers of engine activity on a thread (EGL calls of drivers inside the engine go to the system EGL).
void (*g_enter)(void) = nullptr;
void (*g_leave)(void) = nullptr;

[[noreturn]] void fatal(const char *what)
{
    fprintf(stderr, "twilight in-process engine: %s\n", what);
    fflush(stderr);
    _exit(70);
}

// Runs the event loop once and the platform's pending tasks (the work Node's SpinEventLoop does per iteration).
bool spinOnce(Engine *e)
{
    // Blocks until an event (GPU completions arrive through Dawn's polling or wake-ups) unless nothing is pending.
    const int more = uv_run(e->setup->event_loop(), UV_RUN_ONCE);
    e->platform->DrainTasks(e->isolate);
    return more != 0 || uv_loop_alive(e->setup->event_loop());
}

v8::Local<v8::Value> getProp(v8::Isolate *iso, v8::Local<v8::Object> o, const char *name)
{
    v8::Local<v8::Context> ctx = iso->GetCurrentContext();
    return o->Get(ctx, v8::String::NewFromUtf8(iso, name).ToLocalChecked()).ToLocalChecked();
}

// The native reply sink of a connection: write(bytes) appends to Conn::in.
void nativeWrite(const v8::FunctionCallbackInfo<v8::Value> &info)
{
    Conn *c = (Conn *)info.Data().As<v8::External>()->Value();
    if (info.Length() < 1 || !info[0]->IsArrayBufferView())
        return;
    v8::Local<v8::ArrayBufferView> view = info[0].As<v8::ArrayBufferView>();
    const size_t n                      = view->ByteLength();
    const size_t at                     = c->in.size();
    c->in.resize(at + n);
    view->CopyContents(c->in.data() + at, n);
}

Engine *engine(void)
{
    if (g_engine)
        return g_engine->failed ? nullptr : g_engine;
    Engine *e = g_engine = new Engine();
    // Native addons (Dawn's dawn.node) resolve the Node-API functions globally, as in the node executable: libnode's
    // symbols must be global (this library was loaded RTLD_LOCAL).
    Dl_info info;
    if (dladdr((void *)&napi_create_error, &info) && info.dli_fname)
        dlopen(info.dli_fname, RTLD_NOW | RTLD_GLOBAL | RTLD_NOLOAD);
    std::vector<std::string> args = {"twilight-inproc"};
    e->init = node::InitializeOncePerProcess(
        args, {node::ProcessInitializationFlags::kNoStdioInitialization, node::ProcessInitializationFlags::kNoDefaultSignalHandling,
               node::ProcessInitializationFlags::kDisableNodeOptionsEnv, node::ProcessInitializationFlags::kNoAdjustResourceLimits,
               node::ProcessInitializationFlags::kNoUseLargePages, node::ProcessInitializationFlags::kNoPrintHelpOrVersionOutput,
               node::ProcessInitializationFlags::kDisableCLIOptions});
    if (e->init->early_return())
    {
        for (const std::string &err : e->init->errors())
            fprintf(stderr, "twilight in-process engine: %s\n", err.c_str());
        e->failed = true;
        return nullptr;
    }
    e->platform = e->init->platform();
    std::vector<std::string> errors;
    e->setup = node::CommonEnvironmentSetup::Create(e->platform, &errors, e->init->args(), e->init->exec_args());
    if (!e->setup)
    {
        for (const std::string &err : errors)
            fprintf(stderr, "twilight in-process engine: %s\n", err.c_str());
        e->failed = true;
        return nullptr;
    }
    e->isolate = e->setup->isolate();
    node::Environment *env = e->setup->env();
    // process.exit() must not end the program.
    node::SetProcessExitHandler(env, [](node::Environment *env, int code) {
        (void)code;
        node::Stop(env);
    });
    std::string root = getenv("TWILIGHT_ROOT") ? getenv("TWILIGHT_ROOT") : TWILIGHT_ROOT_DEFAULT;
    {
        v8::Locker locker(e->isolate);
        v8::Isolate::Scope isolateScope(e->isolate);
        v8::HandleScope handleScope(e->isolate);
        v8::Context::Scope contextScope(e->setup->context());
        // The server module is an ES module with top-level await: imported from a CommonJS file (dynamic import works
        // there), which records the outcome in globalThis.__twilightInproc.
        std::string src = "globalThis.__twilightInproc = { ready: false, error: null, tick() {} };\n"
                          "const root = " + std::string("'") + root + "';\n"
                          "process.env.TWILIGHT_ROOT = root;\n"
                          "const req = require('module').createRequire(root + '/tools/native/');\n"
                          "req(root + '/tools/native/inproc-boot.cjs');\n";
        v8::MaybeLocal<v8::Value> r = node::LoadEnvironment(env, src.c_str());
        if (r.IsEmpty())
        {
            fprintf(stderr, "twilight in-process engine: cannot start Node\n");
            e->failed = true;
            return nullptr;
        }
        v8::Local<v8::Object> global = e->setup->context()->Global();
        v8::Local<v8::Value> api     = getProp(e->isolate, global, "__twilightInproc");
        if (!api->IsObject())
        {
            e->failed = true;
            return nullptr;
        }
        e->api.Reset(e->isolate, api.As<v8::Object>());
        // Wait for the server module (device creation is asynchronous).
        for (;;)
        {
            v8::Local<v8::Object> o = e->api.Get(e->isolate);
            if (getProp(e->isolate, o, "ready")->IsTrue())
                break;
            v8::Local<v8::Value> err = getProp(e->isolate, o, "error");
            if (!err->IsNull() && !err->IsUndefined())
            {
                v8::String::Utf8Value s(e->isolate, err);
                fprintf(stderr, "twilight in-process engine: %s\n", *s ? *s : "server module failed");
                e->failed = true;
                return nullptr;
            }
            if (!spinOnce(e))
            {
                fprintf(stderr, "twilight in-process engine: the server module did not start\n");
                e->failed = true;
                return nullptr;
            }
        }
    }
    if (getenv("TWILIGHT_NATIVE_VERBOSE"))
        fprintf(stderr, "twilight in-process engine: Node %s, root %s\n", NODE_VERSION_STRING, root.c_str());
    return e;
}

struct Scope
{
    std::lock_guard<std::recursive_mutex> guard;
    v8::Locker locker;
    v8::Isolate::Scope isolateScope;
    v8::HandleScope handleScope;
    v8::Context::Scope contextScope;
    explicit Scope(Engine *e)
        : guard(g_lock), locker(e->isolate), isolateScope(e->isolate), handleScope(e->isolate), contextScope(e->setup->context())
    {
    }
};

// Calls method `name` of the connection handle (or the api object) with args, through node::MakeCallback (runs the
// microtasks and process.nextTick queue after it).
v8::Local<v8::Value> callMethod(Engine *e, v8::Local<v8::Object> self, const char *name, int argc, v8::Local<v8::Value> *argv)
{
    v8::Local<v8::Value> f = getProp(e->isolate, self, name);
    if (!f->IsFunction())
        fatal("server module API missing");
    node::async_context ac = {0, 0};
    v8::MaybeLocal<v8::Value> r = node::MakeCallback(e->isolate, self, f.As<v8::Function>(), argc, argv, ac);
    v8::Local<v8::Value> v;
    if (!r.ToLocal(&v))
        return v8::Undefined(e->isolate);
    return v;
}

// While the program does not call GL, asynchronous work still completes: GPU results reach persistent coherent
// mappings, Dawn callbacks run. A helper thread runs the event loop when the engine is idle.
void pumpLoop(void)
{
    while (!g_exiting.load())
    {
        usleep(g_open.load() ? 1000 : 20000);
        Engine *e = g_engine;
        if (!e || e->failed || !g_open.load() || g_exiting.load())
            continue;
        std::unique_lock<std::recursive_mutex> lk(g_lock, std::try_to_lock);
        if (!lk.owns_lock())
            continue;
        if (g_enter)
            g_enter();
        {
            v8::Locker locker(e->isolate);
            v8::Isolate::Scope isolateScope(e->isolate);
            v8::HandleScope handleScope(e->isolate);
            v8::Context::Scope contextScope(e->setup->context());
            uv_run(e->setup->event_loop(), UV_RUN_NOWAIT);
            e->platform->DrainTasks(e->isolate);
            callMethod(e, e->api.Get(e->isolate), "tick", 0, nullptr);
        }
        if (g_leave)
            g_leave();
    }
}

} // namespace

// Starts the engine (Node, the server module, the WebGPU device) ahead of the first context.
EXPORT int twilight_inproc_init(void)
{
    std::lock_guard<std::recursive_mutex> g(g_lock);
    return engine() ? 1 : 0;
}

EXPORT void twilight_inproc_hooks(void (*enter)(void), void (*leave)(void))
{
    g_enter = enter;
    g_leave = leave;
}

EXPORT void *twilight_inproc_open(void)
{
    std::lock_guard<std::recursive_mutex> g(g_lock);
    Engine *e = engine();
    if (!e)
        return nullptr;
    static bool pumping = false;
    if (!pumping && !getenv("TWILIGHT_INPROC_NO_PUMP"))
    {
        pumping = true;
        // A forked child cannot use the engine (its threads stay in the parent): contexts fail to be created there.
        pthread_atfork(nullptr, nullptr, [] {
            if (g_engine)
                g_engine->failed = true;
            g_open = 0;
        });
        atexit([] { g_exiting = true; });
        std::thread(pumpLoop).detach();
    }
    Scope s(e);
    Conn *c = new Conn();
    v8::Local<v8::Function> write =
        v8::Function::New(e->setup->context(), nativeWrite, v8::External::New(e->isolate, c)).ToLocalChecked();
    v8::Local<v8::Value> argv[1] = {write};
    v8::Local<v8::Value> h       = callMethod(e, e->api.Get(e->isolate), "connect", 1, argv);
    if (!h->IsObject())
    {
        delete c;
        return nullptr;
    }
    c->handle.Reset(e->isolate, h.As<v8::Object>());
    g_open++;
    return c;
}

EXPORT void twilight_inproc_write(void *conn, const uint8_t *p, size_t n)
{
    Engine *e = g_engine;
    Conn *c   = (Conn *)conn;
    Scope s(e);
    v8::Local<v8::Object> buf      = node::Buffer::Copy(e->isolate, (const char *)p, n).ToLocalChecked();
    v8::Local<v8::Value> argv[1] = {buf};
    callMethod(e, c->handle.Get(e->isolate), "data", 1, argv);
}

EXPORT void twilight_inproc_read(void *conn, uint8_t *p, size_t n)
{
    Engine *e = g_engine;
    Conn *c   = (Conn *)conn;
    Scope s(e);
    while (c->in.size() - c->rpos < n)
    {
        // Pending promise continuations and process.nextTick callbacks first (MakeCallback runs them on return).
        callMethod(e, e->api.Get(e->isolate), "tick", 0, nullptr);
        if (c->in.size() - c->rpos >= n)
            break;
        if (!spinOnce(e))
        {
            callMethod(e, e->api.Get(e->isolate), "tick", 0, nullptr);
            if (c->in.size() - c->rpos >= n)
                break;
            fatal("a reply never came (the engine is idle)");
        }
    }
    memcpy(p, c->in.data() + c->rpos, n);
    c->rpos += n;
    if (c->rpos == c->in.size())
    {
        c->in.clear();
        c->rpos = 0;
    }
    else if (c->rpos > (1u << 20) && c->rpos * 2 > c->in.size())
    {
        c->in.erase(c->in.begin(), c->in.begin() + (std::ptrdiff_t)c->rpos);
        c->rpos = 0;
    }
}

EXPORT void twilight_inproc_close(void *conn)
{
    Engine *e = g_engine;
    Conn *c   = (Conn *)conn;
    {
        Scope s(e);
        callMethod(e, c->handle.Get(e->isolate), "close", 0, nullptr);
        c->handle.Reset();
    }
    g_open--;
    delete c;
}
