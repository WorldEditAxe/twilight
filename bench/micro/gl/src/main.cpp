// glbench driver: option parsing, the measurement loop, JSON output, and one child process per benchmark so a crash, a hang or a
// lost device of one benchmark is that benchmark's result and nothing else's. The structure is that of vulkan/bench/src/main.cpp.
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <fstream>
#include <sstream>

#include "bench.h"

// ---------------------------------------------------------------------------------------------------------------
static std::string json_escape(const std::string& s) {
  std::string o;
  for (unsigned char ch : s) {
    switch (ch) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (ch < 0x20) o += fmt("\\u%04x", ch);
        else o += (char)ch;
    }
  }
  return o;
}

std::string result_json(const Result& r) {
  std::string j = "{";
  auto s = [&](const char* k, const std::string& v) { j += fmt("\"%s\":\"%s\",", k, json_escape(v).c_str()); };
  auto d = [&](const char* k, double v) { j += fmt("\"%s\":%.6g,", k, v); };
  s("bench", r.name);
  s("group", r.group);
  s("status", r.status);
  s("device", r.device);
  s("unit", r.unit);
  s("note", r.note);
  s("msg", r.msg);
  s("desc", r.desc);
  j += fmt("\"n\":%d,", r.n);
  d("wall_min", r.wall_min);
  d("wall_med", r.wall_med);
  d("wall_p95", r.wall_p95);
  d("gpu_min", r.gpu_min);
  d("gpu_med", r.gpu_med);
  d("rec_med", r.rec_med);
  d("sub_med", r.sub_med);
  d("first_ms", r.first_ms);
  d("work", r.work);
  d("thr_med", r.thr_med);
  d("thr_best", r.thr_best);
  d("thr_gpu", r.thr_gpu);
  j.back() = '}';
  return j;
}

static double json_num(const std::string& line, const char* key) {
  std::string k = std::string("\"") + key + "\":";
  size_t p = line.find(k);
  if (p == std::string::npos) return 0;
  return atof(line.c_str() + p + k.size());
}

static std::string json_str(const std::string& line, const char* key) {
  std::string k = std::string("\"") + key + "\":\"";
  size_t p = line.find(k);
  if (p == std::string::npos) return "";
  p += k.size();
  std::string o;
  for (; p < line.size() && line[p] != '"'; p++) {
    if (line[p] == '\\' && p + 1 < line.size()) {
      p++;
      o += line[p] == 'n' ? '\n' : line[p];
    } else o += line[p];
  }
  return o;
}

// ---------------------------------------------------------------------------------------------------------------
static double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  size_t k = (size_t)std::ceil(p * v.size());
  if (k > 0) k--;
  return v[std::min(k, v.size() - 1)];
}

Result run_bench(Ctx& c, const BenchInfo& info) {
  Result r;
  r.name = info.name;
  r.group = std::string(1, info.group);
  r.desc = info.desc;
  r.device = c.device_name;
  auto b = info.make();
  try {
    trace("setup");
    b->setup(c);
    c.check("setup");
    trace("first iteration");
    r.unit = b->unit;
    r.note = b->note;
    // iteration 0: run, validate against the CPU reference; nothing wrong is timed
    Sample s0;
    auto t = Clock::now();
    b->iterate(c, s0);
    r.first_ms = ms_since(t);
    c.check("the first iteration");
    trace("validate");
    b->validate(c);
    c.check("validation");
    trace("timing");
    r.unit = b->unit;   // a benchmark may refine these once it has seen its first result
    r.note = b->note;
    r.work = b->work;
    // warm-up (the first iteration was one); a slow first iteration is the only warm-up
    for (int i = 1; i < c.opt.warmup && r.first_ms < c.opt.cap * 500; i++) {
      Sample w;
      b->iterate(c, w);
    }
    std::vector<Sample> v;
    auto t0 = Clock::now();
    while ((int)v.size() < c.opt.repeat) {
      Sample s;
      auto ti = Clock::now();
      b->iterate(c, s);
      s.wall_ms = ms_since(ti);
      v.push_back(s);
      double el = ms_since(t0) / 1000;
      if ((int)v.size() >= c.opt.minrep && el >= c.opt.cap) break;
      if (el >= 3 * c.opt.cap) break;
    }
    c.check("the timed iterations");
    std::vector<double> wall, gpu, rec, sub;
    for (auto& s : v) {
      wall.push_back(s.wall_ms);
      if (s.gpu_ms > 0) gpu.push_back(s.gpu_ms);
      if (s.rec_ms >= 0) rec.push_back(s.rec_ms);
      if (s.sub_ms >= 0) sub.push_back(s.sub_ms);
    }
    r.n = (int)v.size();
    r.wall_min = *std::min_element(wall.begin(), wall.end());
    r.wall_med = percentile(wall, 0.5);
    r.wall_p95 = percentile(wall, 0.95);
    if (!gpu.empty()) {
      r.gpu_min = *std::min_element(gpu.begin(), gpu.end());
      r.gpu_med = percentile(gpu, 0.5);
      r.thr_gpu = r.work / (r.gpu_med / 1000);
    }
    if (!rec.empty()) r.rec_med = percentile(rec, 0.5);
    if (!sub.empty()) r.sub_med = percentile(sub, 0.5);
    r.thr_med = r.work / (r.wall_med / 1000);
    r.thr_best = r.work / (r.wall_min / 1000);
    r.status = "ok";
  } catch (const Unsupported& e) {
    r.status = "unsupported";
    r.msg = e.what();
  } catch (const std::exception& e) {
    r.status = "fail";
    r.msg = e.what();
  }
  try {
    c.release();
  } catch (...) {
  }
  return r;
}

// ---------------------------------------------------------------------------------------------------------------
struct Cli {
  Opts opt;
  std::string filter, groups = "ABC", json, logdir, child;
  bool list = false, info = false, isolate = true, quiet = false;
  double timeout = 150;
};

static bool glob(const char* p, const char* s) {
  if (!*p) return !*s;
  if (*p == '*') {
    for (const char* t = s;; t++) {
      if (glob(p + 1, t)) return true;
      if (!*t) return false;
    }
  }
  if (!*s) return false;
  return (*p == '?' || *p == *s) && glob(p + 1, s + 1);
}

static bool matches(const Cli& cli, const BenchInfo& b) {
  if (cli.groups.find(b.group) == std::string::npos) return false;
  if (cli.filter.empty()) return true;
  std::stringstream ss(cli.filter);
  std::string pat;
  while (std::getline(ss, pat, ',')) {
    if (pat.empty()) continue;
    if (pat.find_first_of("*?") == std::string::npos) {
      if (std::string(b.name).find(pat) != std::string::npos) return true;
    } else if (glob(pat.c_str(), b.name)) return true;
  }
  return false;
}

static void print_header(bool quiet) {
  if (quiet) return;
  printf("%-24s %-11s %9s %9s %9s %9s %12s  %s\n", "benchmark", "status", "wall med", "wall min", "wall p95", "gpu med", "throughput", "");
  printf("%-24s %-11s %9s %9s %9s %9s %12s  %s\n", "", "", "(ms)", "(ms)", "(ms)", "(ms)", "", "note");
  fflush(stdout);
}

static void print_row(const std::string& j) {
  std::string name = json_str(j, "bench"), status = json_str(j, "status"), unit = json_str(j, "unit"), note = json_str(j, "note"),
              msg = json_str(j, "msg");
  if (status == "ok") {
    double gpu = json_num(j, "gpu_med");
    printf("%-24s %-11s %9.3f %9.3f %9.3f %9s %9.3f %-8s %s\n", name.c_str(), status.c_str(), json_num(j, "wall_med"),
           json_num(j, "wall_min"), json_num(j, "wall_p95"), gpu > 0 ? fmt("%.3f", gpu).c_str() : "-", json_num(j, "thr_med"),
           unit.c_str(), note.c_str());
  } else {
    printf("%-24s %-11s %s\n", name.c_str(), status.c_str(), msg.substr(0, 150).c_str());
  }
  fflush(stdout);
}

static std::string self_path() {
  char buf[4096];
  ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
  return n > 0 ? std::string(buf, n) : "./glbench";
}

static std::string tail_of(const std::string& path, size_t n) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return "";
  size_t sz = (size_t)f.tellg();
  size_t from = sz > n ? sz - n : 0;
  f.seekg(from);
  std::string s(sz - from, '\0');
  f.read(&s[0], s.size());
  for (auto& ch : s)
    if (ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
  return s;
}

// one benchmark in a child process; returns its JSON line
static std::string run_child(const Cli& cli, const BenchInfo& b) {
  std::string self = self_path();
  int pfd[2];
  if (pipe(pfd) != 0) return "";
  std::string logfile;
  if (!cli.logdir.empty()) {
    mkdir(cli.logdir.c_str(), 0755);
    logfile = cli.logdir + "/" + b.name + ".log";
  }
  std::vector<std::string> args = {self, "--child", b.name, "--repeat", std::to_string(cli.opt.repeat), "--warmup",
                                   std::to_string(cli.opt.warmup), "--minrep", std::to_string(cli.opt.minrep), "--cap",
                                   fmt("%g", cli.opt.cap), "--scale", fmt("%g", cli.opt.scale)};
  if (!cli.opt.timers) args.push_back("--no-timers");
  pid_t pid = fork();
  if (pid == 0) {
    setpgid(0, 0);
    dup2(pfd[1], 1);
    close(pfd[0]);
    close(pfd[1]);
    if (!logfile.empty()) {
      int fd = open(logfile.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
      if (fd >= 0) { dup2(fd, 2); close(fd); }
    }
    std::vector<char*> av;
    for (auto& a : args) av.push_back((char*)a.c_str());
    av.push_back(nullptr);
    execv(self.c_str(), av.data());
    _exit(127);
  }
  setpgid(pid, pid);
  close(pfd[1]);
  std::string out;
  auto start = Clock::now();
  bool timed_out = false;
  for (;;) {
    double left = cli.timeout * 1000 - ms_since(start);
    if (left <= 0) { timed_out = true; break; }
    pollfd p{pfd[0], POLLIN, 0};
    int pr = poll(&p, 1, (int)std::min(left, 1000.0));
    if (pr > 0) {
      char buf[4096];
      ssize_t n = read(pfd[0], buf, sizeof buf);
      if (n <= 0) break;
      out.append(buf, n);
    } else if (pr < 0 && errno != EINTR) break;
  }
  close(pfd[0]);
  int st = 0;
  if (timed_out) {
    kill(-pid, SIGKILL);   // the child's own process group: the child and what it started
    waitpid(pid, &st, 0);
  } else {
    waitpid(pid, &st, 0);
    kill(-pid, SIGKILL);   // a helper process the child left behind (same group)
  }
  std::string line;
  std::stringstream ss(out);
  std::string l;
  while (std::getline(ss, l))
    if (!l.empty() && l[0] == '{') line = l;
  if (!line.empty()) return line;
  Result r;
  r.name = b.name;
  r.group = std::string(1, b.group);
  r.desc = b.desc;
  r.status = timed_out ? "timeout" : "crash";
  if (timed_out) r.msg = fmt("no result after %.0f s (killed)", cli.timeout);
  else if (WIFSIGNALED(st)) r.msg = fmt("killed by signal %d (%s)", WTERMSIG(st), strsignal(WTERMSIG(st)));
  else r.msg = fmt("exit status %d without a result", WEXITSTATUS(st));
  if (!logfile.empty()) r.msg += " | " + tail_of(logfile, 300);
  return result_json(r);
}

static void usage() {
  printf(
      "usage: glbench [options]\n"
      "  --list                 list the benchmarks\n"
      "  --info                 print the GL implementation, its limits and the extensions the benchmarks use (JSON)\n"
      "  --filter A,B,*glob*    run the benchmarks whose name contains / matches one of these\n"
      "  --group ABC            A compute, B graphics, C cpu and call overhead (default all)\n"
      "  --repeat N             timed iterations at most (15)\n"
      "  --warmup N             warm-up iterations, the first is validated (2)\n"
      "  --minrep N             timed iterations at least (3)\n"
      "  --cap S                stop timing after S seconds (4; the hard cap is 3x)\n"
      "  --scale X              problem size / call count multiplier (1)\n"
      "  --timeout S            per benchmark process limit (150)\n"
      "  --no-timers            no GL_TIME_ELAPSED queries around the iterations\n"
      "  --json FILE            append one JSON line per benchmark\n"
      "  --logdir DIR           child stderr goes to DIR/<benchmark>.log\n"
      "  --no-isolate           run all in this process (a crash ends the run)\n"
      "  GLBENCH_TRACE=1        progress lines with times on stderr\n");
}

static const char* const kInfoExts[] = {
    "GL_KHR_shader_subgroup", "GL_ARB_shader_ballot", "GL_ARB_shader_group_vote", "GL_ARB_gpu_shader_int64", "GL_NV_shader_atomic_int64",
    "GL_AMD_gpu_shader_half_float", "GL_NV_gpu_shader5", "GL_EXT_shader_explicit_arithmetic_types", "GL_EXT_shader_explicit_arithmetic_types_float16",
    "GL_EXT_shader_explicit_arithmetic_types_int8", "GL_EXT_shader_16bit_storage", "GL_EXT_shader_8bit_storage", "GL_ARB_bindless_texture",
    "GL_NV_bindless_texture", "GL_EXT_mesh_shader", "GL_NV_mesh_shader", "GL_OVR_multiview", "GL_OVR_multiview2", "GL_ARB_indirect_parameters",
    "GL_ARB_multi_draw_indirect", "GL_ARB_shader_atomic_counters", "GL_ARB_shader_image_load_store", "GL_ARB_tessellation_shader",
    "GL_ARB_buffer_storage", "GL_ARB_timer_query", "GL_ARB_get_program_binary", "GL_ARB_sync", "GL_ARB_transform_feedback3", "GL_ARB_enhanced_layouts",
    "GL_ARB_clip_control", "GL_ARB_texture_multisample", "GL_ARB_shader_draw_parameters", "GL_ARB_parallel_shader_compile", "GL_KHR_parallel_shader_compile",
    "GL_ARB_gl_spirv", "GL_ARB_compute_variable_group_size", "GL_NV_shader_atomic_float", "GL_NV_shader_thread_group", "GL_NV_shader_buffer_load",
    "GL_ARB_sparse_buffer", "GL_ARB_shader_clock"};

int main(int argc, char** argv) {
  Cli cli;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto val = [&]() -> const char* {
      if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2); }
      return argv[++i];
    };
    if (a == "--list") cli.list = true;
    else if (a == "--info") cli.info = true;
    else if (a == "--filter") cli.filter = val();
    else if (a == "--group") cli.groups = val();
    else if (a == "--repeat") cli.opt.repeat = atoi(val());
    else if (a == "--warmup") cli.opt.warmup = atoi(val());
    else if (a == "--minrep") cli.opt.minrep = atoi(val());
    else if (a == "--cap") cli.opt.cap = atof(val());
    else if (a == "--scale") cli.opt.scale = atof(val());
    else if (a == "--timeout") cli.timeout = atof(val());
    else if (a == "--json") cli.json = val();
    else if (a == "--logdir") cli.logdir = val();
    else if (a == "--child") cli.child = val();
    else if (a == "--no-isolate") cli.isolate = false;
    else if (a == "--no-timers") cli.opt.timers = false;
    else if (a == "--quiet") cli.quiet = true;
    else if (a == "-h" || a == "--help") { usage(); return 0; }
    else { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); return 2; }
  }
  auto& reg = registry();
  std::stable_sort(reg.begin(), reg.end(), [](const BenchInfo& x, const BenchInfo& y) { return x.group < y.group; });

  if (cli.list) {
    for (auto& b : reg) printf("%c %-24s %s\n", b.group, b.name, b.desc);
    return 0;
  }

  if (cli.info) {
    Ctx c;
    try {
      c.init();
    } catch (const std::exception& e) {
      printf("{\"status\":\"fail\",\"msg\":\"%s\"}\n", json_escape(e.what()).c_str());
      return 1;
    }
    std::string j = "{";
    j += fmt("\"device\":\"%s\",\"vendor\":\"%s\",\"version\":\"%s\",\"glsl\":\"%s\",\"twilight\":%s,\"extensions\":%zu,",
             json_escape(c.renderer).c_str(), json_escape(c.vendor).c_str(), json_escape(c.version).c_str(),
             json_escape(c.glsl_version).c_str(), c.twilight ? "true" : "false", c.exts.size());
    j += fmt("\"subgroup_size\":%d,\"gpu_timer\":%s,\"max_ssbo_size\":%d,\"max_wg_invocations\":%d,\"max_wg_size\":[%d,%d,%d],"
             "\"max_wg_count\":[%d,%d,%d],\"max_shared\":%d,\"max_samples\":%d,\"max_color_attachments\":%d,\"max_array_layers\":%d,",
             c.subgroup_size, c.timer_query ? "true" : "false", c.max_ssbo_size, c.max_wg_invocations, c.max_wg_size[0], c.max_wg_size[1],
             c.max_wg_size[2], c.max_wg_count[0], c.max_wg_count[1], c.max_wg_count[2], c.max_shared, c.max_samples, c.max_color_attach,
             c.max_array_layers);
    j += "\"offered\":{";
    for (const char* e : kInfoExts) j += fmt("\"%s\":%s,", e, c.has_ext(e) ? "true" : "false");
    j.back() = '}';
    j += "}";
    printf("%s\n", j.c_str());
    fflush(stdout);
    _exit(0);
  }

  if (!cli.child.empty()) {
    const BenchInfo* bi = nullptr;
    for (auto& b : reg)
      if (cli.child == b.name) bi = &b;
    if (!bi) { fprintf(stderr, "no benchmark %s\n", cli.child.c_str()); return 2; }
    Ctx c;
    c.opt = cli.opt;
    Result r;
    try {
      c.init();
      r = run_bench(c, *bi);
    } catch (const Unsupported& e) {
      r.name = bi->name; r.group = std::string(1, bi->group); r.desc = bi->desc; r.status = "unsupported"; r.msg = e.what();
    } catch (const std::exception& e) {
      r.name = bi->name; r.group = std::string(1, bi->group); r.desc = bi->desc; r.status = "fail"; r.msg = e.what();
    }
    r.device = c.device_name;
    printf("%s\n", result_json(r).c_str());
    fflush(stdout);
    _exit(0);   // no teardown of a context that may be lost
  }

  std::vector<const BenchInfo*> sel;
  for (auto& b : reg)
    if (matches(cli, b)) sel.push_back(&b);
  if (sel.empty()) { fprintf(stderr, "no benchmark matches\n"); return 2; }
  FILE* jf = cli.json.empty() ? nullptr : fopen(cli.json.c_str(), "a");
  print_header(cli.quiet);
  if (cli.isolate) {
    for (auto* b : sel) {
      std::string line = run_child(cli, *b);
      print_row(line);
      if (jf) { fprintf(jf, "%s\n", line.c_str()); fflush(jf); }
    }
  } else {
    Ctx c;
    c.opt = cli.opt;
    c.init();
    for (auto* b : sel) {
      Result r = run_bench(c, *b);
      std::string line = result_json(r);
      print_row(line);
      if (jf) { fprintf(jf, "%s\n", line.c_str()); fflush(jf); }
    }
    c.shutdown();
  }
  if (jf) fclose(jf);
  return 0;
}
