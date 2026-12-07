// vkbench driver: option parsing, the measurement loop, JSON output, and one child process per benchmark so a
// crash, a hang or a lost device of one benchmark is that benchmark's result and nothing else's.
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

static bool unsupported_result(VkResult r) {
  return r == VK_ERROR_FEATURE_NOT_PRESENT || r == VK_ERROR_EXTENSION_NOT_PRESENT || r == VK_ERROR_FORMAT_NOT_SUPPORTED ||
         r == VK_ERROR_INCOMPATIBLE_DRIVER;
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
    trace("first iteration");
    r.unit = b->unit;
    r.note = b->note;
    // iteration 0: run, validate against the CPU reference; nothing wrong is timed
    Sample s0;
    auto t = Clock::now();
    b->iterate(c, s0);
    r.first_ms = ms_since(t);
    trace("validate");
    b->validate(c);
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
  } catch (const VkFail& e) {
    if (unsupported_result(e.r)) {
      r.status = "unsupported";
      r.msg = std::string("advertised, but ") + e.what();
    } else {
      r.status = "fail";
      r.msg = e.what();
    }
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
  int retry_lost = 1;   // runs again a benchmark that failed with VK_ERROR_DEVICE_LOST (a GPU reset by another process)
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
  printf("%-22s %-11s %9s %9s %9s %9s %12s  %s\n", "benchmark", "status", "wall med", "wall min", "wall p95", "gpu med", "throughput", "");
  printf("%-22s %-11s %9s %9s %9s %9s %12s  %s\n", "", "", "(ms)", "(ms)", "(ms)", "(ms)", "", "note");
  fflush(stdout);
}

static void print_row(const std::string& j) {
  std::string name = json_str(j, "bench"), status = json_str(j, "status"), unit = json_str(j, "unit"), note = json_str(j, "note"),
              msg = json_str(j, "msg");
  if (status == "ok") {
    double gpu = json_num(j, "gpu_med");
    printf("%-22s %-11s %9.3f %9.3f %9.3f %9s %9.3f %-8s %s\n", name.c_str(), status.c_str(), json_num(j, "wall_med"),
           json_num(j, "wall_min"), json_num(j, "wall_p95"), gpu > 0 ? fmt("%.3f", gpu).c_str() : "-", json_num(j, "thr_med"),
           unit.c_str(), note.c_str());
  } else {
    printf("%-22s %-11s %s\n", name.c_str(), status.c_str(), msg.substr(0, 150).c_str());
  }
  fflush(stdout);
}

static std::string self_path() {
  char buf[4096];
  ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
  return n > 0 ? std::string(buf, n) : "./vkbench";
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
    kill(-pid, SIGKILL);   // a GPU helper process the child left behind (same group)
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
      "usage: vkbench [options]\n"
      "  --list                 list the benchmarks\n"
      "  --info                 print the device, its limits and the features the benchmarks use (JSON)\n"
      "  --filter A,B,*glob*    run the benchmarks whose name contains / matches one of these\n"
      "  --group ABC            A compute, B graphics, C cpu and call overhead (default all)\n"
      "  --repeat N             timed iterations at most (15)\n"
      "  --warmup N             warm-up iterations, the first is validated (2)\n"
      "  --minrep N             timed iterations at least (3)\n"
      "  --cap S                stop timing after S seconds (4; the hard cap is 3x)\n"
      "  --scale X              problem size / call count multiplier (1)\n"
      "  --timeout S            per benchmark process limit (150)\n"
      "  --json FILE            append one JSON line per benchmark\n"
      "  --logdir DIR           child stderr goes to DIR/<benchmark>.log\n"
      "  --retry-lost N         run a benchmark again up to N times when it fails with VK_ERROR_DEVICE_LOST (1); the JSON line\n"
      "                         then has a \"retried\" field\n"
      "  --no-isolate           run all in this process (a crash ends the run)\n"
      "  VKBENCH_DEVICE=text    pick the physical device whose name contains text\n"
      "  VKBENCH_SHADERS=dir    where the .spv files are (default: shaders/ next to the executable)\n");
}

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
    else if (a == "--retry-lost") cli.retry_lost = atoi(val());
    else if (a == "--quiet") cli.quiet = true;
    else if (a == "-h" || a == "--help") { usage(); return 0; }
    else { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); return 2; }
  }
  auto& reg = registry();
  std::stable_sort(reg.begin(), reg.end(), [](const BenchInfo& x, const BenchInfo& y) { return x.group < y.group; });

  if (cli.list) {
    for (auto& b : reg) printf("%c %-22s %s\n", b.group, b.name, b.desc);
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
    j += fmt("\"device\":\"%s\",\"api\":\"%s\",\"driver\":\"%s\",", json_escape(c.device_name).c_str(), c.api_string.c_str(),
             json_escape(c.driver_info).c_str());
    j += fmt("\"vendor_id\":%u,\"device_id\":%u,\"driver_version\":%u,\"extensions\":%zu,", c.props.vendorID, c.props.deviceID,
             c.props.driverVersion, c.dev_exts.size());
    const auto& L = c.props.limits;
    j += fmt("\"subgroup_size\":%u,\"timestamp_bits\":%u,\"timestamp_period_ns\":%g,", c.caps.subgroup_size, c.caps.timestamp_bits,
             c.caps.ts_period_ns);
    j += fmt("\"max_workgroup_size\":[%u,%u,%u],\"max_shared\":%u,\"max_push\":%u,\"max_storage_range\":%u,\"max_ssbo_per_stage\":%u,",
             L.maxComputeWorkGroupSize[0], L.maxComputeWorkGroupSize[1], L.maxComputeWorkGroupSize[2], L.maxComputeSharedMemorySize,
             L.maxPushConstantsSize, L.maxStorageBufferRange, L.maxPerStageDescriptorStorageBuffers);
    j += fmt("\"max_alloc_count\":%u,\"max_draw_indirect\":%u,", L.maxMemoryAllocationCount, L.maxDrawIndirectCount);
    const Caps& k = c.caps;
    j += "\"caps\":{";
    auto cap = [&](const char* n, bool v) { j += fmt("\"%s\":%s,", n, v ? "true" : "false"); };
    cap("sync2", k.sync2); cap("dynrender", k.dynrender); cap("timeline", k.timeline); cap("bda", k.bda); cap("scalar", k.scalar);
    cap("int64", k.int64); cap("int16", k.int16); cap("int8", k.int8); cap("f16", k.f16); cap("i8storage", k.i8storage);
    cap("f16storage", k.f16storage); cap("atomic64", k.atomic64); cap("multidraw", k.multidraw); cap("drawcount", k.drawcount);
    cap("firstinstance", k.firstinstance); cap("multiview", k.multiview); cap("coopmat", k.coopmat); cap("mesh", k.mesh);
    cap("task", k.task); cap("push_desc", k.push_desc); cap("maint5", k.maint5); cap("maint6", k.maint6);
    cap("desc_runtime_array", k.desc_runtime_array); cap("desc_nonuniform_sampled", k.desc_nonuniform_sampled);
    cap("sg_basic", k.subgroup_basic); cap("sg_vote", k.subgroup_vote); cap("sg_arith", k.subgroup_arith);
    cap("sg_ballot", k.subgroup_ballot); cap("sg_shuffle", k.subgroup_shuffle);
    j.back() = '}';
    j += "}";
    printf("%s\n", j.c_str());
    c.shutdown();
    return 0;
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
    _exit(0);   // no teardown of a device that may be lost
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
      bool retried = false;
      for (int t = 0; t < cli.retry_lost && json_str(line, "status") == "fail" && json_str(line, "msg").find("VK_ERROR_DEVICE_LOST") != std::string::npos; t++) {
        fprintf(stderr, "%s: VK_ERROR_DEVICE_LOST, running it again\n", b->name);
        line = run_child(cli, *b);
        retried = true;
      }
      if (retried && line.rfind('}') != std::string::npos) line.insert(line.rfind('}'), ",\"retried\":\"VK_ERROR_DEVICE_LOST on the first attempt\"");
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
