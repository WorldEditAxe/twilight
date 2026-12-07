// A minimal stand-in for Dawn's `tint` executable (the scratch Dawn build has TINT_BUILD_CMD_TOOLS=OFF, so there is
// no `tint` binary, only the static libraries). Built by build-tint-check.sh against those libraries.
//
//   tint-check file.wgsl            parse + resolve (all WGSL extensions and language features allowed), then lower
//                                   to Tint IR (the path Dawn takes); prints diagnostics, exit 0 when valid
//   tint-check file.wgsl --entry N  additionally requires an entry point named N
//   tint-check file.spv             SPIR-V -> WGSL through Tint's reader/writer on stdout (an oracle), exit 0 on success
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "src/tint/api/tint.h"
#include "src/tint/lang/core/ir/module.h"
#include "src/tint/lang/wgsl/allowed_features.h"
#include "src/tint/lang/wgsl/ast/function.h"
#include "src/tint/lang/wgsl/ast/identifier.h"
#include "src/tint/lang/wgsl/ast/module.h"
#include "src/tint/lang/wgsl/program/program.h"
#include "src/tint/lang/wgsl/reader/reader.h"
#include "src/tint/utils/diagnostic/formatter.h"
#include "src/tint/utils/text/styled_text.h"

static std::string ReadAll(const std::string& path, bool* ok) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        *ok = false;
        return {};
    }
    *ok = true;
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: tint-check file.wgsl [--entry NAME] | file.spv\n");
        return 64;
    }
    std::string path = argv[1];
    std::string entry;
    for (int i = 2; i + 1 < argc; i++) {
        if (std::strcmp(argv[i], "--entry") == 0) {
            entry = argv[i + 1];
        }
    }
    bool ok = false;
    std::string data = ReadAll(path, &ok);
    if (!ok) {
        std::fprintf(stderr, "cannot read %s\n", path.c_str());
        return 66;
    }
    tint::Initialize();
    int rc = 0;
    if (path.size() > 4 && path.substr(path.size() - 4) == ".spv") {
        std::vector<uint32_t> words(data.size() / 4);
        std::memcpy(words.data(), data.data(), words.size() * 4);
        auto r = tint::SpirvToWgsl(words);
        if (r != tint::Success) {
            std::fprintf(stderr, "spirv->wgsl failed: %s\n", r.Failure().reason.c_str());
            rc = 1;
        } else {
            std::fwrite(r->data(), 1, r->size(), stdout);
        }
    } else {
        tint::Source::File file(path, data);
        tint::wgsl::reader::Options opts;
        opts.allowed_features = tint::wgsl::AllowedFeatures::Everything();
        auto program = tint::wgsl::reader::Parse(&file, opts);
        if (program.Diagnostics().Count() > 0) {
            tint::diag::Formatter fmt;
            std::string text = fmt.Format(program.Diagnostics()).Plain();
            std::fprintf(stderr, "%s\n", text.c_str());
        }
        if (!program.IsValid()) {
            rc = 1;
        } else {
            if (!entry.empty()) {
                bool found = false;
                for (auto* fn : program.AST().Functions()) {
                    if (fn->IsEntryPoint() && fn->name->symbol.Name() == entry) {
                        found = true;
                    }
                }
                if (!found) {
                    std::fprintf(stderr, "no entry point named %s\n", entry.c_str());
                    rc = 3;
                }
            }
            if (rc == 0) {
                auto ir = tint::wgsl::reader::ProgramToLoweredIR(program);
                if (ir != tint::Success) {
                    std::fprintf(stderr, "IR lowering failed: %s\n", ir.Failure().reason.c_str());
                    rc = 2;
                }
            }
        }
    }
    tint::Shutdown();
    return rc;
}
