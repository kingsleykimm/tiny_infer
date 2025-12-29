#pragma once
// JIT compiler
#include <fmt/base.h>
#include <fmt/format.h>
#include <tiny_infer/utils/error.hpp>
#include <tiny_infer/jit/utils/files.hpp>
#include <tiny_infer/jit/utils/math.hpp>
#include <tiny_infer/utils/device.hpp>
#include <tiny_infer/jit/runtime.hpp>
#include <tiny_infer/jit/cache.hpp>
#include <tiny_infer/jit/utils/lazy_init.hpp>
#include <fstream>
#include <regex>
class Compiler {
    public : 
        // root path of the repository
        static fs::path library_root_path;
        static fs::path library_include_path; 
        static fs::path cuda_home;
        static std::string library_version;

        static std::string get_library_version() {
            std::vector<char> buffer;

            for (const auto entry : all_files_in_dir(library_include_path / "tiny_infer")) {
                std::ifstream stream(entry, std::ios::binary);
                HOST_ASSERT(stream.is_open(), "file not open");
                buffer.insert(buffer.end(), 
                    std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
            }
            return get_hex_digest(buffer);
        }

        static void init_static_vars(
            fs::path& library_root_path,
            fs::path& cuda_home 
        ) {
            library_root_path = library_root_path;
            cuda_home = cuda_home;
            library_include_path = library_root_path / "include";
            library_version = get_library_version();
        }
        
        // compiler specific variables
        std::string signature; // overriden in subclasses, ex: 'nvcc'
        std::string flags;
        fs::path cache_dir_path;
        Compiler() {
            HOST_ASSERT(!library_root_path.empty(), "");
            HOST_ASSERT(!library_include_path.empty(), "");
            HOST_ASSERT(!cuda_home.empty(), "");
            HOST_ASSERT(!library_version.empty(), "");

            cache_dir_path = fs::path(get_env<std::string>("HOME")) / ".tiny_infer";
            if (const auto & manual_cache_dir = get_env<std::string>("JIT_CACHE_DIR"); !manual_cache_dir.empty()) {
                cache_dir_path = manual_cache_dir;
            }
            signature = "unknown";
            flags = fmt::format("-std=c++{}, --ptxas-options=--register-usage-level=10",
                                        get_env<int>("JIT_CPP_STD", 17));
        };

        virtual ~Compiler() = default;

        /*
        Given the current name and code from the runtime, this method searches the jit cache to see if the KernelRuntime object
        already exists. Otherwise it compiles with NVCC and then adds into the cache
        */
        fs::path make_tmp_dir() const {
            return make_dir(cache_dir_path / "tmp");
        }

        fs::path make_tmp_path() const {
            return make_tmp_dir() / get_uuid();
        }

        // write to a file
        void write_file(const fs::path& file_name, const std::string& data) const {
            const fs::path& tmp_file_path = make_tmp_path();

            std::fstream out(tmp_file_path, std::ios::binary);

            HOST_ASSERT(out.write(data.data(), data.size()), "");
            out.close();
            fs::rename(tmp_file_path, file_name);
        }

        std::shared_ptr<KernelRuntime> build(
            const std::string& name, const std::string& code
        ) const {
            // first create the kernel signature, which is hashed
            const auto kernel_signature = fmt::format("{}$${}$${}$${}$${}",
                name, library_version, signature, flags, code);
            const auto kernel_dir = fmt::format("kernel.{}.{}", 
                name, kernel_signature);
            
            const fs::path full_path = cache_dir_path / "cache" / kernel_dir;

            if (const auto& runtime_ptr = jit_cache->get_runtime(full_path); runtime_ptr != nullptr) {
                return runtime_ptr;
            }
            // if not in cache, we need to set up a new cubin and compile
            make_dir(full_path);
            const auto tmp_path = make_tmp_path();

            compile(code, full_path, tmp_path);

            // once write into tmp_path is complete, with a fully written binary, we need to rename it

            fs::rename(tmp_path, full_path / "kernel.cubin");
            // also need to populate with kernel.cu

            std::shared_ptr<KernelRuntime> new_runtime = std::make_shared<KernelRuntime>(full_path);
            jit_cache->store_runtime(full_path, new_runtime);

            return new_runtime;
        }

        virtual void compile(const std::string& code, const fs::path& kernel_dir_path, const fs::path& tmp_cubin_path) const;
};

decltype(Compiler::cuda_home) Compiler::cuda_home;
decltype(Compiler::library_include_path) Compiler::library_include_path;
decltype(Compiler::library_root_path) Compiler::library_root_path;
decltype(Compiler::library_version) Compiler::library_version;

class NVCC_Compiler : Compiler {

    fs::path nvcc_path;
    public:
    NVCC_Compiler() {
        
        // get_nvcc_version
        auto version_cmd = fmt::format("{} --version", nvcc_path.string());
        auto [exitcode, output] = run_command(version_cmd);
        HOST_ASSERT(exitcode == 0, "Error when fetching the nvcc version");
        // use regex search to extract version

        std::smatch match; // set match
        HOST_ASSERT(std::regex_search(output, match, std::regex(R"(release (\d+\.\d+))")), "No nvcc version found");
        int major, minor;
        std::sscanf(match[1].str().c_str(), "%d.%d", &major, &minor);
        HOST_WARNING(major == 12 && minor >= 9, "Warning: tiny_infer was built with NVCC 12.9, use 12.9 for better performance");
        signature = fmt::format("NVCC-{}-{}", major, minor);
        const auto arch = device_prop.get_major_minor();

        // append to base compiler flags
        flags = fmt::format("{} -I{} -arch={} --fPIC"
                                "--compiler-options=-fPIC,-O3,-fconcepts,-Wno-abi"
                                "-cubin -O3 --expt-related-constexpr --expt-extended-lambda", 
                                flags, library_include_path.c_str(), device_prop.get_arch(true));
    };

    void compile(const std::string& code, const fs::path& kernel_dir_path, const fs::path& tmp_cubin_path) const override {

        // put kernel code in first, which is just the function pointer
        const fs::path code_path = kernel_dir_path / "kernel.cu";

        write_file(code_path, code);
        // compile into tmp_cubin_path, and then rename into orig
        std::string command = fmt::format("{} {} -o {} {}", nvcc_path.string(), code_path.string(), tmp_cubin_path.string(), flags);

        auto [exit_code, output] = run_command(command);
        if (exit_code != 0) {
            printf("NVCC compilation for file %s failed, with output: %s", code_path.string().c_str(), output.c_str());
            HOST_ASSERT(false, "");
        }
    }
};

// init compiler

static auto compiler = LazyInit<NVCC_Compiler>( 
    []() -> std::shared_ptr<NVCC_Compiler> {return std::make_shared<NVCC_Compiler>();});
