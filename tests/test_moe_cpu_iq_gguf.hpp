// Xenithium · a minimal in-place GGUF v3 reader for host tests and benches: tensor index over shards plus pread.
#pragma once

#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace xen_test_gguf {

struct Tensor {
    std::string name;
    std::string file;
    uint64_t offset = 0;
    uint32_t type = 0;
    std::vector<uint64_t> dims;
    uint64_t bytes = 0;
};

inline const char *env_dir(const char *name) {
    const char *v = std::getenv(name);
    return v ? v : "";
}

// The GGUF folders: $XEN_GLM_GGUF (GLM-5.3-Flash UD-IQ2_XXS) and $XEN_DS_GGUF (DeepSeek-V4.1-Flash); empty when unset,
// and the tests that need one skip.
inline const char *kGlmDir = env_dir("XEN_GLM_GGUF");
// DeepSeek-V4.1-Flash: shards 1..5 of the IQ2_XXS build (shard 6, the n-gram table, holds no expert). The folder may
// also hold other builds, so read_files takes the file names, not the folder.
inline const char *kDsDir = env_dir("XEN_DS_GGUF");
inline std::vector<std::string> ds_files(const std::string &dir = kDsDir) {
    std::vector<std::string> f;
    for (int i = 1; i <= 5; ++i) f.push_back(dir + "/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-0000" + std::to_string(i) + "-of-00006.gguf");
    return f;
}

inline void read_bytes(const std::string &file, uint64_t off, void *dst, size_t n) {
    int fd = ::open(file.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("open failed: " + file + ": " + std::strerror(errno));
    char *p = static_cast<char *>(dst);
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            int e = errno;
            ::close(fd);
            throw std::runtime_error("pread failed: " + file + ": " + std::strerror(e));
        }
        if (r == 0) {
            ::close(fd);
            throw std::runtime_error("unexpected EOF: " + file);
        }
        done += static_cast<size_t>(r);
    }
    ::close(fd);
}

namespace detail {

struct Cursor {
    const std::string &file;
    int fd;
    uint64_t pos = 0;
    void get(void *dst, size_t n) {
        char *p = static_cast<char *>(dst);
        size_t done = 0;
        while (done < n) {
            ssize_t r = ::pread(fd, p + done, n - done, static_cast<off_t>(pos + done));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) throw std::runtime_error("truncated or unreadable GGUF header: " + file);
            done += static_cast<size_t>(r);
        }
        pos += n;
    }
    template <class T> T num() {
        T v;
        get(&v, sizeof v);
        return v;
    }
    std::string str() {
        uint64_t len = num<uint64_t>();
        if (len > (1u << 24)) throw std::runtime_error("implausible string length in " + file);
        std::string s(len, '\0');
        if (len) get(&s[0], len);
        return s;
    }
};

inline size_t scalar_size(uint32_t t) {
    switch (t) {
    case 0: case 1: case 7: return 1;
    case 2: case 3: return 2;
    case 4: case 5: case 6: return 4;
    case 10: case 11: case 12: return 8;
    default: return 0;
    }
}

// Reads a value of kv type t; returns it as uint64 when it is an integer scalar.
inline uint64_t skip_value(Cursor &c, uint32_t t) {
    if (t == 8) {
        c.str();
        return 0;
    }
    if (t == 9) {
        uint32_t et = c.num<uint32_t>();
        uint64_t cnt = c.num<uint64_t>();
        if (et == 8) {
            for (uint64_t i = 0; i < cnt; i++) c.str();
        } else {
            size_t sz = scalar_size(et);
            if (!sz) throw std::runtime_error("bad array element type in " + c.file);
            c.pos += sz * cnt;
        }
        return 0;
    }
    size_t sz = scalar_size(t);
    if (!sz) throw std::runtime_error("bad kv value type in " + c.file);
    uint64_t v = 0;
    c.get(&v, sz);
    return v;
}

inline uint64_t tensor_bytes(uint32_t type, const std::vector<uint64_t> &dims) {
    uint64_t n = 1;
    for (uint64_t d : dims) n *= d;
    switch (type) {
    case 0: return n * 4;
    case 1: case 30: return n * 2;
    case 14: return n / 256 * 210;  // Q6_K
    case 16: return n / 256 * 66;
    case 17: return n / 256 * 74;
    case 29: return n / 256 * 56;
    case 18: return n / 256 * 98;
    case 21: return n / 256 * 110;  // IQ3_S
    case 22: return n / 256 * 82;
    case 23: return n / 256 * 136;
    default: return 0;
    }
}

inline void read_shard(const std::string &path, std::map<std::string, Tensor> &out) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("open failed: " + path + ": " + std::strerror(errno));
    struct Closer {
        int fd;
        ~Closer() { ::close(fd); }
    } closer{fd};
    Cursor c{path, fd};
    char magic[4];
    c.get(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("not a GGUF file: " + path);
    uint32_t version = c.num<uint32_t>();
    if (version != 3) throw std::runtime_error("unsupported GGUF version " + std::to_string(version) + ": " + path);
    uint64_t n_tensors = c.num<uint64_t>();
    uint64_t n_kv = c.num<uint64_t>();
    uint64_t align = 32;
    for (uint64_t i = 0; i < n_kv; i++) {
        std::string key = c.str();
        uint32_t t = c.num<uint32_t>();
        uint64_t v = skip_value(c, t);
        if (key == "general.alignment" && t != 8 && t != 9 && v) align = v;
    }
    std::vector<Tensor> list;
    for (uint64_t i = 0; i < n_tensors; i++) {
        Tensor t;
        t.name = c.str();
        t.file = path;
        uint32_t nd = c.num<uint32_t>();
        if (nd > 8) throw std::runtime_error("bad n_dims for " + t.name + " in " + path);
        for (uint32_t d = 0; d < nd; d++) t.dims.push_back(c.num<uint64_t>());
        t.type = c.num<uint32_t>();
        t.offset = c.num<uint64_t>();
        t.bytes = tensor_bytes(t.type, t.dims);
        list.push_back(std::move(t));
    }
    uint64_t data_start = (c.pos + align - 1) / align * align;
    for (Tensor &t : list) {
        t.offset += data_start;
        out[t.name] = std::move(t);
    }
}

}  // namespace detail

inline std::map<std::string, Tensor> read_files(const std::vector<std::string> &files) {
    std::map<std::string, Tensor> out;
    for (const std::string &f : files) detail::read_shard(f, out);
    return out;
}

inline std::map<std::string, Tensor> read_index(const std::string &dir) {
    DIR *d = ::opendir(dir.c_str());
    if (!d) throw std::runtime_error("cannot open directory: " + dir);
    std::vector<std::string> files;
    while (dirent *e = ::readdir(d)) {
        std::string n = e->d_name;
        if (n.size() > 5 && n.compare(n.size() - 5, 5, ".gguf") == 0) files.push_back(dir + "/" + n);
    }
    ::closedir(d);
    if (files.empty()) throw std::runtime_error("no .gguf files in " + dir);
    std::sort(files.begin(), files.end());
    std::map<std::string, Tensor> out;
    for (const std::string &f : files) detail::read_shard(f, out);
    return out;
}

}  // namespace xen_test_gguf
