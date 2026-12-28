#pragma once

// 读取 tools/parity_dump.py 导出的对拍数据（docs/PARITY.md 第 2 节）。
//
//   <dir>/manifest.json   [{"name", "shape", "dtype", "bytes"}]
//   <dir>/<name>.bin      小端原始字节
//
// 后续 T3.2 ~ T3.7 的对拍测试共用本文件。

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace relay_test {

struct DumpTensor {
  std::vector<std::int64_t> shape;
  std::string dtype;
  std::vector<std::byte> data;

  std::size_t numel() const {
    std::size_t n = 1;
    for (const std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    return n;
  }

  template <class T>
  const T* as() const {
    return reinterpret_cast<const T*>(data.data());
  }
};

class Dump {
 public:
  explicit Dump(const std::string& dir) {
    std::ifstream manifest(dir + "/manifest.json");
    if (!manifest) throw std::runtime_error("cannot open " + dir + "/manifest.json");
    const nlohmann::json entries = nlohmann::json::parse(manifest);

    for (const auto& item : entries) {
      const std::string name = item.at("name").get<std::string>();
      const std::string path = dir + "/" + name + ".bin";
      std::ifstream in(path, std::ios::binary);
      if (!in) throw std::runtime_error("cannot open " + path);

      std::vector<char> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      const std::size_t want = item.at("bytes").get<std::size_t>();
      if (raw.size() != want) {
        throw std::runtime_error(path + ": manifest says " + std::to_string(want) + " bytes, file has " +
                                 std::to_string(raw.size()));
      }

      DumpTensor t;
      t.shape = item.at("shape").get<std::vector<std::int64_t>>();
      t.dtype = item.at("dtype").get<std::string>();
      t.data.resize(raw.size());
      std::memcpy(t.data.data(), raw.data(), raw.size());
      tensors_.emplace(name, std::move(t));
    }
  }

  bool has(const std::string& name) const { return tensors_.count(name) > 0; }

  const DumpTensor& at(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("dump has no tensor: " + name);
    return it->second;
  }

 private:
  std::map<std::string, DumpTensor> tensors_;
};

}  // namespace relay_test
