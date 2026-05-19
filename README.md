# BubbleCut

## Building

### Prerequisites
- CMake 3.20+
- MSVC (Visual Studio 2022 recommended)
- [vcpkg](https://github.com/microsoft/vcpkg) with `VCPKG_ROOT` environment variable set

### Configure & Build

```bash
# Debug
cmake --preset debug
cmake --build build --preset debug

# Release
cmake --preset release
cmake --build build --preset release
```
